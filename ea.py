import os
import logging
import sys
import ast
import time
import numpy as np
import torch
import argparse
import torch.nn as nn
import random
import functools
print = functools.partial(print, flush=True)
sys.setrecursionlimit(10000)

torch.manual_seed(0)
torch.cuda.manual_seed_all(0)
np.random.seed(2)
random.seed(2)
torch.backends.cudnn.deterministic = True

import utils
import torchvision


from models.model import SinglePath_OneShot
from random_search import evaluate_single_path
from connect import PerfLookupTable
from utils import random_choice

choice = lambda x: x[np.random.randint(len(x))] if isinstance(
    x, tuple) else choice(tuple(x))


class AccLookupTable:
    def __init__(self, table_file='./acc_memo.txt', save_interval=60):
        self.table_file = table_file
        self.table = {}
        self.load_table()
        self.save_interval = save_interval
        self.last_save_time = time.time()

    def load_table(self):
        if os.path.exists(self.table_file) == False:
            return

        with open(self.table_file, 'r') as f:
            for line in f.readlines():
                if line.startswith('#'):
                    continue
                line = line.strip()
                if line == '':
                    continue
                key, value = line.split(':')
                key = key.strip('()')
                key = ast.literal_eval('(' + key + ')')
                value = value.strip('()')
                t = ast.literal_eval('(' + value + ')')
                self.table[key] = t

    def get_value(self, model, key, args):
        '''
        若精度已测过，则从table中读取，反之，则通过get_cand_err测量得到
        '''
        if key not in self.table.keys():
            value = get_cand_err(model, key, args)
            self.add_item(key, value)
        return self.table[key]

    def get_key(self, value):
        for k, v in self.table.items():
            if v == value:
                return k

    def add_item(self, key, value):
        self.table[key] = value
        if time.time() - self.last_save_time > self.save_interval:
            self.save_table()
            self.last_save_time = time.time()


    def save_table(self):
        with open(self.table_file, 'w') as f:
            for k, v in self.table.items():
                f.write('{}:{}\n'.format(k, v))


def get_cand_err(model, cand, args):
    _, valid_transform = utils.data_transforms(args)
    if args.dataset == 'cifar100':
        valset = torchvision.datasets.CIFAR100(root=os.path.join(args.data_root, args.dataset), train=False,
                                            download=False, transform=valid_transform)
    elif args.dataset == 'cifar10':
        valset = torchvision.datasets.CIFAR10(root=os.path.join(args.data_root, args.dataset), train=False,
                                            download=False, transform=valid_transform)

    val_loader = torch.utils.data.DataLoader(valset, batch_size=args.batch_size,
                shuffle=False, pin_memory=True, num_workers=8)

    criterion = nn.CrossEntropyLoss().to(args.device)
    val_loss, val_acc = evaluate_single_path(args, val_loader, model, criterion, cand)
    return 100 - val_acc


class EvolutionSearcher(object):

    def __init__(self, args):
        self.args = args

        self.max_epochs = args.max_epochs
        self.select_num = args.select_num
        self.population_num = args.population_num
        self.m_prob = args.m_prob
        self.crossover_num = args.crossover_num
        self.mutation_num = args.mutation_num

        self.lat_limit = args.lat_limit

        self.model = SinglePath_OneShot(args.dataset, args.resize, args.classes, args.layers, args.num_choices).to(args.device)
        supernet_state_dict = torch.load(
            args.supernet_path)
        self.model.load_state_dict(supernet_state_dict)
        self.lat_table = PerfLookupTable(args.lat_table_path)
        self.acc_table = AccLookupTable(args.err_table_path)

        self.get_cand_lat = self.lat_table.get_value
        self.get_cand_err = self.acc_table.get_value
        #self.model = ShuffleNetV2_OneShot()
        #self.model = torch.nn.DataParallel(self.model).cuda()
        #supernet_state_dict = torch.load(
        #    '../Supernet/models/checkpoint-latest.pth.tar')['state_dict']
        #self.model.load_state_dict(supernet_state_dict)


        self.log_dir = args.log_dir
        self.checkpoint_name = os.path.join(self.log_dir, 'sposI_cifar100_ea_checkpoint.pth.tar')

        self.memory = []
        self.vis_dict = {}
        self.keep_top_k = {self.select_num: [], 50: []}
        self.epoch = 0
        self.candidates = []

        self.nr_layer = 20
        self.nr_state = args.num_choices
        self.downsample_layers=[0, 4, 8, 16]

    def save_checkpoint(self):
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        info = {}
        info['memory'] = self.memory
        info['candidates'] = self.candidates
        info['vis_dict'] = self.vis_dict
        info['keep_top_k'] = self.keep_top_k
        info['epoch'] = self.epoch
        torch.save(info, self.checkpoint_name)
        print('save checkpoint to', self.checkpoint_name)

    def load_checkpoint(self):
        if not os.path.exists(self.checkpoint_name):
            return False
        info = torch.load(self.checkpoint_name)
        self.memory = info['memory']
        self.candidates = info['candidates']
        self.vis_dict = info['vis_dict']
        self.keep_top_k = info['keep_top_k']
        self.epoch = info['epoch']

        print('load checkpoint from', self.checkpoint_name)
        return True

    def is_legal(self, cand):
        assert isinstance(cand, tuple) and len(cand) == self.nr_layer
        if cand not in self.vis_dict:
            self.vis_dict[cand] = {}
        info = self.vis_dict[cand]
        if 'visited' in info:
            return False

        s = time.time()

        if 'lat' not in info:
            info['lat'], info['memory'] = self.get_cand_lat(cand)

        print(cand, 'Lat: ', info['lat'], 'Time: ', time.time() - s)
        if info['lat'] < 0:
            return False

        #if info['lat'] > self.lat_limit:
        #    print('lat limit exceed')
        #    return False

        s = time.time()
        info['err'] = self.get_cand_err(self.model, cand, self.args)
        print(cand, 'Err = ', info['err'], 'Time: ', time.time() - s)

        info['visited'] = True

        return True

    def update_top_k(self, candidates, *, k, key, reverse=False):
        assert k in self.keep_top_k
        print('select ......')
        t = self.keep_top_k[k]
        t += candidates
        t.sort(key=key, reverse=reverse)
        self.keep_top_k[k] = t[:k]

    def stack_random_cand(self, random_func, *, batchsize=10):
        while True:
            cands = [random_func() for _ in range(batchsize)]
            for cand in cands:
                if cand not in self.vis_dict:
                    self.vis_dict[cand] = {}
                info = self.vis_dict[cand]
            for cand in cands:
                yield cand

    def get_random(self, num):
        print('random select ........')
        cand_iter = self.stack_random_cand(
            lambda: tuple(random_choice(self.nr_state, self.nr_layer)))
        while len(self.candidates) < num:
            cand = next(cand_iter)
            if not self.is_legal(cand):
                continue
            self.candidates.append(cand)
            print('random {}/{}'.format(len(self.candidates), num))
        print('random_num = {}'.format(len(self.candidates)))

    def get_mutation(self, k, mutation_num, m_prob):
        assert k in self.keep_top_k
        print('mutation ......')
        res = []
        iter = 0
        max_iters = mutation_num * 10

        def random_func():
            cand = list(choice(self.keep_top_k[k]))
            for i in range(self.nr_layer):
                if np.random.random_sample() < m_prob:
                    if self.nr_state == 5:
                        nr_state = self.nr_state if i not in self.downsample_layers else 4
                        cand[i] = np.random.randint(nr_state)
                    elif self.nr_state == 7:
                        if i in self.downsample_layers:
                            cand[i] = np.random.randint(5, 4 + self.nr_state) 
                        else:
                            cand[i] = np.random.randint(4, 4 + self.nr_state)
                    elif self.nr_state == 11:
                        if i in self.downsample_layers:
                            cand[i] = np.random.randint(5, 11) 
                        else:
                            cand[i] = np.random.randint(0, self.nr_state)
                    else:
                        cand[i] = np.random.randint(self.nr_state)
            return tuple(cand)

        cand_iter = self.stack_random_cand(random_func)
        while len(res) < mutation_num and max_iters > 0:
            max_iters -= 1
            cand = next(cand_iter)
            if not self.is_legal(cand):
                continue
            res.append(cand)
            print('mutation {}/{}'.format(len(res), mutation_num))

        print('mutation_num = {}'.format(len(res)))
        return res

    def get_crossover(self, k, crossover_num):
        assert k in self.keep_top_k
        print('crossover ......')
        res = []
        iter = 0
        max_iters = 10 * crossover_num

        def random_func():
            p1 = choice(self.keep_top_k[k])
            p2 = choice(self.keep_top_k[k])
            return tuple(choice([i, j]) for i, j in zip(p1, p2))
        cand_iter = self.stack_random_cand(random_func)
        while len(res) < crossover_num and max_iters > 0:
            max_iters -= 1
            cand = next(cand_iter)
            if not self.is_legal(cand):
                continue
            res.append(cand)
            print('crossover {}/{}'.format(len(res), crossover_num))

        print('crossover_num = {}'.format(len(res)))
        return res

    def search(self):
        print('population_num = {} select_num = {} mutation_num = {} crossover_num = {} random_num = {} max_epochs = {}'.format(
            self.population_num, self.select_num, self.mutation_num, self.crossover_num, self.population_num - self.mutation_num - self.crossover_num, self.max_epochs))

        self.load_checkpoint()

        self.get_random(self.population_num)

        while self.epoch < self.max_epochs:
            print('epoch = {}'.format(self.epoch))

            self.memory.append([])
            for cand in self.candidates:
                self.memory[-1].append(cand)

            self.update_top_k(
                self.candidates, k=self.select_num, key=lambda x: self.vis_dict[x]['err'])
            self.update_top_k(
                self.candidates, k=50, key=lambda x: self.vis_dict[x]['err'])

            print('epoch = {} : top {} result'.format(
                self.epoch, len(self.keep_top_k[50])))
            for i, cand in enumerate(self.keep_top_k[10]):
                print('No.{} {} Top-1 err = {}'.format(
                    i + 1, cand, self.vis_dict[cand]['err']))
                ops = ''.join([str(s) for s in cand])
                print(ops)

            mutation = self.get_mutation(
                self.select_num, self.mutation_num, self.m_prob)
            crossover = self.get_crossover(self.select_num, self.crossover_num)

            self.candidates = mutation + crossover

            self.get_random(self.population_num)

            self.epoch += 1

            self.save_checkpoint()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--log_dir', type=str, default='log')
    parser.add_argument('--exp_name', type=str, default='./checkpoints')
    parser.add_argument('--max_epochs', type=int, default=20)
    parser.add_argument('--select_num', type=int, default=10)
    parser.add_argument('--population_num', type=int, default=50)
    parser.add_argument('--m_prob', type=float, default=0.1)
    parser.add_argument('--crossover_num', type=int, default=25)
    parser.add_argument('--mutation_num', type=int, default=25)
    parser.add_argument('--lat_limit', type=float, default=50)
    parser.add_argument('--max_train_iters', type=int, default=200)
    parser.add_argument('--max-_est_iters', type=int, default=40)
    parser.add_argument('--train_batch_size', type=int, default=128)
    parser.add_argument('--test_batch_size', type=int, default=200)
    parser.add_argument('--seed', type=int, default=0, help='search seed')
    #Supernet Settings
    #parser.add_argument('--supernet_path', type=str, default='./checkpoints_jittor/log_spos_largespace_c10_train_supernet_jittor_best.pth', help='supernet path')
    parser.add_argument('--supernet_path', type=str, default='checkpoints/spos_c10_train_supernet_best.pth', help='supernet path')

    parser.add_argument('--layers', type=int, default=20, help='batch size')
    parser.add_argument('--num_choices', type=int, default=5, help='number choices per layer')
    #Dataset Settings
    parser.add_argument('--data_root', type=str, default='./dataset')
    parser.add_argument('--dataset', type=str, default='cifar10', choices=['cifar10', 'cifar100', 'imagenet'])
    parser.add_argument('--classes', type=int, default=10, help='dataset classes')
    parser.add_argument('--resize', action='store_true', default=False, help='use resize')
    parser.add_argument('--cutout', action='store_true', help='use cutout')
    parser.add_argument('--cutout_length', type=int, default=16, help='cutout length')
    parser.add_argument('--auto_aug', action='store_true', default=False, help='use auto augmentation')
    parser.add_argument('--batch_size', type=int, default=256, help='batch size')
    #Latency Settings
    parser.add_argument('--lat_table_path', type=str, default='./lat_tables.txt')
    parser.add_argument('--err_table_path', type=str, default='./err_memo_tables.txt')

    args = parser.parse_args()
    args.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    log_format = '%(asctime)s %(message)s'
    logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                        format=log_format, datefmt='%m/%d %I:%M:%S %p')
    logging.info(args)
    utils.set_seed(args.seed)


    t = time.time()

    searcher = EvolutionSearcher(args)

    searcher.search()

    print('total searching time = {:.2f} hours'.format(
        (time.time() - t) / 3600))

if __name__ == '__main__':
    main()
    #try:
    #    main()
    #    os._exit(0)
    #except:
    #    import traceback
    #    traceback.print_exc()
    #    time.sleep(1)
    #    os._exit(1)
