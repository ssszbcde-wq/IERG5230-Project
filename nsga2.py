import os
import math
import argparse
import time
import torch
from ea import EvolutionSearcher

class NSGA2(EvolutionSearcher):
    def __init__(self, args, objectives=['err', 'lat']):
        super().__init__(args)
        self.pareto_front = []
        self.checkpoint_name = os.path.join(self.log_dir, '{}.pth.tar'.format(args.exp_name))

    def save_checkpoint(self):
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        info = {}
        info['memory'] = self.memory
        info['candidates'] = self.candidates
        info['vis_dict'] = self.vis_dict
        info['keep_top_k'] = self.keep_top_k
        info['epoch'] = self.epoch
        info['pareto_front'] = self.pareto_front
        torch.save(info, self.checkpoint_name)
        print('save checkpoint to', self.checkpoint_name)

    def load_checkpoint(self):
        if not os.path.exists(self.checkpoint_name):
            return False
        return False
        info = torch.load(self.checkpoint_name)
        self.memory = info['memory']
        self.candidates = info['candidates']
        self.vis_dict = info['vis_dict']
        self.keep_top_k = info['keep_top_k']
        self.epoch = info['epoch']

        print('load checkpoint from', self.checkpoint_name)
        return True

    def domiates(self, cand1, cand2, objectives):
        ''' Whether cand1 dominates cand2 
        Input:
            cand1[Dict]: candidate solution 1
            cand2[Dict]: candidate solution 2
            objectives: metrics to be optimized/compared in this function
        '''
        out_ = True
        equal_flag = True
        for obj in objectives:
            # assume smaller is better, 
            # and no equal exists
            out_ = out_ and (self.vis_dict[cand1][obj] <= self.vis_dict[cand2][obj]) 
            equal_flag = equal_flag and (self.vis_dict[cand1][obj] == self.vis_dict[cand2][obj])
        if equal_flag:
            out_ = False
        return out_

    #Function to carry out NSGA-II's fast non dominated sort
    def fast_non_dominated_sort(self, candidates, objectives):
        '''
        Input:
            candidates: list of candidate solutions, each solution is a dictionary
            objectives: list of objective results
        Output:
            fronts: list of pareto front (index form of candidates), each front is a list of candidate indices
        '''


        S = [[] for i in range(len(candidates))]
        fronts = [[]]
        n = [0 for i in range(len(candidates))]
        rank = [0 for i in range(len(candidates))]

        for p in range(len(candidates)):
            S[p] = []
            n[p] = 0
            for q in range(len(candidates)):
                if self.domiates(candidates[p], candidates[q], objectives):
                    if q not in S[p]:
                        S[p].append(q)
                elif self.domiates(candidates[q], candidates[p], objectives):
                    n[p] = n[p] + 1

            if n[p] == 0:
                rank[p] = 0
                if p not in fronts[0]:
                    fronts[0].append(p)

        i = 0
        while(fronts[i] != []):
            Q=[]
            for p in fronts[i]:
                for q in S[p]:
                    n[q] =n[q] - 1
                    if( n[q]==0):
                        rank[q]=i+1
                        if q not in Q:
                            Q.append(q)
            i = i+1
            fronts.append(Q)

        del fronts[len(fronts)-1]
        return fronts

    #Function to calculate crowding distance
    def crowding_distance(self, candidates, front, objectives):
        '''
            candidates: list of candidate solutions, each solution is a dictionary containing objective results
            front: a list of candidate indices in pareto front ranking K 
            objectives: list of objective to optimize
        '''
        sort_list = []
        for i in front:
            sort_list.append(
                                { 
                                  'id': candidates[i],
                                  'distance': 0,
                                  **self.vis_dict[candidates[i]]
                                 }
                            )
            
        for obj in objectives:
            sort_list.sort(key=lambda x: x[obj], reverse=False)
            sort_list[0]['distance'] = math.inf
            sort_list[-1]['distance'] = math.inf
            normalize = abs(sort_list[-1][obj] - sort_list[0][obj])
            for i in range(1, len(sort_list)-1):
                sort_list[i]['distance'] += (sort_list[i+1][obj] - sort_list[i-1][obj])/normalize
            
        sort_list.sort(key=lambda x: x['distance'], reverse=True)
        return [x['id'] for x in sort_list]

    def update_top(self, candidates, objectives):
        '''Elitist Non-Dominated Sorting
        '''
        print('select with Elitist Non-Dominated Sorting')
        t = self.keep_top_k[self.population_num]
        t += candidates

        fronts = self.fast_non_dominated_sort(t, ['err', 'lat'])
        for k in [self.population_num, self.select_num]:
            new_groups = []
            for front in fronts:
                if len(front) + len(new_groups) <= k:
                    new_groups += [t[i] for i in front]
                else:
                    sort_list = self.crowding_distance(t, front, ['err', 'lat'])
                    #new_groups += sort_list[:k-len(self.keep_top_k[k])]
                    new_groups += sort_list[:k-len(new_groups)]
            self.keep_top_k[k] =  new_groups 

        self.pareto_front = [{**self.vis_dict[t[i]], 'id': t[i]} for i in fronts[0]]
        self.pareto_front.sort(key=lambda x: x['err'])
        self.pareto_front = [x['id'] for x in self.pareto_front]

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
            for cand in self.keep_top_k[self.population_num]:
                self.memory[-1].append(cand)
            
            # sort and get the top
            self.update_top(self.candidates, ['err', 'lat', 'memory'])

            print('epoch = {} : top {} result'.format(
                self.epoch, len(self.pareto_front)))
            for i, cand in enumerate(self.pareto_front):
                print('{} Top-1 err = {}, Latency = {} ms, Memory = {} MiB'.format(
                        cand, 
                        self.vis_dict[cand]['err'], 
                        self.vis_dict[cand]['lat'],
                        self.vis_dict[cand]['memory']))

            # offspring 
            mutation = self.get_mutation(
                self.select_num, self.mutation_num, self.m_prob)
            crossover = self.get_crossover(self.select_num, self.crossover_num)
            self.candidates = mutation + crossover
            self.get_random(self.population_num)

            self.epoch += 1

            self.save_checkpoint()

        for i, cand in enumerate(self.pareto_front):
            print('{} Top-1 err = {}, Latency = {} ms'.format(
                    cand, 
                    self.vis_dict[cand]['err'], 
                    self.vis_dict[cand]['lat']))

def domiates(cand1, cand2, objectives):
    ''' Whether cand1 dominates cand2 
    Input:
        cand1[Dict]: candidate solution 1
        cand2[Dict]: candidate solution 2
        objectives: metrics to be optimized/compared in this function
    '''
    out_ = True
    equal_flag = True
    for obj in objectives:
        # assume smaller is better, 
        # and no equal exists
        out_ = out_ and (cand1[obj] <= cand2[obj]) 
        equal_flag = equal_flag and (cand1[obj] == cand2[obj])
    if equal_flag:
        out_ = False
    return out_


#Function to carry out NSGA-II's fast non dominated sort
def fast_non_dominated_sort(candidates, objectives):
    '''
    Input:
        candidates: list of candidate solutions, each solution is a dictionary
        objectives: list of objective results
    Output:
        fronts: list of pareto front (index form of candidates), each front is a list of candidate indices
    '''


    S = [[] for i in range(len(candidates))]
    fronts = [[]]
    n = [0 for i in range(len(candidates))]
    rank = [0 for i in range(len(candidates))]

    for p in range(len(candidates)):
        S[p] = []
        n[p] = 0
        for q in range(len(candidates)):
            if domiates(candidates[p], candidates[q], objectives):
                if q not in S[p]:
                    S[p].append(q)
            elif domiates(candidates[q], candidates[p], objectives):
                n[p] = n[p] + 1

        if n[p] == 0:
            rank[p] = 0
            if p not in fronts[0]:
                fronts[0].append(p)

    i = 0
    while(fronts[i] != []):
        Q=[]
        for p in fronts[i]:
            for q in S[p]:
                n[q] =n[q] - 1
                if( n[q]==0):
                    rank[q]=i+1
                    if q not in Q:
                        Q.append(q)
        i = i+1
        fronts.append(Q)

    del fronts[len(fronts)-1]
    return fronts

#Function to calculate crowding distance
def crowding_distance(candidates, front, objectives):
    '''
        candidates: list of candidate solutions, each solution is a dictionary containing objective results
        front: a list of candidate indices in pareto front ranking K 
        objectives: list of objective to optimize
    '''
    sort_list = []
    for i in front:
        candidates[i]['distance'] = 0
        sort_list.append(candidates[i])
        
    for obj in objectives:
        sort_list.sort(key=lambda x: x[obj], reverse=False)
        sort_list[0]['distance'] = math.inf
        sort_list[-1]['distance'] = math.inf
        normalize = abs(sort_list[-1][obj] - sort_list[0][obj])
        for i in range(1, len(sort_list)-1):
            sort_list[i]['distance'] += (sort_list[i+1][obj] - sort_list[i-1][obj])/normalize

    sort_list.sort(key=lambda x: x['distance'], reverse=True)
    return sort_list

def test_nsga():
    candidate_samples = [
        {'err': 0.05, 'lat': 0.15},
        {'err': 0.1, 'lat': 0.1},
        {'err': 0.1, 'lat': 0.05},
        {'err': 0.2, 'lat': 0.2},
        {'err': 0.14, 'lat': 0.23},
        {'err': 0.18, 'lat': 0.22},
        {'err': 0.22, 'lat': 0.18},
        {'err': 0.3, 'lat': 0.3},
    ]
    fronts = fast_non_dominated_sort(candidate_samples, ['err', 'lat'])
    print('Fronts:', fronts)
    for front in fronts:
        lists = crowding_distance(candidate_samples, front, ['err', 'lat'])
        print(lists)
        for i in front:
            print(candidate_samples[i])


def main():
    '''
    使用NSGA2遗传算法进行架构搜索，精度在服务器上测，latency在板子上实测
    在每次通过遗传算法采样得到某个架构后，通过ea文件里的is_legal函数得到这个架构对应的accuracy和latency
    得到accuracy函数见ea.py里的AccLookupTable的get_value
    得到latency函数见connect.py里的PerfLookupTable的get_value
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument('--log-dir', type=str, default='./checkpoints')
    parser.add_argument('--exp_name', type=str, default='./checkpoints')
    parser.add_argument('--max-epochs', type=int, default=20)
    parser.add_argument('--select-num', type=int, default=10)
    parser.add_argument('--population-num', type=int, default=50)
    parser.add_argument('--m_prob', type=float, default=0.1)
    parser.add_argument('--crossover-num', type=int, default=20)
    parser.add_argument('--mutation-num', type=int, default=25)
    parser.add_argument('--lat-limit', type=float, default=58)
    parser.add_argument('--max-train-iters', type=int, default=200)
    parser.add_argument('--max-test-iters', type=int, default=40)
    parser.add_argument('--train-batch-size', type=int, default=128)
    parser.add_argument('--test-batch-size', type=int, default=200)
    #Supernet Settings
    parser.add_argument('--layers', type=int, default=20, help='batch size')
    parser.add_argument('--num_choices', type=int, default=5, help='number choices per layer')
    parser.add_argument('--supernet_path', type=str, default='./checkpoints_jittor/log_spos_largespace_c10_train_supernet_jittor_best.pth')
    #parser.add_argument('--supernet_path', type=str, default='./checkpoints_jittor/log_spos_largespace_c100_train_supernet_jittor_best.pth')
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
    parser.add_argument('--err_table_path', type=str, default='./err_CIFAR100_tables.txt')
    args = parser.parse_args()
    args.device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    t = time.time()

    searcher = NSGA2(args)

    searcher.search()

    print('total searching time = {:.2f} hours'.format(
        (time.time() - t) / 3600))

if __name__ == '__main__':
    main()
    #test_nsga()
