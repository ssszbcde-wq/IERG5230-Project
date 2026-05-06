import os
import time
import ast
import paramiko

# Connect to Computer B
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())


class PerfLookupTable:
    def __init__(self, table_file, save_interval=60):
        self.table_file = table_file
        self.table = {}
        self.load_table()
        self.save_interval = save_interval
        self.last_save_time = time.time()
        ssh.connect('192.168.2.72', username='', password='') #连接插板子的主机，和板子通讯
        self.ssh_shell = ssh.invoke_shell()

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

    def get_value(self, key):
        '''
        若某个架构之前已经实测过并保存至self.table里，则直接读取，反之，则调用fetch_info_online实测latency
        '''
        if key not in self.table.keys():
            value = fetch_info_online(self.ssh_shell, key)
            
            if value == (-1, -1):
                return -1, -1
        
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


def fetch_info_online(ssh_shell, choice=None):

    #Using docker to run the eval on the chips，get latency and memory
    TIME_TH = 90 # seconds
    choicestr = listint2str(choice)
    t = time.time()
    ssh_shell.send("echo hello \n")
    ssh_shell.send("dockrun sh -c 'cd NAS/Single-Path-One-Shot-NAS && python test.py \
                    --choice {}' \n".format(choicestr))
    output = ""
    newout = ""
    while not ssh_shell.exit_status_ready() and time.time() - t < TIME_TH:
        if ssh_shell.recv_ready():
            newout = ssh_shell.recv(1024).decode()
            output += newout
        if time.time() - t > 4 and "(base)" in newout:
            break
        
    try:
        latency, memory = parse_output(output)
        print('Latency: {} ms'.format(latency))
        print('Memory: {} MiB'.format(memory))
    except Exception as e:
        print('An error occured:', e)
        return -1, -1
    else:
        return latency, memory

def listint2str(list):
    '''
    Input: list of int, e.g., [1, 2, 3, 1, 2, 3, 4, 5, 6]
    Output: string of list of int, e.g., '123123456'
    '''
    str2intdict = {10:'x', 11:'y'}
    str2intdict.update({i: '{}'.format(i) for i in range(10)})
    return ''.join([str2intdict[i] for i in list])

def str2listint(str):
    '''
    Input: string of list of int, e.g., '123123456'
    Output: list of int, e.g., [1, 2, 3, 1, 2, 3, 4, 5, 6]
    '''
    return [int(i) for i in str]

def parse_output(output):
    '''
    Input: output of the command
    Output: 
        latency, memory
    '''
    latency, memory = 0, 0
    for line in output.splitlines():
        if 'Total Time(us)' in line:
            latency = float(line.split('Total Time(us): ')[-1]) / 1000.
        if 'Total Memory' in line:
            memory = float(line.split('Total Memory: ')[-1].split('MiB')[0])

    if latency == 0 or memory == 0:
        raise Exception('Failed to parse output: \n{}'.format(output))
    return latency, memory

if __name__ == '__main__':
    #fetch_info_online(choice=[2]*10+[1]*10)
    ssh.connect('192.168.2.72', username='xqq', password='123456')
    ssh_shell = ssh.invoke_shell()
    fetch_info_online(
        ssh_shell,
        choice=[3, 3, 0, 2, 1, 2, 1, 1, 1, 1, 0, 1, 3, 0, 0, 2, 0, 2, 0, 3] # run in RS
          #[0, 1, 0, 1, 3, 1, 3, 3, 2, 0, 3, 0, 1, 0, 2, 1, 1, 2, 0, 0] #run in RS jittor
         
         #[1, 0, 3, 1, 3, 0, 3, 0, 0, 3, 3, 0, 1, 0, 1, 2, 2, 1, 1, 3] # reported
        )
