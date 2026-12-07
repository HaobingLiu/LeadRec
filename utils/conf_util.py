import yaml
import os.path as osp
from utils import get_root_dir
import argparse
import torch

device = torch.device('cuda:0')

class DictToObject(object):
    def __init__(self, d):
        self.__dict__.update(d)

    def __repr__(self):
        return str(self.__dict__)


class Cfg:
    def __init__(self, file_name):
        file_path = osp.join(get_root_dir(), 'conf', file_name)
        with open(file_path, "r") as f:
            conf = yaml.safe_load(f)
            self.dataset_args = DictToObject(conf.get('dataset_args', {}))
            self.model_args = DictToObject(conf.get('model_args', {}))
            self.run_args = DictToObject(conf.get('run_args', {}))

def parameter_parser():
    parser = argparse.ArgumentParser(description="Run model.")
    parser.add_argument('-dim', default=1975, type=int)
    parser.add_argument('-diff_dropout_rate', default=0.1, type=float)
    parser.add_argument('-depth', default=2, type=int)
    parser.add_argument('-num_heads', default=5, type=int)
    parser.add_argument('-mlp_ratio', default=4.0, type=float)
    parser.add_argument('-timestamps', default=10, type=int)
    parser.add_argument('--device', type=str, default=device, help='')
    parser.add_argument('-T_hat', default=9, type=int)
    return parser.parse_args()
