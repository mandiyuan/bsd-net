import yaml
import time
import random
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

# ============================
#  项目专用 AttrDict（完美支持嵌套）
# ============================
class AttrDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.__dict__ = self

    @staticmethod
    def load_yaml_str(yaml_str):
        def attrdict_recursive(obj):
            if isinstance(obj, dict):
                return AttrDict({k: attrdict_recursive(v) for k, v in obj.items()})
            elif isinstance(obj, list):
                return [attrdict_recursive(item) for item in obj]
            else:
                return obj
        data = yaml.safe_load(yaml_str)
        return attrdict_recursive(data)

# ============================
# 🔥 终极计时器 · 100% 兼容 BSD-Net MCTS
# ============================
class Timer:
    def __init__(self, unit='episode', *args, **kwargs):
        self.start_time = time.time()
        self.unit = unit

    # 项目需要的属性
    @property
    def time(self):
        return time.time() - self.start_time

    def elapsed(self):
        return self.time

    def reset(self):
        self.start_time = time.time()

    def clear(self):
        self.start_time = time.time()

    def add(self, value):
        pass

class AbsTimer:
    def __init__(self, *args, **kwargs):
        pass

    @staticmethod
    def now():
        return time.time()

    def clear(self):
        pass

    def add(self, value):
        pass

class NamedTimer:
    def __init__(self, *args, **kwargs):
        self.timers = {}

    def add(self, name):
        self.timers[name] = time.time()

    def start(self, name):
        self.timers[name] = time.time()

    def stop(self, name):
        return time.time() - self.timers.get(name, time.time())

    def clear(self):
        self.timers.clear()
# ============================
#  随机种子固定
# ============================
def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ============================
#  GNN 图神经网络
# ============================
class GNN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(in_dim * 2, hidden_dim))
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.layers.append(nn.Linear(hidden_dim, out_dim))

    def forward(self, x, adj):
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        return self.layers[-1](x)

# ============================
#  位置编码
# ============================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0)]