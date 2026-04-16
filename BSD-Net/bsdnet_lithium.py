"""
bsdnet_lithium.py
BSD-Net for Lithium-ion Battery Degradation Discovery
"""

import os
import json
import numpy as np
import torch
from glob import glob

# 添加路径
import sys

sys.path.insert(0, './ND2')
sys.path.insert(0, './PINN4SOH')

from ND2.model import NDformer
from ND2.search import MCTS
from ND2.GDExpr import GDExpr
from ND2.search.reward_solver import RewardSolver


class BSDNetLithium:
    def __init__(self,
                 dataset='XJTU',
                 ndformer_path='./weights/checkpoint.pth',
                 device='cuda'):

        self.dataset = dataset
        self.device = device if torch.cuda.is_available() else 'cpu'

        print(f'Using device: {self.device}')
        print(f'Loading dataset: {dataset}')

        # 1. 加载转换后的数据
        self.data = self._load_nd2_data()

        # 2. 初始化 NDformer
        self.ndformer = NDformer(device=self.device)
        if os.path.exists(ndformer_path):
            self.ndformer.load(ndformer_path, weights_only=False)
            print(f'Loaded pretrained weights from {ndformer_path}')
            use_random = False
        else:
            print(f'Warning: {ndformer_path} not found. Using random policy.')
            self.ndformer = None
            use_random = True

        # 3. 设置数据到 NDformer
        if self.ndformer is not None:
            self._set_data()

        # 4. 初始化 RewardSolver
        self.rewarder = self._init_rewarder()
        self.use_random = use_random

    def _load_nd2_data(self):
        """加载转换后的 ND² 格式数据"""
        data_dir = f'./data/nd2_format/{self.dataset}'

        # 查找所有 JSON 文件
        json_files = glob(os.path.join(data_dir, '**', '*.json'), recursive=True)
        print(f'  Found {len(json_files)} JSON files')

        # 读取所有电池的数据
        all_features = []
        all_soh = []

        for f in json_files[:10]:  # 先用前10个电池测试，可以改成全部
            with open(f, 'r') as fp:
                data = json.load(fp)

            features = np.array(data['x'])  # (T, 16)
            soh = np.array(data['y'])  # (T,)

            all_features.append(features)
            all_soh.append(soh)

        # 对齐时间步
        min_len = min(len(f) for f in all_features)
        features = np.stack([f[:min_len] for f in all_features], axis=1)  # (T, N, 16)
        soh = np.stack([s[:min_len] for s in all_soh], axis=1)  # (T, N)

        N = len(json_files[:10])
        T = min_len

        print(f'  Data shape: T={T}, N={N}, features={features.shape}')

        # 构建图结构（全连接）
        A = np.ones((N, N))
        G = np.array([[i, j] for i in range(N) for j in range(N) if i != j])

        return {
            'A': A, 'G': G,
            'x': features, 'y': soh,
            'dx': np.gradient(soh, axis=0),
            'N': N, 'T': T
        }

    def _set_data(self):
        """设置 NDformer 数据"""
        self.ndformer.set_data(
            Xv={f'v{i}': self.data['x'][:, :, i] for i in range(16)},
            Xe={},
            A=self.data['A'],
            G=self.data['G'],
            Y=self.data['y'],
            root_type='node',
            cache_data_emb=True,
        )

    def _init_rewarder(self):
        """初始化奖励计算器"""
        return RewardSolver(
            Xv={f'v{i}': self.data['x'][:, :, i] for i in range(16)},
            Xe={},
            A=self.data['A'],
            G=self.data['G'],
            Y=self.data['y'],
        )

    def search(self, episode_limit=1000):
        """执行符号回归搜索"""
        print(f'\nStarting search (episode_limit={episode_limit})...')

        mcts = MCTS(
            rewarder=self.rewarder,
            ndformer=self.ndformer,
            vars_node=[f'v{i}' for i in range(1, 17)],
            vars_edge=[],
            binary=['add', 'sub', 'mul', 'div', 'pow'],
            unary=['neg', 'exp', 'logabs', 'sin', 'cos', 'tanh', 'sigmoid'],
            constant=['1', '2', '3', '4', '5'],
            max_token_num=30,
            max_coeff_num=5,
            beam_size=10,
            log_per_episode=100,
            use_random_simulate=self.use_random,
        )

        mcts.fit(['node'], episode_limit=episode_limit)

        return mcts.best_model, mcts.best_metric

    def evaluate(self, prefix):
        """评估发现的公式"""
        return self.rewarder.evaluate(prefix, {})


def main():
    print('=' * 60)
    print('BSD-Net for Lithium-ion Battery Degradation')
    print('=' * 60)

    # 运行 BSD-Net
    bsdnet = BSDNetLithium(
        dataset='XJTU',  # 可选: XJTU, TJU, MIT, HUST
        ndformer_path='./weights/checkpoint.pth'
    )

    best_model, metrics = bsdnet.search(episode_limit=500)

    print('\n' + '=' * 60)
    print('DISCOVERED DEGRADATION DYNAMICS:')
    print(GDExpr.prefix2str(best_model))
    print('\nMetrics:')
    for k, v in metrics.items():
        print(f'  {k}: {v}')
    print('=' * 60)


if __name__ == '__main__':
    main()