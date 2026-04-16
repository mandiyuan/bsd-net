"""
run_bsdnet_fixed.py
BSD-Net 修正版 - 移除 u 作为输入变量
"""

import os
import sys
import json
import numpy as np
from glob import glob

sys.path.insert(0, './ND2')
sys.path.insert(0, './PINN4SOH')

from ND2 import GDExpr, MCTS, RewardSolver

# ==================== 配置 ====================
DATASETS = ['XJTU', 'TJU', 'MIT', 'HUST']
EPISODE_LIMIT = 5000
MAX_TOKEN_NUM = 30
MAX_COEFF_NUM = 5


# =============================================

class BSDNetFixed:
    def __init__(self, dataset='XJTU'):
        print(f'\n初始化 BSD-Net (修正版)...')
        print(f'数据集: {dataset}')

        self.data = self._load_data(dataset)

        # 关键修正：变量只包含特征和时间，不包含 u
        self.vars_node = [f'v{i}' for i in range(1, 17)] + ['t']

        self.rewarder = self._init_rewarder()
        print(f'✓ 初始化完成，使用 {self.data["N"]} 个电池')
        print(f'  输入变量: {self.vars_node}')
        print(f'  预测目标: SOH (u)')

    def _load_data(self, dataset):
        data_dir = f'./data/nd2_format/{dataset}'
        json_files = glob(os.path.join(data_dir, '**', '*.json'), recursive=True)

        print(f'  找到 {len(json_files)} 个电池')

        all_features = []
        all_soh = []

        for f in json_files:
            with open(f, 'r') as fp:
                d = json.load(fp)
            all_features.append(np.array(d['x']))
            all_soh.append(np.array(d['y']))

        min_len = min(len(f) for f in all_features)
        features = np.stack([f[:min_len] for f in all_features], axis=1)
        soh = np.stack([s[:min_len] for s in all_soh], axis=1)

        N = len(json_files)
        T = min_len

        # 时间变量（归一化）
        time = np.arange(T).reshape(-1, 1) / T
        time = np.repeat(time, N, axis=1)

        print(f'  数据形状: T={T}, N={N}')

        A = np.ones((N, N))
        G = np.array([[i, j] for i in range(N) for j in range(N) if i != j])

        return {
            'A': A, 'G': G,
            'x': features,
            'y': soh,
            't': time,
            'N': N,
            'T': T
        }

    def _init_rewarder(self):
        # 输入：16个特征 + 时间 t
        Xv = {f'v{i}': self.data['x'][:, :, i] for i in range(16)}
        Xv['t'] = self.data['t']

        return RewardSolver(
            Xv=Xv,
            Xe={},
            A=self.data['A'],
            G=self.data['G'],
            Y=self.data['y'],  # 预测目标：SOH
        )

    def search(self, episode_limit=5000):
        print(f'\n开始搜索 (最多 {episode_limit} 轮)...')

        mcts = MCTS(
            rewarder=self.rewarder,
            ndformer=None,
            vars_node=self.vars_node,
            vars_edge=[],
            binary=['add', 'sub', 'mul', 'div', 'pow'],
            unary=['neg', 'exp', 'logabs', 'sin', 'cos', 'tanh', 'sigmoid'],
            constant=['1', '2', '3', '4', '5'],
            max_token_num=MAX_TOKEN_NUM,
            max_coeff_num=MAX_COEFF_NUM,
            beam_size=10,
            log_per_episode=500,
            use_random_simulate=True,
        )

        mcts.fit(['node'], episode_limit=episode_limit)
        return mcts.best_model, mcts.best_metric

    def get_equation(self, prefix):
        return GDExpr.prefix2str(prefix)


def main():
    print('=' * 60)
    print('BSD-Net 修正版实验')
    print('=' * 60)

    all_results = {}

    for dataset in DATASETS:
        print(f'\n\n{"=" * 60}')
        print(f'处理数据集: {dataset}')
        print('=' * 60)

        bsdnet = BSDNetFixed(dataset=dataset)
        best_model, metrics = bsdnet.search(episode_limit=EPISODE_LIMIT)

        equation = bsdnet.get_equation(best_model)
        all_results[dataset] = {'equation': equation, 'metrics': metrics}

        result_file = f'results_fixed_{dataset}.txt'
        with open(result_file, 'w') as f:
            f.write(f'Dataset: {dataset}\n')
            f.write(f'Equation: {equation}\n')
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    f.write(f'{k}: {v:.6f}\n')

        print(f'\n✅ 保存到 {result_file}')
        print(f'📐 公式: {equation}')
        print(f'📊 R²: {metrics.get("R2", 0):.6f}')
        print(f'📊 RMSE: {metrics.get("RMSE", 0):.6f}')

    # 汇总
    print('\n' + '=' * 60)
    print('汇总结果')
    print('=' * 60)
    for dataset, res in all_results.items():
        print(f'{dataset}: R²={res["metrics"].get("R2", 0):.6f}, RMSE={res["metrics"].get("RMSE", 0):.6f}')
        print(f'   公式: {res["equation"]}')


if __name__ == '__main__':
    main()