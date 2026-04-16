"""
run_experiments.py
运行小样本实验和迁移学习实验
"""

import os
import json
import numpy as np
from bsdnet_lithium import BSDNetLithium
from ND2.GDExpr import GDExpr


def small_sample_experiment():
    """小样本实验（复现论文 Table 4）"""
    results = {}

    for n_batteries in [1, 2, 3, 4]:
        print(f'\n=== Training with {n_batteries} batteries ===')

        bsdnet = BSDNetLithium(
            dataset='XJTU',
            batch='2C',
            ndformer_path='./weights/checkpoint.pth'
        )

        # 限制训练电池数量
        bsdnet.data['x'] = bsdnet.data['x'][:, :n_batteries, :]
        bsdnet.data['y'] = bsdnet.data['y'][:, :n_batteries]

        # 重新设置数据
        bsdnet._set_data()
        bsdnet.rewarder = bsdnet._init_rewarder()

        # 搜索
        best_model, metrics = bsdnet.search(episode_limit=2000)

        results[n_batteries] = {
            'model': GDExpr.prefix2str(best_model),
            'RMSE': metrics.get('RMSE', np.nan),
            'R2': metrics.get('R2', np.nan)
        }

        print(f'Results: RMSE={metrics.get("RMSE"):.6f}, R2={metrics.get("R2"):.6f}')

    # 保存结果
    with open('results_small_sample.json', 'w') as f:
        json.dump(results, f, indent=2)

    return results


def transfer_learning_experiment():
    """迁移学习实验（复现论文 Table 5）"""
    results = {}

    source_target_pairs = [
        ('XJTU', 'TJU'),
        ('XJTU', 'MIT'),
        ('TJU', 'XJTU'),
        ('MIT', 'HUST'),
    ]

    for source, target in source_target_pairs:
        print(f'\n=== Transfer {source} -> {target} ===')

        # 在源域预训练
        bsdnet_source = BSDNetLithium(dataset=source, ndformer_path='./weights/checkpoint.pth')
        best_model, _ = bsdnet_source.search(episode_limit=2000)

        # 在目标域微调
        bsdnet_target = BSDNetLithium(dataset=target, ndformer_path='./weights/checkpoint.pth')

        # 固定符号结构，只微调参数
        # ... 微调逻辑

        results[f'{source}_to_{target}'] = {
            'discovered_model': GDExpr.prefix2str(best_model)
        }

    return results


if __name__ == '__main__':
    print('Running small sample experiments...')
    small_sample_experiment()

    print('\nRunning transfer learning experiments...')
    transfer_learning_experiment()