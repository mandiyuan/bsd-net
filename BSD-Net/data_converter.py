"""
data_converter.py
将锂电池 CSV 数据转换为 ND² 格式的 JSON 文件
请将此文件放在 D:\BSD-Net\ 目录下运行
"""

import os
import json
import numpy as np
import pandas as pd
from glob import glob
from tqdm import tqdm

# ==================== 修改这里的路径 ====================
# 你的数据现在在 D:\BSD-Net\data\ 下
DATA_ROOT = r'D:\BSD-Net\data'
# ========================================================

def convert_csv_to_ND2(csv_path, output_path):
    """转换单个 CSV 文件"""
    try:
        df = pd.read_csv(csv_path)

        # 16个特征列（前16列）
        feature_cols = df.columns[:16].tolist()
        features = df[feature_cols].values  # (T, 16)

        # SOH = capacity / initial capacity
        capacity = df['capacity'].values
        soh = capacity / capacity[0]

        # 导数
        dsoh = np.gradient(soh)

        # ND² 格式
        # 单电池：1个节点，自环边
        data = {
            'A': [[1]],
            'G': [[0, 0]],
            'x': features.tolist(),
            'y': soh.tolist(),
            'dx': dsoh.tolist(),
        }

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)

        return True
    except Exception as e:
        print(f'  错误: {os.path.basename(csv_path)} - {e}')
        return False

def convert_dataset(data_path, output_path, dataset_name):
    """转换一个数据集的所有 CSV"""
    if not os.path.exists(data_path):
        print(f'  跳过: {data_path} 不存在')
        return

    # 递归查找所有 CSV 文件
    csv_files = glob(os.path.join(data_path, '**', '*.csv'), recursive=True)

    if len(csv_files) == 0:
        print(f'  警告: {data_path} 中没有找到 CSV 文件')
        return

    print(f'  找到 {len(csv_files)} 个 CSV 文件')

    os.makedirs(output_path, exist_ok=True)

    success = 0
    for csv_path in tqdm(csv_files, desc=f'  Converting {dataset_name}', leave=False):
        # 保持原有目录结构
        rel_path = os.path.relpath(csv_path, data_path)
        output_file = os.path.join(output_path, rel_path.replace('.csv', '.json'))

        if convert_csv_to_ND2(csv_path, output_file):
            success += 1

    print(f'  成功转换 {success}/{len(csv_files)} 个文件')

def main():
    print('='*60)
    print('数据转换工具 - 锂电池 CSV → ND² JSON')
    print('='*60)
    print(f'数据目录: {DATA_ROOT}')

    # 检查数据目录是否存在
    if not os.path.exists(DATA_ROOT):
        print(f'\n错误: 数据目录不存在！')
        print(f'请确认路径: {DATA_ROOT}')
        print(f'或者修改代码中的 DATA_ROOT 变量')
        return

    # 列出可用的数据集
    print('\n找到以下数据集文件夹:')
    datasets_found = []
    for item in os.listdir(DATA_ROOT):
        item_path = os.path.join(DATA_ROOT, item)
        if os.path.isdir(item_path):
            print(f'  📁 {item}')
            datasets_found.append(item)

    if not datasets_found:
        print('\n警告: 没有找到任何数据集文件夹！')
        print('请确保数据放在以下结构:')
        print('  D:\\BSD-Net\\data\\XJTU data\\*.csv')
        print('  D:\\BSD-Net\\data\\TJU data\\...\\*.csv')
        print('  D:\\BSD-Net\\data\\MIT data\\...\\*.csv')
        print('  D:\\BSD-Net\\data\\HUST data\\*.csv')
        return

    # 定义要转换的数据集
    datasets = {
        'XJTU data': 'XJTU',
        'TJU data': 'TJU',
        'MIT data': 'MIT',
        'HUST data': 'HUST'
    }

    output_base = './data/nd2_format'

    print('\n开始转换...')
    for data_folder, short_name in datasets.items():
        data_path = os.path.join(DATA_ROOT, data_folder)
        output_path = os.path.join(output_base, short_name)

        if os.path.exists(data_path):
            print(f'\n处理: {data_folder}')
            convert_dataset(data_path, output_path, short_name)
        else:
            print(f'\n跳过: {data_folder} (不存在)')

    print('\n' + '='*60)
    print(f'转换完成！输出目录: {output_base}')
    print('='*60)

if __name__ == '__main__':
    main()