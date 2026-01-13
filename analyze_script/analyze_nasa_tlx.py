#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析NASA-TLX量表数据
统计各模式（C1/C2/C3）的NASA量表平均分
"""

import pandas as pd
import os
from analyze_utils import AnalysisConfig, PathManager, DataLoader, CSVExporter


def analyze_nasa_tlx():
    """
    分析NASA-TLX量表数据，统计各模式的平均分
    """
    print("=" * 60)
    print("NASA-TLX 量表分析")
    print("=" * 60)

    # 加载最新的主观量表数据
    df = DataLoader.load_latest_subjective_scale()
    if df is None:
        print("Error: Failed to load subjective scale data")
        return

    # NASA-TLX量表的列定义（使用列索引避免编码问题）
    # 每个部分包含：当前模式、脑力需求、体力需求、时间压力、绩效、努力程度、挫败感
    nasa_sections = [
        {
            'name': '第一部分',
            'mode_idx': 15,  # 9、当前模式
            'dimensions': {
                '脑力需求': 16,    # 10、脑力需求
                '体力需求': 17,    # 11、体力需求
                '时间压力': 18,    # 12、时间压力
                '绩效': 19,        # 13、绩效
                '努力程度': 20,    # 14、努力程度
                '挫败感': 21       # 15、挫败感
            }
        },
        {
            'name': '第二部分',
            'mode_idx': 36,  # 30、当前模式
            'dimensions': {
                '脑力需求': 37,    # 31、脑力需求
                '体力需求': 38,    # 32、体力需求
                '时间压力': 39,    # 33、时间压力
                '绩效': 40,        # 34、绩效
                '努力程度': 41,    # 35、努力程度
                '挫败感': 42       # 36、挫败感
            }
        },
        {
            'name': '第三部分',
            'mode_idx': 57,  # 51、当前模式
            'dimensions': {
                '脑力需求': 58,    # 52、脑力需求
                '体力需求': 59,    # 53、体力需求
                '时间压力': 60,    # 54、时间压力
                '绩效': 61,        # 55、绩效
                '努力程度': 62,    # 56、努力程度
                '挫败感': 63       # 57、挫败感
            }
        }
    ]

    # 将所有数据展开成长格式
    all_data = []
    for section in nasa_sections:
        mode_idx = section['mode_idx']
        for idx, row in df.iterrows():
            mode = f"C{int(row.iloc[mode_idx])}"
            record = {'模式': mode}

            # 提取该行该部分的所有NASA维度数据
            for dim_name, col_idx in section['dimensions'].items():
                record[dim_name] = row.iloc[col_idx]

            all_data.append(record)

    # 转换为DataFrame
    long_df = pd.DataFrame(all_data)

    # 计算每个模式的各维度平均分
    print("\n按模式统计NASA-TLX各维度平均分：")
    print("-" * 60)

    results = []
    for mode in ['C1', 'C2', 'C3']:
        mode_data = long_df[long_df['模式'] == mode]
        result = {'模式': mode}

        print(f"\n{mode} (n={len(mode_data)}):")
        for dim_name in ['脑力需求', '体力需求', '时间压力', '绩效', '努力程度', '挫败感']:
            mean_val = mode_data[dim_name].mean()
            std_val = mode_data[dim_name].std()
            result[f'{dim_name}_平均'] = mean_val
            result[f'{dim_name}_标准差'] = std_val
            print(f"  {dim_name}: {mean_val:.2f} ± {std_val:.2f}")

        # 计算总体平均分
        dim_cols = ['脑力需求', '体力需求', '时间压力', '绩效', '努力程度', '挫败感']
        overall_mean = mode_data[dim_cols].mean().mean()
        result['总体平均分'] = overall_mean
        print(f"  总体平均分: {overall_mean:.2f}")

        results.append(result)

    # 转换为DataFrame并保存
    results_df = pd.DataFrame(results)

    # 设置输出路径
    path_manager = PathManager('nasa_tlx')
    path_manager.create_output_dir()
    timestamp = AnalysisConfig.get_timestamp()

    # 保存详细结果
    csv_path = path_manager.get_csv_path('nasa_tlx_by_mode', timestamp, 'summary')
    CSVExporter.save_dataframe(results_df, csv_path)

    # 保存原始长格式数据（可选，用于进一步分析）
    csv_path_detailed = path_manager.get_csv_path('nasa_tlx_by_mode', timestamp, 'detailed')
    CSVExporter.save_dataframe(long_df, csv_path_detailed, sort_columns=['模式'])

    print("\n" + "=" * 60)
    print("分析完成！")
    print("=" * 60)


if __name__ == "__main__":
    analyze_nasa_tlx()
