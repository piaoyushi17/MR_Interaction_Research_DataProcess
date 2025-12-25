#!/usr/bin/env python3
"""
分析实验数据：计算相同C条件下的PanelDuration平均值

这个脚本会自动读取 E:\ExperimentData\DataLogger 文件夹中的所有CSV文件，
并计算每个C条件（C1, C2, C3等）下的PanelDuration平均值。
"""

import os
import pandas as pd
import re
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# 设置样式（使用默认英文字体）
sns.set_style("whitegrid")
sns.set_palette("husl")


def extract_condition_from_filename(filename):
    """
    从文件名中提取C条件
    例如: 10_19_175258_C3_T1_0.csv -> C3
    """
    match = re.search(r'_C(\d+)_', filename)
    if match:
        return f"C{match.group(1)}"
    return None


def create_visualization(results_df, condition_data, output_dir, timestamp):
    """
    创建数据可视化图表

    Args:
        results_df: 汇总结果DataFrame
        condition_data: 原始数据字典 {condition: [values]}
        output_dir: 输出文件夹路径
        timestamp: 时间戳字符串
    """
    # 创建一个更大的图表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 图1: 柱状图 - PanelDuration平均值
    colors = sns.color_palette("husl", len(results_df))
    bars = ax1.bar(results_df['Condition'], results_df['Avg_PanelDuration'],
                   color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    # 在柱子上显示数值
    for i, (bar, value) in enumerate(zip(bars, results_df['Avg_PanelDuration'])):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.3f}s',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax1.set_xlabel('Condition', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Average PanelDuration (seconds)', fontsize=14, fontweight='bold')
    ax1.set_title('Average PanelDuration by Condition', fontsize=16, fontweight='bold', pad=20)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)

    # 图2: 箱线图 - 显示数据分布
    # 准备箱线图数据
    sorted_conditions = sorted(condition_data.keys(), key=lambda x: int(x[1:]))
    box_data = [condition_data[cond] for cond in sorted_conditions]

    bp = ax2.boxplot(box_data, tick_labels=sorted_conditions, patch_artist=True,
                     widths=0.6, showfliers=True,
                     boxprops=dict(linewidth=1.5),
                     whiskerprops=dict(linewidth=1.5),
                     capprops=dict(linewidth=1.5),
                     medianprops=dict(linewidth=2, color='darkred'))

    # 给每个箱子上色
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax2.set_xlabel('Condition', fontsize=14, fontweight='bold')
    ax2.set_ylabel('PanelDuration (seconds)', fontsize=14, fontweight='bold')
    ax2.set_title('PanelDuration Distribution by Condition', fontsize=16, fontweight='bold', pad=20)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)

    plt.tight_layout()

    # 保存图表到输出文件夹（带时间戳）
    png_filename = f"panel_duration_analysis_{timestamp}.png"
    output_image = os.path.join(output_dir, png_filename)
    plt.savefig(output_image, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Chart saved to: {output_image}")

    # 显示图表
    plt.show()

    return output_image


def analyze_data():
    """分析数据的主函数"""

    # 生成时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 数据文件夹路径
    data_root = r"E:\ExperimentData\DataLogger"

    # 创建输出文件夹
    output_dir = "output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    print(f"Analysis timestamp: {timestamp}")

    # 检查文件夹是否存在
    if not os.path.exists(data_root):
        print(f"Error: Data folder not found: {data_root}")
        return

    # 存储每个条件的所有PanelDuration值
    condition_data = defaultdict(list)

    # 自动检测所有P开头的参与者文件夹（如P01, P02, P03, P04等）
    all_folders = os.listdir(data_root)
    participant_folders = sorted([f for f in all_folders
                                  if os.path.isdir(os.path.join(data_root, f))
                                  and re.match(r'^P\d+$', f)])

    if not participant_folders:
        print("Error: No participant folders (P01, P02, etc.) found in data directory")
        return

    print("Starting data analysis...")
    print(f"Found participant folders: {', '.join(participant_folders)}")
    print("=" * 60)

    for participant in participant_folders:
        participant_path = os.path.join(data_root, participant)

        if not os.path.exists(participant_path):
            print(f"Warning: Folder not found: {participant}")
            continue

        print(f"\nProcessing {participant}...")

        # 获取所有CSV文件
        csv_files = [f for f in os.listdir(participant_path) if f.endswith('.csv')]

        print(f"  Found {len(csv_files)} CSV files")

        # 处理每个CSV文件
        for csv_file in csv_files:
            # 提取条件
            condition = extract_condition_from_filename(csv_file)

            if condition is None:
                print(f"  Warning: Cannot extract condition from filename: {csv_file}")
                continue

            # 读取CSV文件
            file_path = os.path.join(participant_path, csv_file)
            try:
                df = pd.read_csv(file_path)

                # 检查是否有PanelDuration列
                if 'PanelDuration' not in df.columns:
                    print(f"  Warning: PanelDuration column not found in {csv_file}")
                    continue

                # 计算该文件的PanelDuration平均值
                avg_duration = df['PanelDuration'].mean()
                condition_data[condition].append(avg_duration)

                print(f"  {csv_file}: Condition={condition}, Avg PanelDuration={avg_duration:.3f}s")

            except Exception as e:
                print(f"  Error: Failed to read {csv_file}: {e}")

    # 计算每个条件的总平均值
    print("\n" + "=" * 60)
    print("Analysis Results: Average PanelDuration by Condition")
    print("=" * 60)

    if not condition_data:
        print("No data found")
        return

    # 按条件编号排序
    sorted_conditions = sorted(condition_data.keys(),
                              key=lambda x: int(x[1:]))  # C1 -> 1, C2 -> 2

    results = []
    for condition in sorted_conditions:
        values = condition_data[condition]
        overall_avg = sum(values) / len(values)
        std_dev = pd.Series(values).std()
        results.append({
            'Condition': condition,
            'File_Count': len(values),
            'Avg_PanelDuration': overall_avg,
            'Std_Dev': std_dev
        })
        print(f"\n{condition}:")
        print(f"  File count: {len(values)}")
        print(f"  Average PanelDuration: {overall_avg:.4f}s")
        print(f"  Standard deviation: {std_dev:.4f}s")

    # 保存结果到CSV（在输出文件夹中，带时间戳）
    csv_filename = f"panel_duration_results_{timestamp}.csv"
    output_file = os.path.join(output_dir, csv_filename)
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_file, index=False, encoding='utf-8-sig')

    print("\n" + "=" * 60)
    print(f"Results saved to: {output_file}")
    print("=" * 60)

    # 创建可视化图表
    print("\nGenerating visualization charts...")
    create_visualization(results_df, condition_data, output_dir, timestamp)


if __name__ == "__main__":
    analyze_data()
    print("\n分析完成！按任意键退出...")
    input()
