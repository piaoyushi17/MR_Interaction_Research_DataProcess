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

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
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


def create_visualization(results_df):
    """
    创建数据可视化图表
    """
    # 创建一个更大的图表
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 图1: 柱状图 - PanelDuration平均值
    colors = sns.color_palette("husl", len(results_df))
    bars = ax1.bar(results_df['条件'], results_df['PanelDuration平均值'],
                   color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    # 在柱子上显示数值
    for i, (bar, value) in enumerate(zip(bars, results_df['PanelDuration平均值'])):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.4f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax1.set_xlabel('实验条件', fontsize=14, fontweight='bold')
    ax1.set_ylabel('PanelDuration 平均值 (秒)', fontsize=14, fontweight='bold')
    ax1.set_title('各条件下的 PanelDuration 平均值对比', fontsize=16, fontweight='bold', pad=20)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)

    # 图2: 文件数量柱状图
    bars2 = ax2.bar(results_df['条件'], results_df['文件数量'],
                    color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    # 在柱子上显示数值
    for bar, value in zip(bars2, results_df['文件数量']):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(value)}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax2.set_xlabel('实验条件', fontsize=14, fontweight='bold')
    ax2.set_ylabel('文件数量', fontsize=14, fontweight='bold')
    ax2.set_title('各条件的样本数量', fontsize=16, fontweight='bold', pad=20)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)

    plt.tight_layout()

    # 保存图表
    output_image = "panel_duration_analysis.png"
    plt.savefig(output_image, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"图表已保存到: {output_image}")

    # 显示图表
    plt.show()

    return output_image


def analyze_data():
    """分析数据的主函数"""

    # 数据文件夹路径
    data_root = r"E:\ExperimentData\DataLogger"

    # 检查文件夹是否存在
    if not os.path.exists(data_root):
        print(f"错误: 找不到数据文件夹 {data_root}")
        return

    # 存储每个条件的所有PanelDuration值
    condition_data = defaultdict(list)

    # 遍历P01, P02, P03文件夹
    participant_folders = ["P01", "P02", "P03"]

    print("开始分析数据...")
    print("=" * 60)

    for participant in participant_folders:
        participant_path = os.path.join(data_root, participant)

        if not os.path.exists(participant_path):
            print(f"警告: 找不到文件夹 {participant}")
            continue

        print(f"\n正在处理 {participant}...")

        # 获取所有CSV文件
        csv_files = [f for f in os.listdir(participant_path) if f.endswith('.csv')]

        print(f"  找到 {len(csv_files)} 个CSV文件")

        # 处理每个CSV文件
        for csv_file in csv_files:
            # 提取条件
            condition = extract_condition_from_filename(csv_file)

            if condition is None:
                print(f"  警告: 无法从文件名提取条件: {csv_file}")
                continue

            # 读取CSV文件
            file_path = os.path.join(participant_path, csv_file)
            try:
                df = pd.read_csv(file_path)

                # 检查是否有PanelDuration列
                if 'PanelDuration' not in df.columns:
                    print(f"  警告: {csv_file} 中没有找到 PanelDuration 列")
                    continue

                # 计算该文件的PanelDuration平均值
                avg_duration = df['PanelDuration'].mean()
                condition_data[condition].append(avg_duration)

                print(f"  {csv_file}: 条件={condition}, 平均PanelDuration={avg_duration:.3f}")

            except Exception as e:
                print(f"  错误: 读取 {csv_file} 时出错: {e}")

    # 计算每个条件的总平均值
    print("\n" + "=" * 60)
    print("分析结果: 每个C条件下的PanelDuration平均值")
    print("=" * 60)

    if not condition_data:
        print("没有找到任何数据")
        return

    # 按条件编号排序
    sorted_conditions = sorted(condition_data.keys(),
                              key=lambda x: int(x[1:]))  # C1 -> 1, C2 -> 2

    results = []
    for condition in sorted_conditions:
        values = condition_data[condition]
        overall_avg = sum(values) / len(values)
        results.append({
            '条件': condition,
            '文件数量': len(values),
            'PanelDuration平均值': overall_avg
        })
        print(f"\n{condition}:")
        print(f"  文件数量: {len(values)}")
        print(f"  PanelDuration平均值: {overall_avg:.4f}")

    # 保存结果到CSV
    output_file = "panel_duration_results.csv"
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_file, index=False, encoding='utf-8-sig')

    print("\n" + "=" * 60)
    print(f"结果已保存到: {output_file}")
    print("=" * 60)

    # 创建可视化图表
    print("\n正在生成可视化图表...")
    create_visualization(results_df)


if __name__ == "__main__":
    analyze_data()
    print("\n分析完成！按任意键退出...")
    input()
