#!/usr/bin/env python3
"""
分析每个被试者在不同SliderType下的调节精度

计算每个CSV文件中，每种SliderType最后一次出现时的SliderValue
与OptimalValue之间的绝对误差。
"""

import os
import pandas as pd
import re
import numpy as np
from collections import defaultdict
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns


def extract_info_from_filename(filename):
    """
    从文件名中提取参与者和条件信息
    例如: 10_19_175258_C3_T1_0.csv -> (C3, participant)
    """
    match = re.search(r'_C(\d+)_', filename)
    condition = f"C{match.group(1)}" if match else None
    return condition


def analyze_slider_accuracy():
    """分析slider调节精度的主函数"""

    # 生成时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 数据文件夹路径
    data_root = r"E:\ExperimentData\DataLogger"

    # 创建输出文件夹
    output_dir = "output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Analysis timestamp: {timestamp}")

    # 检查文件夹是否存在
    if not os.path.exists(data_root):
        print(f"Error: Data folder not found: {data_root}")
        return

    # 自动检测所有P开头的参与者文件夹
    all_folders = os.listdir(data_root)
    participant_folders = sorted([f for f in all_folders
                                  if os.path.isdir(os.path.join(data_root, f))
                                  and re.match(r'^P\d+$', f)])

    if not participant_folders:
        print("Error: No participant folders found")
        return

    print("Starting slider accuracy analysis...")
    print(f"Found participant folders: {', '.join(participant_folders)}")
    print("=" * 60)

    # 存储所有分析结果
    all_results = []

    for participant in participant_folders:
        participant_path = os.path.join(data_root, participant)

        print(f"\nProcessing {participant}...")

        # 获取所有CSV文件
        csv_files = [f for f in os.listdir(participant_path) if f.endswith('.csv')]
        print(f"  Found {len(csv_files)} CSV files")

        for csv_file in csv_files:
            # 提取条件
            condition = extract_info_from_filename(csv_file)

            if condition is None:
                print(f"  Warning: Cannot extract condition from: {csv_file}")
                continue

            # 读取CSV文件
            file_path = os.path.join(participant_path, csv_file)
            try:
                df = pd.read_csv(file_path)

                # 检查必要的列
                required_cols = ['SliderType', 'SliderValue', 'OptimalValue']
                if not all(col in df.columns for col in required_cols):
                    print(f"  Warning: Missing required columns in {csv_file}")
                    continue

                # 找到每种SliderType最后一次出现的记录
                slider_types = df['SliderType'].unique()

                for slider_type in slider_types:
                    # 过滤出该SliderType的所有行
                    slider_data = df[df['SliderType'] == slider_type]

                    if len(slider_data) == 0:
                        continue

                    # 获取最后一行
                    last_row = slider_data.iloc[-1]

                    slider_value = last_row['SliderValue']
                    optimal_value = last_row['OptimalValue']

                    # 计算绝对误差
                    absolute_error = abs(slider_value - optimal_value)

                    # 存储结果
                    all_results.append({
                        'Participant': participant,
                        'Condition': condition,
                        'SliderType': slider_type,
                        'SliderValue_Last': slider_value,
                        'OptimalValue': optimal_value,
                        'Absolute_Error': absolute_error
                    })

                print(f"  {csv_file}: {condition}, found {len(slider_types)} slider types")

            except Exception as e:
                print(f"  Error reading {csv_file}: {e}")

    if not all_results:
        print("\nNo data found!")
        return

    # 转换为DataFrame
    results_df = pd.DataFrame(all_results)

    # 计算每个被试者的平均绝对误差（6个绝对差值的平均）
    participant_avg = results_df.groupby('Participant')['Absolute_Error'].mean().reset_index()
    participant_avg.columns = ['Participant', 'Mean_Absolute_Error']

    # 将平均值合并到结果DataFrame
    results_df = results_df.merge(participant_avg, on='Participant', how='left')

    # 保存CSV结果
    csv_filename = f"slider_accuracy_{timestamp}.csv"
    csv_path = os.path.join(output_dir, csv_filename)
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    print("\n" + "=" * 60)
    print(f"Results saved to: {csv_path}")
    print("=" * 60)

    # 生成统计摘要
    print("\nStatistical Summary:")
    print("=" * 60)

    # 按条件和SliderType分组统计
    summary = results_df.groupby(['Condition', 'SliderType'])['Absolute_Error'].agg([
        ('Mean_Error', 'mean'),
        ('Std_Error', 'std'),
        ('Min_Error', 'min'),
        ('Max_Error', 'max'),
        ('Count', 'count')
    ]).round(4)

    print(summary)

    # 创建热力图
    print("\nGenerating heatmap visualization...")
    create_heatmap(results_df, output_dir, timestamp)

    # 创建螺旋线可视化
    print("\nGenerating spiral visualization...")
    create_spiral_visualization(results_df, output_dir, timestamp)

    print("\nAnalysis completed!")


def create_heatmap(results_df, output_dir, timestamp):
    """
    创建热力图可视化

    Args:
        results_df: 结果DataFrame
        output_dir: 输出文件夹
        timestamp: 时间戳
    """
    # 获取所有条件和SliderType
    conditions = sorted(results_df['Condition'].unique(), key=lambda x: int(x[1:]))
    slider_types = sorted(results_df['SliderType'].unique())
    participants = sorted(results_df['Participant'].unique())

    # 为每个条件创建一个子图
    n_conditions = len(conditions)
    fig, axes = plt.subplots(1, n_conditions, figsize=(6 * n_conditions, 8))

    # 如果只有一个条件，确保axes是列表
    if n_conditions == 1:
        axes = [axes]

    for idx, condition in enumerate(conditions):
        # 筛选该条件的数据
        condition_data = results_df[results_df['Condition'] == condition]

        # 创建数据透视表：行=参与者，列=SliderType，值=误差
        pivot_table = condition_data.pivot_table(
            values='Absolute_Error',
            index='Participant',
            columns='SliderType',
            aggfunc='mean'  # 如果有多个相同的组合，取平均
        )

        # 确保所有参与者都在表中
        pivot_table = pivot_table.reindex(participants)

        # 绘制热力图
        sns.heatmap(
            pivot_table,
            annot=True,  # 显示数值
            fmt='.3f',   # 保留3位小数
            cmap='YlOrRd',  # 黄-橙-红色图，值越大颜色越深
            cbar_kws={'label': 'Absolute Error'},
            ax=axes[idx],
            linewidths=0.5,
            linecolor='white'
        )

        axes[idx].set_title(f'{condition}: Slider Adjustment Accuracy',
                           fontsize=14, fontweight='bold', pad=15)
        axes[idx].set_xlabel('Slider Type', fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('Participant', fontsize=12, fontweight='bold')

        # 旋转x轴标签
        axes[idx].set_xticklabels(axes[idx].get_xticklabels(), rotation=45, ha='right')

    plt.tight_layout()

    # 保存图表
    png_filename = f"slider_accuracy_heatmap_{timestamp}.png"
    png_path = os.path.join(output_dir, png_filename)
    plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Heatmap saved to: {png_path}")

    # 显示图表
    plt.show()


def create_spiral_visualization(results_df, output_dir, timestamp):
    """
    创建螺旋线可视化

    Args:
        results_df: 结果DataFrame
        output_dir: 输出文件夹
        timestamp: 时间戳
    """
    # 获取所有条件
    conditions = sorted(results_df['Condition'].unique(), key=lambda x: int(x[1:]))

    # 为每个条件准备数据
    condition_data = {}
    for condition in conditions:
        # 获取该条件下的所有绝对误差，并从小到大排序
        errors = results_df[results_df['Condition'] == condition]['Absolute_Error'].values
        errors_sorted = np.sort(errors)
        condition_data[condition] = errors_sorted

    # 创建图形：左图=所有条件在同一圆心，右图=条件分开
    fig = plt.figure(figsize=(16, 8))

    # 颜色映射
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']  # 为3个条件设置不同颜色

    # ===== 左图：所有条件在同一圆心 =====
    ax_combined = fig.add_subplot(121, projection='polar')

    for idx, condition in enumerate(conditions):
        errors = condition_data[condition]
        n_points = len(errors)

        # 为每个点计算角度（均匀分布）
        # 每个条件使用不同的起始角度偏移，避免重叠
        angle_offset = idx * (2 * np.pi / len(conditions))
        theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False) + angle_offset

        # 半径就是绝对误差值
        r = errors

        # 绘制螺旋线
        ax_combined.plot(theta, r, 'o-', label=condition, color=colors[idx],
                        linewidth=2, markersize=6, alpha=0.7)

    ax_combined.set_title('All Conditions - Spiral Visualization',
                          fontsize=16, fontweight='bold', pad=20)
    ax_combined.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=12)
    ax_combined.set_ylabel('Absolute Error', fontsize=12, labelpad=30)
    ax_combined.grid(True, alpha=0.3)

    # ===== 右图：条件分开，水平排列 =====
    # 使用常规坐标系，手动创建3个极坐标子图
    n_conditions = len(conditions)

    for idx, condition in enumerate(conditions):
        # 为每个条件创建极坐标子图
        ax = fig.add_subplot(1, n_conditions + 1, idx + 2, projection='polar')

        errors = condition_data[condition]
        n_points = len(errors)

        # 角度均匀分布
        theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        r = errors

        # 绘制螺旋线
        ax.plot(theta, r, 'o-', color=colors[idx], linewidth=2, markersize=6, alpha=0.7)

        ax.set_title(f'{condition}', fontsize=14, fontweight='bold', pad=15)
        ax.set_ylabel('Absolute Error', fontsize=10, labelpad=20)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存图表
    png_filename = f"slider_accuracy_spiral_{timestamp}.png"
    png_path = os.path.join(output_dir, png_filename)
    plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Spiral visualization saved to: {png_path}")

    # 显示图表
    plt.show()


if __name__ == "__main__":
    analyze_slider_accuracy()
