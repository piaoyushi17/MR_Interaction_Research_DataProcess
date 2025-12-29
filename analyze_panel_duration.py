#!/usr/bin/env python3
"""
分析实验数据：统计每个条件(C1/C2/C3)下每个Trial(T1/T2/T3)的总用时

从每个参与者文件夹中读取CSV文件，提取最后一行的PanelDuration作为该Trial的总用时。
"""

import os
import pandas as pd
import re
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from config import THEME_COLORS


def extract_condition_and_trial_from_filename(filename):
    """
    从文件名中提取C条件和T编号
    例如: 10_19_175258_C3_T1_0.csv -> (C3, T1)
    """
    c_match = re.search(r'_C(\d+)_', filename)
    t_match = re.search(r'_T(\d+)_', filename)

    condition = f"C{c_match.group(1)}" if c_match else None
    trial = f"T{t_match.group(1)}" if t_match else None

    return condition, trial


def create_visualization(summary_df, output_dir, file_prefix):
    """
    创建双图可视化：左图显示条件总体平均值，右图显示分组柱状图

    Args:
        summary_df: 汇总数据DataFrame，包含Condition, Trial, Avg_PanelDuration列
        output_dir: 输出文件夹路径
        file_prefix: 文件名前缀
    """
    # 获取所有条件和Trial
    conditions = sorted(summary_df['Condition'].unique(), key=lambda x: int(x[1:]))
    trials = sorted(summary_df['Trial'].unique(), key=lambda x: int(x[1:]))

    # 创建图表：左右两个子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # ===== 左图：每个条件的总体平均值 =====
    # 计算每个条件下所有Trial的平均值
    condition_overall_avg = []
    for condition in conditions:
        avg = summary_df[summary_df['Condition'] == condition]['Avg_PanelDuration'].mean()
        condition_overall_avg.append(avg)

    # 绘制柱状图
    bars1 = ax1.bar(conditions, condition_overall_avg,
                    color=THEME_COLORS[:len(conditions)],
                    alpha=0.8, edgecolor='black', linewidth=1.5)

    # 在柱子上显示数值
    for bar, value in zip(bars1, condition_overall_avg):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.2f}s',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax1.set_xlabel('Condition', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Average PanelDuration (seconds)', fontsize=14, fontweight='bold')
    ax1.set_title('Average PanelDuration by Condition',
                  fontsize=16, fontweight='bold', pad=20)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)

    # ===== 右图：分组柱状图（每个条件下的3个Trial） =====
    # 设置柱子宽度和位置
    bar_width = 0.25
    x = np.arange(len(conditions))

    # 为每个Trial绘制柱子
    for i, trial in enumerate(trials):
        # 获取该Trial在每个条件下的平均值
        values = []
        for j, condition in enumerate(conditions):
            value = summary_df[(summary_df['Condition'] == condition) &
                              (summary_df['Trial'] == trial)]['Avg_PanelDuration'].values
            values.append(value[0] if len(value) > 0 else 0)

        # 每个条件的柱子使用该条件对应的颜色
        # 为每个条件绘制该Trial的柱子
        for j, condition in enumerate(conditions):
            if values[j] > 0:
                bar = ax2.bar(x[j] + i * bar_width, values[j], bar_width,
                             color=THEME_COLORS[j],
                             alpha=0.8, edgecolor='black', linewidth=1.5)

                # 在柱子上显示数值
                height = values[j]
                ax2.text(x[j] + i * bar_width, height,
                        f'{height:.2f}s',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 添加Trial标签（手动创建图例）
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='gray', alpha=0.8, edgecolor='black',
                            label=trial) for trial in trials]

    # 设置图表属性
    ax2.set_xlabel('Condition', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Average PanelDuration (seconds)', fontsize=14, fontweight='bold')
    ax2.set_title('Average PanelDuration by Condition and Trial',
                  fontsize=16, fontweight='bold', pad=20)
    ax2.set_xticks(x + bar_width)
    ax2.set_xticklabels(conditions, fontsize=12)
    ax2.legend(handles=legend_elements, title='Trial', fontsize=11, title_fontsize=12)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)

    plt.tight_layout()

    # 保存图表
    png_filename = f"{file_prefix}.png"
    output_image = os.path.join(output_dir, png_filename)
    plt.savefig(output_image, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"PNG saved to: {output_image}")

    # 显示图表
    plt.show()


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

    # 存储数据结构: {(Condition, Trial): [PanelDuration values]}
    condition_trial_data = defaultdict(list)

    # 自动检测所有P开头的参与者文件夹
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

    # 存储详细结果
    detailed_results = []

    for participant in participant_folders:
        participant_path = os.path.join(data_root, participant)

        print(f"\nProcessing {participant}...")

        # 获取所有CSV文件
        csv_files = [f for f in os.listdir(participant_path) if f.endswith('.csv')]
        print(f"  Found {len(csv_files)} CSV files")

        # 处理每个CSV文件
        for csv_file in csv_files:
            # 提取条件和Trial
            condition, trial = extract_condition_and_trial_from_filename(csv_file)

            if condition is None or trial is None:
                print(f"  Warning: Cannot extract condition or trial from: {csv_file}")
                continue

            # 读取CSV文件
            file_path = os.path.join(participant_path, csv_file)
            try:
                df = pd.read_csv(file_path)

                # 检查是否有PanelDuration列
                if 'PanelDuration' not in df.columns:
                    print(f"  Warning: PanelDuration column not found in {csv_file}")
                    continue

                # 获取最后一行的PanelDuration（总用时）
                if len(df) > 0:
                    total_duration = df['PanelDuration'].iloc[-1]
                    condition_trial_data[(condition, trial)].append(total_duration)

                    # 记录详细结果
                    detailed_results.append({
                        'Participant': participant,
                        'Condition': condition,
                        'Trial': trial,
                        'PanelDuration': total_duration
                    })

                    print(f"  {csv_file}: {condition}-{trial}, Total Duration={total_duration:.3f}s")
                else:
                    print(f"  Warning: Empty file {csv_file}")

            except Exception as e:
                print(f"  Error: Failed to read {csv_file}: {e}")

    # 计算每个条件-Trial组合的平均值
    print("\n" + "=" * 60)
    print("Analysis Results: Average PanelDuration by Condition and Trial")
    print("=" * 60)

    if not condition_trial_data:
        print("No data found")
        return

    # 统一文件名前缀
    file_prefix = f"panel_duration_{timestamp}"

    # 保存详细结果到CSV
    detailed_csv_filename = f"{file_prefix}_detailed.csv"
    detailed_output_file = os.path.join(output_dir, detailed_csv_filename)
    detailed_df = pd.DataFrame(detailed_results)
    detailed_df = detailed_df.sort_values(['Participant', 'Condition', 'Trial'])
    detailed_df.to_csv(detailed_output_file, index=False, encoding='utf-8-sig')
    print(f"\nDetailed CSV saved to: {detailed_output_file}")

    # 按条件和Trial排序，计算汇总统计
    summary_results = []
    sorted_keys = sorted(condition_trial_data.keys(),
                        key=lambda x: (int(x[0][1:]), int(x[1][1:])))

    for condition, trial in sorted_keys:
        values = condition_trial_data[(condition, trial)]
        avg_duration = sum(values) / len(values)
        std_dev = pd.Series(values).std()

        summary_results.append({
            'Condition': condition,
            'Trial': trial,
            'Sample_Count': len(values),
            'Avg_PanelDuration': avg_duration,
            'Std_Dev': std_dev
        })

        print(f"\n{condition}-{trial}:")
        print(f"  Sample count: {len(values)}")
        print(f"  Average PanelDuration: {avg_duration:.4f}s")
        print(f"  Standard deviation: {std_dev:.4f}s")

    # 保存汇总结果到CSV
    summary_csv_filename = f"{file_prefix}_summary.csv"
    summary_output_file = os.path.join(output_dir, summary_csv_filename)
    summary_df = pd.DataFrame(summary_results)
    summary_df.to_csv(summary_output_file, index=False, encoding='utf-8-sig')

    print("\n" + "=" * 60)
    print(f"Summary CSV saved to: {summary_output_file}")
    print("=" * 60)

    # 创建可视化图表
    print("\nGenerating visualization chart...")
    create_visualization(summary_df, output_dir, file_prefix)


if __name__ == "__main__":
    analyze_data()
    print("\nAnalysis completed!")
