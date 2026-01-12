#!/usr/bin/env python3
"""
分析SliderType切换时间和次数的脚本
"""

import os
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt
from config import THEME_COLORS
from analyze_utils import AnalysisConfig, PathManager, DataLoader, Visualizer, CSVExporter

# 配置matplotlib支持中文
Visualizer.setup_matplotlib()


def create_visualization(summary_df, output_dir, file_prefix):
    """
    创建双图可视化：左图显示平均切换时长，右图显示平均切换次数

    Args:
        summary_df: 汇总数据DataFrame
        output_dir: 输出文件夹路径
        file_prefix: 文件名前缀
    """
    # 获取所有条件
    conditions = sorted(summary_df['Condition'].unique(), key=lambda x: int(x[1:]))

    # 创建图表：左右两个子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # ===== 左图：平均切换时长 =====
    avg_switch_time = []
    for condition in conditions:
        avg = summary_df[summary_df['Condition'] == condition]['Avg_SwitchTime'].values[0]
        avg_switch_time.append(avg)

    # 绘制柱状图
    bars1 = ax1.bar(conditions, avg_switch_time,
                    color=THEME_COLORS[:len(conditions)],
                    alpha=0.8, edgecolor='black', linewidth=1.5)

    # 在柱子上显示数值
    for bar, value in zip(bars1, avg_switch_time):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.3f}s',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax1.set_xlabel('Condition', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Average Switch Time (seconds)', fontsize=14, fontweight='bold')
    ax1.set_title('Average SliderType Switch Time by Condition',
                  fontsize=16, fontweight='bold', pad=20)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)

    # ===== 右图：平均切换次数 =====
    avg_switch_count = []
    for condition in conditions:
        avg = summary_df[summary_df['Condition'] == condition]['Avg_SwitchCount'].values[0]
        avg_switch_count.append(avg)

    # 绘制柱状图
    bars2 = ax2.bar(conditions, avg_switch_count,
                    color=THEME_COLORS[:len(conditions)],
                    alpha=0.8, edgecolor='black', linewidth=1.5)

    # 在柱子上显示数值
    for bar, value in zip(bars2, avg_switch_count):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{value:.2f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax2.set_xlabel('Condition', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Average Switch Count (times)', fontsize=14, fontweight='bold')
    ax2.set_title('Average SliderType Switch Count by Condition',
                  fontsize=16, fontweight='bold', pad=20)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)

    plt.tight_layout()

    # 保存图表
    png_filename = f"{file_prefix}.png"
    output_image = os.path.join(output_dir, png_filename)
    Visualizer.save_figure(output_image, dpi=300)


def analyze_switch_data():
    """
    分析切换数据的主函数
    """
    # 生成时间戳
    timestamp = AnalysisConfig.get_timestamp()

    # 创建路径管理器
    path_manager = PathManager("switch_time")
    output_dir = path_manager.create_output_dir()

    print(f"Analysis timestamp: {timestamp}")

    # 检查数据文件夹是否存在
    if not PathManager.check_data_root():
        return

    # 数据文件夹路径
    data_root = AnalysisConfig.DATA_ROOT

    # 存储数据结构
    condition_switch_times = defaultdict(list)  # {Condition: [所有切换时间]}
    condition_switch_counts = defaultdict(list)  # {Condition: [每个CSV的切换次数]}

    # 自动检测所有P开头的参与者文件夹
    participant_folders = DataLoader.get_participant_folders()

    if not participant_folders:
        print("Error: No participant folders (P01, P02, etc.) found in data directory")
        return

    print(f"Starting data analysis...")
    print(f"Found participant folders: {', '.join(participant_folders)}")
    print("=" * 60)

    detailed_results = []

    # 遍历每个参与者文件夹
    for participant in participant_folders:
        participant_path = os.path.join(data_root, participant)

        print(f"\nProcessing {participant}...")

        # 获取所有CSV文件
        csv_files = [f for f in os.listdir(participant_path) if f.endswith('.csv')]
        print(f"  Found {len(csv_files)} CSV files")

        # 处理每个CSV文件
        for csv_file in csv_files:
            # 提取条件
            condition = DataLoader.extract_condition_from_filename(csv_file)

            if condition is None:
                print(f"  Warning: Cannot extract condition from: {csv_file}")
                continue

            # 读取CSV文件
            file_path = os.path.join(participant_path, csv_file)
            try:
                df = pd.read_csv(file_path)

                # 检查必要的列
                if 'PanelDuration' not in df.columns or 'IsSwitchEvent' not in df.columns:
                    print(f"  Warning: Required columns not found in {csv_file}")
                    continue

                # 找到所有IsSwitchEvent=True的行
                switch_rows = df[df['IsSwitchEvent'] == True]
                switch_count = len(switch_rows)

                # 记录切换次数
                condition_switch_counts[condition].append(switch_count)

                # 计算每次切换的时间
                for idx in switch_rows.index:
                    if idx > 0:  # 确保有上一行
                        switch_time = df.loc[idx, 'PanelDuration'] - df.loc[idx - 1, 'PanelDuration']
                        condition_switch_times[condition].append(switch_time)

                        # 记录详细结果
                        detailed_results.append({
                            'Participant': participant,
                            'Condition': condition,
                            'CSV_File': csv_file,
                            'Switch_Time': switch_time
                        })

                print(f"  {csv_file}: {condition}, Switch_Count={switch_count}")

            except Exception as e:
                print(f"  Error: Failed to read {csv_file}: {e}")

    # 计算每个条件的统计数据
    print("\n" + "=" * 60)
    print("Analysis Results: SliderType Switch Statistics")
    print("=" * 60)

    if not condition_switch_times:
        print("No data found")
        return

    # 统一文件名前缀
    file_prefix = f"switch_analysis_{timestamp}"

    # 保存详细结果到CSV
    if detailed_results:
        detailed_output_file = path_manager.get_csv_path("switch_analysis", timestamp, suffix="detailed")
        detailed_df = pd.DataFrame(detailed_results)
        CSVExporter.save_dataframe(detailed_df, detailed_output_file,
                                   sort_columns=['Participant', 'Condition'])

    # 计算汇总统计
    summary_results = []
    sorted_conditions = sorted(condition_switch_times.keys(), key=lambda x: int(x[1:]))

    for condition in sorted_conditions:
        switch_times = condition_switch_times[condition]
        switch_counts = condition_switch_counts[condition]

        avg_switch_time = sum(switch_times) / len(switch_times) if switch_times else 0
        avg_switch_count = sum(switch_counts) / len(switch_counts) if switch_counts else 0
        std_switch_time = pd.Series(switch_times).std() if switch_times else 0

        summary_results.append({
            'Condition': condition,
            'Total_Switches': len(switch_times),
            'Avg_SwitchTime': avg_switch_time,
            'Std_SwitchTime': std_switch_time,
            'Avg_SwitchCount': avg_switch_count,
            'Sample_Count': len(switch_counts)
        })

        print(f"\n{condition}:")
        print(f"  Total switches: {len(switch_times)}")
        print(f"  Average switch time: {avg_switch_time:.4f}s")
        print(f"  Std dev switch time: {std_switch_time:.4f}s")
        print(f"  Average switch count per CSV: {avg_switch_count:.2f}")
        print(f"  Sample count (CSVs): {len(switch_counts)}")

    # 保存汇总结果到CSV
    summary_output_file = path_manager.get_csv_path("switch_analysis", timestamp, suffix="summary")
    summary_df = pd.DataFrame(summary_results)
    CSVExporter.save_dataframe(summary_df, summary_output_file)

    print("\n" + "=" * 60)

    # 生成可视化图表
    print("Generating visualization chart...")
    create_visualization(summary_df, output_dir, file_prefix)


if __name__ == "__main__":
    analyze_switch_data()
    print("\nAnalysis completed!")
