#!/usr/bin/env python3
"""
分析SliderType切换时间和次数的脚本
"""

import os
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt
from config import THEME_COLORS
from analyze_utils import AnalysisConfig, PathManager, DataLoader, Visualizer, CSVExporter, StatisticalAnalyzer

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


def analyze_switch_significance(condition_avg_switch_times, condition_avg_switch_counts, alpha=0.05):
    """
    分析切换时间和切换次数的显著性

    Args:
        condition_avg_switch_times: {Condition: [每个参与者的平均切换时间], ...}
        condition_avg_switch_counts: {Condition: [每个参与者的平均切换次数], ...}
        alpha: 显著性水平

    Returns:
        dict: {
            'avg_switch_time': {...},
            'avg_switch_count': {...}
        }
    """
    conditions = ['C1', 'C2', 'C3']

    # 转换数据格式为 StatisticalAnalyzer 需要的格式
    avg_switch_time_data = {c: condition_avg_switch_times.get(c, []) for c in conditions}
    avg_switch_count_data = {c: condition_avg_switch_counts.get(c, []) for c in conditions}

    # 使用 StatisticalAnalyzer 进行分析
    avg_switch_time_analysis = StatisticalAnalyzer.full_analysis(
        avg_switch_time_data, "C1/C2/C3 平均切换时间 (Avg Switch Time per Participant)", alpha, conditions
    )
    avg_switch_count_analysis = StatisticalAnalyzer.full_analysis(
        avg_switch_count_data, "C1/C2/C3 平均切换次数 (Avg Switch Count per Participant)", alpha, conditions
    )

    return {
        'avg_switch_time': avg_switch_time_analysis,
        'avg_switch_count': avg_switch_count_analysis
    }


def save_statistical_results(analysis_results, output_dir, timestamp):
    """
    保存统计分析结果到TXT文件

    Args:
        analysis_results: analyze_switch_significance的返回结果
        output_dir: 输出目录
        timestamp: 时间戳
    """
    txt_path = os.path.join(output_dir, f"statistical_analysis_{timestamp}.txt")

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("SliderType 切换分析结果（含统计检验）\n")
        f.write("=" * 80 + "\n")
        f.write(f"分析时间: {timestamp}\n")
        f.write("分析内容: SliderType切换时间和切换次数的条件间差异\n")
        f.write("数据聚合方式: 每个参与者在每个条件下的平均值作为一个样本\n")

        # 一、平均切换时间的显著性检验
        f.write("\n" + "=" * 80 + "\n")
        f.write("一、平均切换时间 (Avg Switch Time per Participant)\n")
        f.write("    说明: 每个参与者在该条件下所有切换时间的平均值\n")
        f.write("=" * 80 + "\n")
        f.write(analysis_results['avg_switch_time']['text'])

        # 二、平均切换次数的显著性检验
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("二、平均切换次数 (Avg Switch Count per Participant)\n")
        f.write("    说明: 每个参与者在该条件下所有CSV文件切换次数的平均值\n")
        f.write("=" * 80 + "\n")
        f.write(analysis_results['avg_switch_count']['text'])

        # 说明
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("三、分析说明\n")
        f.write("=" * 80 + "\n\n")
        f.write("说明：\n")
        f.write("  - 样本量: 每个条件24个样本（每个参与者一个平均值）\n")
        f.write("  - 平均切换时间: 参与者在该条件下所有SliderType切换的平均时间（秒）\n")
        f.write("  - 平均切换次数: 参与者在该条件下每个CSV文件的平均切换次数\n")
        f.write("  - 正态性检验：Shapiro-Wilk Test (α = 0.05)\n")
        f.write("  - 主效应检验：根据正态性选择 ANOVA 或 Friedman 检验\n")
        f.write("  - 事后检验：配对t检验或Wilcoxon Signed-Rank Test + Bonferroni校正\n")
        f.write("  - Bonferroni校正：α = 0.05 / 3 = 0.0167\n")
        f.write("=" * 80 + "\n")

    print(f"  Statistical results saved to: {txt_path}")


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

    # 存储数据结构（按参与者-条件聚合）
    # {(Participant, Condition): [所有切换时间]}
    participant_condition_switch_times = defaultdict(list)
    # {(Participant, Condition): [所有切换次数]}
    participant_condition_switch_counts = defaultdict(list)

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

                # 记录切换次数（按参与者-条件聚合）
                key = (participant, condition)
                participant_condition_switch_counts[key].append(switch_count)

                # 计算每次切换的时间
                for idx in switch_rows.index:
                    if idx > 0:  # 确保有上一行
                        switch_time = df.loc[idx, 'PanelDuration'] - df.loc[idx - 1, 'PanelDuration']
                        participant_condition_switch_times[key].append(switch_time)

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

    # 聚合数据：计算每个参与者在每个条件下的平均切换时间和平均切换次数
    # {Condition: [每个参与者的平均切换时间]}
    condition_avg_switch_times = defaultdict(list)
    # {Condition: [每个参与者的平均切换次数]}
    condition_avg_switch_counts = defaultdict(list)

    for participant in participant_folders:
        for condition in ['C1', 'C2', 'C3']:
            key = (participant, condition)

            # 计算该参与者在该条件下的平均切换时间
            if key in participant_condition_switch_times and participant_condition_switch_times[key]:
                avg_time = sum(participant_condition_switch_times[key]) / len(participant_condition_switch_times[key])
                condition_avg_switch_times[condition].append(avg_time)

            # 计算该参与者在该条件下的平均切换次数
            if key in participant_condition_switch_counts and participant_condition_switch_counts[key]:
                avg_count = sum(participant_condition_switch_counts[key]) / len(participant_condition_switch_counts[key])
                condition_avg_switch_counts[condition].append(avg_count)

    # 计算每个条件的统计数据
    print("\n" + "=" * 60)
    print("Analysis Results: SliderType Switch Statistics")
    print("=" * 60)

    if not condition_avg_switch_times:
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

    # 计算汇总统计（按参与者聚合后的数据）
    summary_results = []
    conditions = ['C1', 'C2', 'C3']

    for condition in conditions:
        avg_times = condition_avg_switch_times.get(condition, [])
        avg_counts = condition_avg_switch_counts.get(condition, [])

        avg_switch_time = sum(avg_times) / len(avg_times) if avg_times else 0
        avg_switch_count = sum(avg_counts) / len(avg_counts) if avg_counts else 0
        std_switch_time = pd.Series(avg_times).std() if avg_times else 0
        std_switch_count = pd.Series(avg_counts).std() if avg_counts else 0

        summary_results.append({
            'Condition': condition,
            'Avg_SwitchTime': avg_switch_time,
            'Std_SwitchTime': std_switch_time,
            'Avg_SwitchCount': avg_switch_count,
            'Std_SwitchCount': std_switch_count,
            'Sample_Count': len(avg_times)
        })

        print(f"\n{condition}:")
        print(f"  Average switch time: {avg_switch_time:.4f}s (std: {std_switch_time:.4f})")
        print(f"  Average switch count: {avg_switch_count:.2f} (std: {std_switch_count:.2f})")
        print(f"  Sample count (participants): {len(avg_times)}")

    # 保存汇总结果到CSV
    summary_output_file = path_manager.get_csv_path("switch_analysis", timestamp, suffix="summary")
    summary_df = pd.DataFrame(summary_results)
    CSVExporter.save_dataframe(summary_df, summary_output_file)

    print("\n" + "=" * 60)

    # 生成可视化图表
    print("Generating visualization chart...")
    create_visualization(summary_df, output_dir, file_prefix)

    # 执行统计分析
    print("\nPerforming statistical analysis...")
    analysis_results = analyze_switch_significance(
        condition_avg_switch_times, condition_avg_switch_counts, alpha=0.05
    )

    # 保存统计分析结果
    print("Saving statistical analysis results...")
    save_statistical_results(analysis_results, output_dir, timestamp)


if __name__ == "__main__":
    analyze_switch_data()
    print("\nAnalysis completed!")
