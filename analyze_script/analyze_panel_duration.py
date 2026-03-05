#!/usr/bin/env python3
"""
分析实验数据：统计每个条件(C1/C2/C3)下每个Trial(T1/T2/T3)的总用时

从每个参与者文件夹中读取CSV文件，提取最后一行的PanelDuration作为该Trial的总用时。
"""

import os
import pandas as pd
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from config import THEME_COLORS
from analyze_utils import AnalysisConfig, PathManager, DataLoader, Visualizer, CSVExporter, StatisticalAnalyzer

# 配置matplotlib支持中文
Visualizer.setup_matplotlib()


def create_visualization(summary_df, output_dir, file_prefix):
    """
    创建双图可视化：左图显示条件总体平均值（分3段堆叠），右图显示分组柱状图

    Args:
        summary_df: 汇总数据DataFrame，包含Condition, HandlerIndex, Avg_PanelDuration列以及三个阶段的数据
        output_dir: 输出文件夹路径
        file_prefix: 文件名前缀
    """
    # 获取所有条件和HandlerIndex
    conditions = sorted(summary_df['Condition'].unique(), key=lambda x: int(x[1:]))
    handler_indices = sorted(summary_df['HandlerIndex'].unique(), key=lambda x: int(x[1:]))

    # 创建图表：左右两个子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # ===== 左图：每个条件的总体平均值（3段堆叠柱状图） =====
    # 计算每个条件下3个阶段的平均值
    stage1_avg = []  # 初始化到首次slider变化
    stage2_avg = []  # slider调节时间
    stage3_avg = []  # 最后确认时间

    for condition in conditions:
        condition_data = summary_df[summary_df['Condition'] == condition]
        stage1_avg.append(condition_data['Avg_Stage1'].mean())
        stage2_avg.append(condition_data['Avg_Stage2'].mean())
        stage3_avg.append(condition_data['Avg_Stage3'].mean())

    # 绘制堆叠柱状图 - 为每个条件使用不同的主题色
    x_pos = np.arange(len(conditions))
    bar_width = 0.6

    # 为每个条件创建独立的堆叠柱状图
    for i, condition in enumerate(conditions):
        # 获取该条件的主题色
        base_color = THEME_COLORS[i]
        # 生成3个深浅不同的颜色：浅（stage1）、中（stage2）、深（stage3）
        light_color = Visualizer.adjust_color_brightness(base_color, 1.4)   # 浅色
        normal_color = base_color                                 # 主题色
        dark_color = Visualizer.adjust_color_brightness(base_color, 0.7)    # 深色

        s1, s2, s3 = stage1_avg[i], stage2_avg[i], stage3_avg[i]
        total = s1 + s2 + s3

        # Stage 1 (底部 - 浅色)
        ax1.bar(i, s1, bar_width,
                color=light_color, alpha=0.9, edgecolor='black', linewidth=1.5)

        # Stage 2 (中间 - 主题色)
        ax1.bar(i, s2, bar_width, bottom=s1,
                color=normal_color, alpha=0.9, edgecolor='black', linewidth=1.5)

        # Stage 3 (顶部 - 深色)
        ax1.bar(i, s3, bar_width, bottom=s1+s2,
                color=dark_color, alpha=0.9, edgecolor='black', linewidth=1.5)

        # 在每段中间显示数值和百分比
        # 第一段（底部）
        if s1 > 0.5:
            percentage = (s1 / total) * 100
            ax1.text(i, s1/2, f'{s1:.2f}s ({percentage:.1f}%)',
                    ha='center', va='center', fontsize=9, fontweight='bold',
                    color='white' if percentage > 15 else 'black')
        # 第二段（中间）
        if s2 > 0.5:
            percentage = (s2 / total) * 100
            ax1.text(i, s1 + s2/2, f'{s2:.2f}s ({percentage:.1f}%)',
                    ha='center', va='center', fontsize=9, fontweight='bold',
                    color='white')
        # 第三段（顶部）
        if s3 > 0.5:
            percentage = (s3 / total) * 100
            ax1.text(i, s1 + s2 + s3/2, f'{s3:.2f}s ({percentage:.1f}%)',
                    ha='center', va='center', fontsize=9, fontweight='bold',
                    color='white')

        # 在柱子顶部显示总时间
        ax1.text(i, total, f'{total:.2f}s',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    # 创建图例（使用通用的颜色块）
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='lightgray', edgecolor='black', label='阶段1: 滑块首次变化前'),
        Patch(facecolor='darkgray', edgecolor='black', label='阶段2: 滑块调节'),
        Patch(facecolor='gray', edgecolor='black', label='阶段3: 确认提交')
    ]

    # 定义条件显示标签
    condition_labels = {
        'C1': 'C1(纯手势)',
        'C2': 'C2(控制器射线)',
        'C3': 'C3(动态绑定)'
    }
    display_labels = [condition_labels.get(c, c) for c in conditions]

    ax1.set_xlabel('输入条件', fontsize=14, fontweight='bold')
    ax1.set_ylabel('平均时长(单位：秒)', fontsize=14, fontweight='bold')
    ax1.set_title('面板完成时长',
                  fontsize=16, fontweight='bold', pad=20)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(display_labels)
    ax1.legend(handles=legend_elements, fontsize=9, loc='upper right')
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)

    # ===== 右图：分组柱状图（每个条件下的3个HandlerIndex，使用3阶段堆叠） =====
    # 设置柱子宽度和位置
    bar_width = 0.25
    x = np.arange(len(conditions))

    # 为每个HandlerIndex绘制堆叠柱状图
    for i, handler_index in enumerate(handler_indices):
        for j, condition in enumerate(conditions):
            # 获取该条件和HandlerIndex的3阶段数据
            row = summary_df[(summary_df['Condition'] == condition) &
                            (summary_df['HandlerIndex'] == handler_index)]

            if len(row) > 0:
                s1 = row['Avg_Stage1'].values[0]
                s2 = row['Avg_Stage2'].values[0]
                s3 = row['Avg_Stage3'].values[0]
                intensity = row['Avg_Intensity'].values[0]
                non_intensity = row['Avg_NonIntensity'].values[0]
                total = s1 + s2 + s3

                # 获取该条件的主题色并生成深浅变化
                base_color = THEME_COLORS[j]
                light_color = Visualizer.adjust_color_brightness(base_color, 1.4)   # 浅色
                normal_color = base_color                                 # 主题色
                dark_color = Visualizer.adjust_color_brightness(base_color, 0.7)    # 深色

                x_pos = x[j] + i * bar_width

                # Stage 1 (底部 - 浅色)
                ax2.bar(x_pos, s1, bar_width,
                       color=light_color, alpha=0.9, edgecolor='black', linewidth=1.5)

                # Stage 2 - Intensity部分 (中间下半部分 - 主题色)
                ax2.bar(x_pos, intensity, bar_width, bottom=s1,
                       color=normal_color, alpha=0.9, edgecolor='black', linewidth=1.5)

                # Stage 2 - Non-Intensity部分 (中间上半部分 - 主题色)
                ax2.bar(x_pos, non_intensity, bar_width, bottom=s1+intensity,
                       color=normal_color, alpha=0.9, edgecolor='black', linewidth=1.5)

                # 在Intensity和Non-Intensity之间盖住黑色边框，画出黑色虚线
                if intensity > 0 and non_intensity > 0:
                    divider_y = s1 + intensity
                    # 先使用主题色绘制实线，遮挡堆叠柱状图产生的连续黑色边框
                    ax2.plot([x_pos - bar_width/2 + 0.01, x_pos + bar_width/2 - 0.01],
                            [divider_y, divider_y],
                            color=normal_color, linestyle='-', linewidth=2.0, zorder=10)
                    # 再绘制黑色虚线
                    ax2.plot([x_pos - bar_width/2, x_pos + bar_width/2],
                            [divider_y, divider_y],
                            color='black', linestyle='--', linewidth=1.2, alpha=0.8, zorder=11)

                # Stage 3 (顶部 - 深色) - 使用 s1+intensity+non_intensity 避免间距
                ax2.bar(x_pos, s3, bar_width, bottom=s1+intensity+non_intensity,
                       color=dark_color, alpha=0.9, edgecolor='black', linewidth=1.5)

                # 在每个阶段显示时间和百分比
                # Stage 1 (底部)
                if s1 > 0.3:
                    percentage = (s1 / total) * 100
                    ax2.text(x_pos, s1/2, f'{s1:.1f}s\n({percentage:.0f}%)',
                            ha='center', va='center', fontsize=7, fontweight='bold',
                            color='black')

                # Intensity部分
                if intensity > 0.3:
                    percentage = (intensity / total) * 100
                    ax2.text(x_pos, s1 + intensity/2, f'{intensity:.1f}s\n({percentage:.0f}%)',
                            ha='center', va='center', fontsize=7, fontweight='bold',
                            color='white')

                # Non-Intensity部分
                if non_intensity > 0.3:
                    percentage = (non_intensity / total) * 100
                    ax2.text(x_pos, s1 + intensity + non_intensity/2, f'{non_intensity:.1f}s\n({percentage:.0f}%)',
                            ha='center', va='center', fontsize=7, fontweight='bold',
                            color='white')

                # Stage 3 (顶部)
                if s3 > 0.3:
                    percentage = (s3 / total) * 100
                    ax2.text(x_pos, s1 + intensity + non_intensity + s3/2, f'{s3:.1f}s\n({percentage:.0f}%)',
                            ha='center', va='center', fontsize=7, fontweight='bold',
                            color='white')

                # 在柱子顶部显示总时间
                ax2.text(x_pos, total,
                        f'{total:.2f}s',
                        ha='center', va='bottom', fontsize=8, fontweight='bold')

    # 添加图表说明文字
    explanation_text = "每个条件下的3个柱形图代表对应的灯光轮次\n虚线以下代表Intensity滑块，虚线以上代表其他类型滑块"
    props = dict(boxstyle='round', facecolor='white', alpha=0.8, edgecolor='lightgray')
    ax2.text(0.98, 0.98, explanation_text, transform=ax2.transAxes, fontsize=10,
             verticalalignment='top', horizontalalignment='right', bbox=props)

    # 设置图表属性
    ax2.set_xlabel('输入条件', fontsize=14, fontweight='bold')
    ax2.set_ylabel('平均时长(单位：秒)', fontsize=14, fontweight='bold')
    ax2.set_title('面板完成时长(按灯光轮次)',
                  fontsize=16, fontweight='bold', pad=20)
    ax2.set_xticks(x + bar_width)
    ax2.set_xticklabels(display_labels, fontsize=12)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)

    # 统一左右两个图的Y轴量程
    # 获取左图的最大值
    left_max = max([s1 + s2 + s3 for s1, s2, s3 in zip(stage1_avg, stage2_avg, stage3_avg)])
    # 获取右图的最大值
    right_max = 0
    for handler_index in handler_indices:
        for condition in conditions:
            row = summary_df[(summary_df['Condition'] == condition) &
                            (summary_df['HandlerIndex'] == handler_index)]
            if len(row) > 0:
                total = row['Avg_Stage1'].values[0] + row['Avg_Stage2'].values[0] + row['Avg_Stage3'].values[0]
                right_max = max(right_max, total)

    # 使用两者中的最大值，并加一点余量
    y_max = max(left_max, right_max) * 1.1
    ax1.set_ylim(0, y_max)
    ax2.set_ylim(0, y_max)

    plt.tight_layout()

    # 保存图表
    png_filename = f"{file_prefix}.png"
    output_image = os.path.join(output_dir, png_filename)
    Visualizer.save_figure(output_image, dpi=300)


def analyze_by_condition(aggregated_condition_data, alpha=0.05):
    """
    对按Condition分组的数据进行显著性检验

    Args:
        aggregated_condition_data: {Condition: {'panel_duration': [], 'stage1': [], 'stage2': [], 'stage3': []}}
            已按(Participant, Condition)聚合的数据，每个被试在每个条件下一个样本
        alpha: 显著性水平

    Returns:
        dict: 包含各指标分析结果的字典
    """
    conditions = ['C1', 'C2', 'C3']

    results = {}

    # 分析 PanelDuration
    panel_duration_data = {c: aggregated_condition_data[c]['panel_duration'] for c in conditions}
    results['panel_duration'] = StatisticalAnalyzer.full_analysis(
        panel_duration_data, "PanelDuration (总用时) 条件间比较", alpha, conditions
    )

    # 分析 Stage1
    stage1_data = {c: aggregated_condition_data[c]['stage1'] for c in conditions}
    results['stage1'] = StatisticalAnalyzer.full_analysis(
        stage1_data, "Stage1 (初始化到首次slider变化) 条件间比较", alpha, conditions
    )

    # 分析 Stage2
    stage2_data = {c: aggregated_condition_data[c]['stage2'] for c in conditions}
    results['stage2'] = StatisticalAnalyzer.full_analysis(
        stage2_data, "Stage2 (slider调节时间) 条件间比较", alpha, conditions
    )

    # 分析 Stage3
    stage3_data = {c: aggregated_condition_data[c]['stage3'] for c in conditions}
    results['stage3'] = StatisticalAnalyzer.full_analysis(
        stage3_data, "Stage3 (最后确认时间) 条件间比较", alpha, conditions
    )

    return results


def save_statistical_results(analysis_results, output_dir, timestamp):
    """
    保存统计分析结果到TXT文件

    Args:
        analysis_results: analyze_by_condition的返回结果
        output_dir: 输出目录
        timestamp: 时间戳
    """
    txt_path = os.path.join(output_dir, f"statistical_analysis_{timestamp}.txt")

    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("Panel Duration 统计分析结果（含显著性检验）\n")
        f.write("=" * 80 + "\n")
        f.write(f"分析时间: {timestamp}\n")
        f.write("分析内容: 各条件间的PanelDuration和三个阶段时间的比较\n")

        # 一、PanelDuration分析
        f.write("\n" + "=" * 80 + "\n")
        f.write("一、PanelDuration (总用时) 分析\n")
        f.write("=" * 80 + "\n")
        f.write(analysis_results['panel_duration']['text'])

        # 二、Stage1分析
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("二、Stage1 (初始化到首次slider变化) 分析\n")
        f.write("=" * 80 + "\n")
        f.write(analysis_results['stage1']['text'])

        # 三、Stage2分析
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("三、Stage2 (slider调节时间) 分析\n")
        f.write("=" * 80 + "\n")
        f.write(analysis_results['stage2']['text'])

        # 四、Stage3分析
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("四、Stage3 (最后确认时间) 分析\n")
        f.write("=" * 80 + "\n")
        f.write(analysis_results['stage3']['text'])

        # 说明
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("五、分析说明\n")
        f.write("=" * 80 + "\n\n")
        f.write("说明：\n")
        f.write("  - PanelDuration: 从panel初始化到用户确认的总时间\n")
        f.write("  - Stage1: panel初始化到首次slider变化的时间\n")
        f.write("  - Stage2: slider调节时间（首次变化到最后一次变化）\n")
        f.write("  - Stage3: 最后确认时间（最后一次变化到确认）\n")
        f.write("  - 正态性检验: Shapiro-Wilk Test (α = 0.05)\n")
        f.write("  - 主效应检验: 根据正态性选择 ANOVA 或 Friedman/Kruskal-Wallis 检验\n")
        f.write("  - 事后检验: 配对/独立 t检验或Wilcoxon/Mann-Whitney U + Bonferroni校正\n")
        f.write("  - Bonferroni校正: α = 0.05 / 3 = 0.0167\n")
        f.write("=" * 80 + "\n")

    print(f"  Statistical results saved to: {txt_path}")


def analyze_data():
    """分析数据的主函数"""

    # 生成时间戳
    timestamp = AnalysisConfig.get_timestamp()

    # 创建路径管理器
    path_manager = PathManager("panel_duration")
    output_dir = path_manager.create_output_dir()

    print(f"Analysis timestamp: {timestamp}")

    # 检查数据文件夹是否存在
    if not PathManager.check_data_root():
        return

    # 数据文件夹路径
    data_root = AnalysisConfig.DATA_ROOT

    # 存储数据结构: {(Condition, HandlerIndex): [PanelDuration values]}
    condition_handler_data = defaultdict(list)
    # 存储三个阶段的数据: {(Condition, HandlerIndex): {'stage1': [], 'stage2': [], 'stage3': [], 'intensity': [], 'non_intensity': []}}
    stage_data = defaultdict(lambda: {'stage1': [], 'stage2': [], 'stage3': [], 'intensity': [], 'non_intensity': []})
    # 按Condition分组的数据（原始trial数据，用于可视化）
    condition_only_data = defaultdict(lambda: {'panel_duration': [], 'stage1': [], 'stage2': [], 'stage3': []})
    # 按(Participant, Condition)分组的数据（用于聚合后进行显著性检验）
    participant_condition_data = defaultdict(lambda: {'panel_duration': [], 'stage1': [], 'stage2': [], 'stage3': []})

    # 自动检测所有P开头的参与者文件夹
    participant_folders = DataLoader.get_participant_folders()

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
            # 提取条件和HandlerIndex
            condition, handler_index = DataLoader.extract_condition_and_handler_from_filename(csv_file)

            if condition is None or handler_index is None:
                print(f"  Warning: Cannot extract condition or handler_index from: {csv_file}")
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
                    condition_handler_data[(condition, handler_index)].append(total_duration)

                    # 计算三个阶段的时间
                    # Stage 1: panel初始化到首次slider变化（第一行的PanelDuration）
                    stage1 = df['PanelDuration'].iloc[0]

                    # Stage 3: 最后确认时间（最后一行 - 倒数第二行）
                    if len(df) >= 2:
                        stage3 = df['PanelDuration'].iloc[-1] - df['PanelDuration'].iloc[-2]
                        # Stage 2: slider调节时间（倒数第二行 - 第一行）
                        stage2 = df['PanelDuration'].iloc[-2] - df['PanelDuration'].iloc[0]

                        # 计算Stage 2中Intensity和非Intensity的时长
                        intensity_duration = 0
                        non_intensity_duration = 0
                        slice_start_duration = df['PanelDuration'].iloc[0]
                        current_slider_type = df['SliderType'].iloc[0]

                        for i in range(len(df) - 1):  # 遍历到倒数第二行
                            # 检查下一行是否是切换点，或者当前行就是倒数第二行
                            if i == len(df) - 2 or df['IsSwitchEvent'].iloc[i + 1] == True:
                                # 计算当前切片的duration
                                # 如果下一行是切换点，使用下一行的PanelDuration作为结束点
                                # 如果当前行是倒数第二行，使用当前行的PanelDuration
                                if i == len(df) - 2:
                                    slice_end_duration = df['PanelDuration'].iloc[i]
                                else:
                                    slice_end_duration = df['PanelDuration'].iloc[i + 1]

                                slice_duration = slice_end_duration - slice_start_duration

                                # 根据当前切片的SliderType分类累加
                                if current_slider_type == 'Intensity':
                                    intensity_duration += slice_duration
                                else:  # OutterAngle/InnerAngle/ShadowStrength
                                    non_intensity_duration += slice_duration

                                # 如果不是倒数第二行，更新下一个切片的起始点
                                if i < len(df) - 2:
                                    slice_start_duration = df['PanelDuration'].iloc[i + 1]
                                    current_slider_type = df['SliderType'].iloc[i + 1]
                    else:
                        # 如果只有一行数据，stage2和stage3都为0
                        stage2 = 0
                        stage3 = 0
                        intensity_duration = 0
                        non_intensity_duration = 0

                    # 存储阶段数据
                    stage_data[(condition, handler_index)]['stage1'].append(stage1)
                    stage_data[(condition, handler_index)]['stage2'].append(stage2)
                    stage_data[(condition, handler_index)]['stage3'].append(stage3)
                    stage_data[(condition, handler_index)]['intensity'].append(intensity_duration)
                    stage_data[(condition, handler_index)]['non_intensity'].append(non_intensity_duration)

                    # 按Condition分组存储（用于可视化）
                    condition_only_data[condition]['panel_duration'].append(total_duration)
                    condition_only_data[condition]['stage1'].append(stage1)
                    condition_only_data[condition]['stage2'].append(stage2)
                    condition_only_data[condition]['stage3'].append(stage3)

                    # 按(Participant, Condition)分组存储（用于聚合后进行显著性检验）
                    participant_condition_data[(participant, condition)]['panel_duration'].append(total_duration)
                    participant_condition_data[(participant, condition)]['stage1'].append(stage1)
                    participant_condition_data[(participant, condition)]['stage2'].append(stage2)
                    participant_condition_data[(participant, condition)]['stage3'].append(stage3)

                    # 记录详细结果
                    detailed_results.append({
                        'Participant': participant,
                        'Condition': condition,
                        'HandlerIndex': handler_index,
                        'PanelDuration': total_duration,
                        'Stage1_Init': stage1,
                        'Stage2_Adjust': stage2,
                        'Stage3_Confirm': stage3
                    })

                    print(f"  {csv_file}: {condition}-{handler_index}, Total={total_duration:.3f}s (S1={stage1:.3f}s, S2={stage2:.3f}s, S3={stage3:.3f}s)")
                else:
                    print(f"  Warning: Empty file {csv_file}")

            except Exception as e:
                print(f"  Error: Failed to read {csv_file}: {e}")

    # 计算每个条件-HandlerIndex组合的平均值
    print("\n" + "=" * 60)
    print("Analysis Results: Average PanelDuration by Condition and HandlerIndex")
    print("=" * 60)

    if not condition_handler_data:
        print("No data found")
        return

    # 统一文件名前缀
    file_prefix = f"panel_duration_{timestamp}"

    # 保存详细结果到CSV
    detailed_output_file = path_manager.get_csv_path("panel_duration", timestamp, suffix="detailed")
    detailed_df = pd.DataFrame(detailed_results)
    CSVExporter.save_dataframe(detailed_df, detailed_output_file,
                               sort_columns=['Participant', 'Condition', 'HandlerIndex'])

    # 按条件和HandlerIndex排序，计算汇总统计
    summary_results = []
    sorted_keys = sorted(condition_handler_data.keys(),
                        key=lambda x: (int(x[0][1:]), int(x[1][1:])))

    for condition, handler_index in sorted_keys:
        values = condition_handler_data[(condition, handler_index)]
        avg_duration = sum(values) / len(values)
        std_dev = pd.Series(values).std()

        # 计算三个阶段的平均值
        stage1_values = stage_data[(condition, handler_index)]['stage1']
        stage2_values = stage_data[(condition, handler_index)]['stage2']
        stage3_values = stage_data[(condition, handler_index)]['stage3']
        intensity_values = stage_data[(condition, handler_index)]['intensity']
        non_intensity_values = stage_data[(condition, handler_index)]['non_intensity']

        avg_stage1 = sum(stage1_values) / len(stage1_values) if stage1_values else 0
        avg_stage2 = sum(stage2_values) / len(stage2_values) if stage2_values else 0
        avg_stage3 = sum(stage3_values) / len(stage3_values) if stage3_values else 0
        avg_intensity = sum(intensity_values) / len(intensity_values) if intensity_values else 0
        avg_non_intensity = sum(non_intensity_values) / len(non_intensity_values) if non_intensity_values else 0

        summary_results.append({
            'Condition': condition,
            'HandlerIndex': handler_index,
            'Sample_Count': len(values),
            'Avg_PanelDuration': avg_duration,
            'Std_Dev': std_dev,
            'Avg_Stage1': avg_stage1,
            'Avg_Stage2': avg_stage2,
            'Avg_Stage3': avg_stage3,
            'Avg_Intensity': avg_intensity,
            'Avg_NonIntensity': avg_non_intensity
        })

        print(f"\n{condition}-{handler_index}:")
        print(f"  Sample count: {len(values)}")
        print(f"  Average PanelDuration: {avg_duration:.4f}s")
        print(f"  Standard deviation: {std_dev:.4f}s")
        print(f"  Stage 1 (Init): {avg_stage1:.4f}s")
        print(f"  Stage 2 (Adjust): {avg_stage2:.4f}s")
        print(f"  Stage 3 (Confirm): {avg_stage3:.4f}s")

    # 保存汇总结果到CSV
    summary_output_file = path_manager.get_csv_path("panel_duration", timestamp, suffix="summary")
    summary_df = pd.DataFrame(summary_results)
    CSVExporter.save_dataframe(summary_df, summary_output_file)

    print("\n" + "=" * 60)
    print("=" * 60)

    # 创建可视化图表
    print("\nGenerating visualization chart...")
    create_visualization(summary_df, output_dir, file_prefix)

    # ===== 聚合数据用于显著性分析 =====
    # 按(Participant, Condition)聚合，计算每个被试在每个条件下的平均值
    # 每个条件的样本量 = 被试数（每个被试在该条件下一个平均值）
    aggregated_condition_data = defaultdict(lambda: {'panel_duration': [], 'stage1': [], 'stage2': [], 'stage3': []})

    for (participant, condition), data in participant_condition_data.items():
        # 计算该被试在该条件下各指标的平均值
        if data['panel_duration']:
            aggregated_condition_data[condition]['panel_duration'].append(np.mean(data['panel_duration']))
            aggregated_condition_data[condition]['stage1'].append(np.mean(data['stage1']))
            aggregated_condition_data[condition]['stage2'].append(np.mean(data['stage2']))
            aggregated_condition_data[condition]['stage3'].append(np.mean(data['stage3']))

    print("\n" + "=" * 60)
    print("Data Statistics for Significance Analysis (aggregated by Participant-Condition):")
    for condition in ['C1', 'C2', 'C3']:
        print(f"  {condition}: {len(aggregated_condition_data[condition]['panel_duration'])} samples (one per participant)")

    # ===== 执行统计分析 =====
    print("\n" + "=" * 60)
    print("Performing statistical analysis...")
    print("=" * 60)

    print("  Analyzing PanelDuration and Stages by Condition...")
    analysis_results = analyze_by_condition(aggregated_condition_data, alpha=0.05)

    # 保存统计分析结果
    print("\nSaving statistical analysis results...")
    save_statistical_results(analysis_results, output_dir, timestamp)


if __name__ == "__main__":
    analyze_data()
    print("\nAnalysis completed!")
