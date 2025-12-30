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

# 配置matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def adjust_color_brightness(hex_color, factor):
    """
    调整颜色的亮度
    factor > 1.0 会变亮，factor < 1.0 会变暗
    """
    # 移除 '#' 符号
    hex_color = hex_color.lstrip('#')
    # 将十六进制转换为RGB
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)

    # 调整亮度
    if factor > 1.0:
        # 变亮：向255靠近
        r = int(r + (255 - r) * (factor - 1.0))
        g = int(g + (255 - g) * (factor - 1.0))
        b = int(b + (255 - b) * (factor - 1.0))
    else:
        # 变暗：直接乘以因子
        r = int(r * factor)
        g = int(g * factor)
        b = int(b * factor)

    # 确保值在0-255之间
    r, g, b = max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))

    # 转换回十六进制
    return f'#{r:02x}{g:02x}{b:02x}'


def extract_condition_and_handlerindex_from_filename(filename):
    """
    从文件名中提取C条件和HandlerIndex
    例如: 10_19_175258_C3_T1_0.csv -> (C3, H0)
    """
    c_match = re.search(r'_C(\d+)_', filename)
    # HandlerIndex是文件名最后一个数字（.csv之前）
    h_match = re.search(r'_(\d+)\.csv$', filename)

    condition = f"C{c_match.group(1)}" if c_match else None
    handler_index = f"H{h_match.group(1)}" if h_match else None

    return condition, handler_index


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
        light_color = adjust_color_brightness(base_color, 1.4)   # 浅色
        normal_color = base_color                                 # 主题色
        dark_color = adjust_color_brightness(base_color, 0.7)    # 深色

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
        Patch(facecolor='lightgray', edgecolor='black', label='Stage 1: Init to First Slider Change'),
        Patch(facecolor='gray', edgecolor='black', label='Stage 2: Slider Adjustment'),
        Patch(facecolor='darkgray', edgecolor='black', label='Stage 3: Final Confirmation')
    ]

    ax1.set_xlabel('Condition', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Average PanelDuration (seconds)', fontsize=14, fontweight='bold')
    ax1.set_title('Average PanelDuration by Condition (3 Stages)',
                  fontsize=16, fontweight='bold', pad=20)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(conditions)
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
                light_color = adjust_color_brightness(base_color, 1.4)   # 浅色
                normal_color = base_color                                 # 主题色
                dark_color = adjust_color_brightness(base_color, 0.7)    # 深色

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

                # 在Intensity和Non-Intensity之间画虚线（带背景色）
                if intensity > 0 and non_intensity > 0:
                    divider_y = s1 + intensity
                    # 先画一条浅色背景线
                    ax2.plot([x_pos - bar_width/2, x_pos + bar_width/2],
                            [divider_y, divider_y],
                            color='white', linestyle='-', linewidth=2.5, alpha=0.9, zorder=10)
                    # 再画一条黑色虚线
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

    # 添加HandlerIndex标签（手动创建图例）
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='gray', alpha=0.8, edgecolor='black',
                            label=handler_index) for handler_index in handler_indices]

    # 设置图表属性
    ax2.set_xlabel('Condition', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Average PanelDuration (seconds)', fontsize=14, fontweight='bold')
    ax2.set_title('Average PanelDuration by Condition and HandlerIndex (3 Stages)',
                  fontsize=16, fontweight='bold', pad=20)
    ax2.set_xticks(x + bar_width)
    ax2.set_xticklabels(conditions, fontsize=12)
    ax2.legend(handles=legend_elements, title='HandlerIndex', fontsize=11, title_fontsize=12)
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
    output_dir = os.path.join("output", "panel_duration")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created output directory: {output_dir}")

    print(f"Analysis timestamp: {timestamp}")

    # 检查文件夹是否存在
    if not os.path.exists(data_root):
        print(f"Error: Data folder not found: {data_root}")
        return

    # 存储数据结构: {(Condition, HandlerIndex): [PanelDuration values]}
    condition_handler_data = defaultdict(list)
    # 存储三个阶段的数据: {(Condition, HandlerIndex): {'stage1': [], 'stage2': [], 'stage3': [], 'intensity': [], 'non_intensity': []}}
    stage_data = defaultdict(lambda: {'stage1': [], 'stage2': [], 'stage3': [], 'intensity': [], 'non_intensity': []})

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
            # 提取条件和HandlerIndex
            condition, handler_index = extract_condition_and_handlerindex_from_filename(csv_file)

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
    detailed_csv_filename = f"{file_prefix}_detailed.csv"
    detailed_output_file = os.path.join(output_dir, detailed_csv_filename)
    detailed_df = pd.DataFrame(detailed_results)
    detailed_df = detailed_df.sort_values(['Participant', 'Condition', 'HandlerIndex'])
    detailed_df.to_csv(detailed_output_file, index=False, encoding='utf-8-sig')
    print(f"\nDetailed CSV saved to: {detailed_output_file}")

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
