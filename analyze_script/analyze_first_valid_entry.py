#!/usr/bin/env python3
"""
分析用户第一次进入有效区间的时间和路径长度
计算：
1. 第一次进入有效区间之前的时间和路径长度
2. 第一次进入有效区间之后的时间和路径长度
"""

import os
import pandas as pd
import re
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
from config import THEME_COLORS

# 配置matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


def extract_condition_and_handler_from_filename(filename):
    """
    从文件名中提取C条件和HandlerIndex
    例如: 10_19_175258_C3_T1_0.csv -> (C3, H0)
    """
    c_match = re.search(r'_C(\d+)_', filename)
    h_match = re.search(r'_(\d+)\.csv$', filename)

    condition = f"C{c_match.group(1)}" if c_match else None
    handler_index = f"H{h_match.group(1)}" if h_match else None

    return condition, handler_index


def calculate_path_length(df, start_idx, end_idx):
    """
    计算指定范围内的路径长度（SliderValue的累计变化量）

    Args:
        df: CSV数据的DataFrame
        start_idx: 起始索引
        end_idx: 结束索引（包含）

    Returns:
        float: 路径长度
    """
    if start_idx >= end_idx or start_idx < 0 or end_idx >= len(df):
        return 0.0

    path_length = 0.0
    for i in range(start_idx + 1, end_idx + 1):
        current_value = df['SliderValue'].iloc[i]
        previous_value = df['SliderValue'].iloc[i-1]
        path_length += abs(current_value - previous_value)

    return path_length


def analyze_single_csv(file_path):
    """
    分析单个CSV文件，计算第一次进入有效区间前后的指标

    Returns:
        dict: {
            'before_time': 第一次进入有效区间之前的时间,
            'before_path': 第一次进入有效区间之前的路径长度,
            'after_time': 第一次进入有效区间之后的时间,
            'after_path': 第一次进入有效区间之后的路径长度,
            'first_valid_idx': 第一次进入有效区间的行索引
        }
    """
    try:
        df = pd.read_csv(file_path)

        # 检查必要的列
        required_cols = ['IsInRange', 'SliderValue', 'PanelDuration']
        if not all(col in df.columns for col in required_cols):
            return None

        # 排除最后一行（用于记录总持续时间）
        if len(df) <= 1:
            return None
        df = df.iloc[:-1].reset_index(drop=True)

        # 找到第一次IsInRange为True的行
        first_valid_idx = None
        for i in range(len(df)):
            if df['IsInRange'].iloc[i] == True:
                first_valid_idx = i
                break

        # 如果从未进入有效区间
        if first_valid_idx is None:
            # 所有时间和路径都算在"before"部分
            last_idx = len(df) - 1
            # 从第一次slider变化（索引0）到最后
            total_time = df['PanelDuration'].iloc[last_idx] - df['PanelDuration'].iloc[0]
            total_path = calculate_path_length(df, 0, last_idx)
            return {
                'before_time': total_time,
                'before_path': total_path,
                'after_time': 0.0,
                'after_path': 0.0,
                'first_valid_idx': None
            }

        # 如果第一行就已经在有效区间内
        if first_valid_idx == 0:
            # 所有时间和路径都算在"after"部分
            last_idx = len(df) - 1
            # 从第一次slider变化（索引0）到最后
            total_time = df['PanelDuration'].iloc[last_idx] - df['PanelDuration'].iloc[0]
            total_path = calculate_path_length(df, 0, last_idx)
            return {
                'before_time': 0.0,
                'before_path': 0.0,
                'after_time': total_time,
                'after_path': total_path,
                'first_valid_idx': 0
            }

        # 正常情况：计算before和after
        # Before: 从第一次slider变化（索引0）到first_valid_idx
        before_time = df['PanelDuration'].iloc[first_valid_idx] - df['PanelDuration'].iloc[0]
        before_path = calculate_path_length(df, 0, first_valid_idx)

        # After: 从first_valid_idx到最后一行
        last_idx = len(df) - 1
        after_time = df['PanelDuration'].iloc[last_idx] - df['PanelDuration'].iloc[first_valid_idx]
        after_path = calculate_path_length(df, first_valid_idx, last_idx)

        return {
            'before_time': before_time,
            'before_path': before_path,
            'after_time': after_time,
            'after_path': after_path,
            'first_valid_idx': first_valid_idx
        }

    except Exception as e:
        print(f"  Error analyzing file: {e}")
        return None


def load_data(data_root):
    """
    加载所有参与者的数据

    Returns:
        tuple: (data_by_condition, data_by_handler, detailed_data)
    """
    # 检测所有P开头的参与者文件夹
    all_folders = os.listdir(data_root)
    participant_folders = sorted([f for f in all_folders
                                 if os.path.isdir(os.path.join(data_root, f))
                                 and re.match(r'^P\d+$', f)])

    print(f"Loading data...")
    print(f"Found participant folders: {', '.join(participant_folders)}")
    print("=" * 60)

    # 存储数据
    # {Condition: [(before_time, before_path, after_time, after_path), ...]}
    data_by_condition = {'C1': [], 'C2': [], 'C3': []}
    # {(Condition, HandlerIndex): [(before_time, before_path, after_time, after_path), ...]}
    data_by_handler = {}
    # 详细数据列表
    detailed_data = []

    # 遍历每个参与者文件夹
    for participant in participant_folders:
        participant_path = os.path.join(data_root, participant)
        print(f"Processing {participant}...")

        # 获取所有CSV文件
        csv_files = [f for f in os.listdir(participant_path) if f.endswith('.csv')]

        # 处理每个CSV文件
        for csv_file in csv_files:
            # 提取条件和HandlerIndex
            condition, handler_index = extract_condition_and_handler_from_filename(csv_file)

            if condition is None or handler_index is None:
                continue

            # 读取并分析CSV文件
            file_path = os.path.join(participant_path, csv_file)
            result = analyze_single_csv(file_path)

            if result is None:
                continue

            # 添加到按Condition分组的列表
            data_by_condition[condition].append((
                result['before_time'],
                result['before_path'],
                result['after_time'],
                result['after_path']
            ))

            # 添加到按(Condition, HandlerIndex)分组的列表
            key = (condition, handler_index)
            if key not in data_by_handler:
                data_by_handler[key] = []
            data_by_handler[key].append((
                result['before_time'],
                result['before_path'],
                result['after_time'],
                result['after_path']
            ))

            # 添加到详细数据列表
            detailed_data.append({
                'Participant': participant,
                'Condition': condition,
                'HandlerIndex': handler_index,
                'File': csv_file,
                'BeforeTime': result['before_time'],
                'BeforePath': result['before_path'],
                'AfterTime': result['after_time'],
                'AfterPath': result['after_path'],
                'FirstValidIndex': result['first_valid_idx']
            })

    # 打印统计信息
    print("\n" + "=" * 60)
    print("Data Statistics by Condition:")
    for condition in ['C1', 'C2', 'C3']:
        print(f"  {condition}: {len(data_by_condition[condition])} trials")

    print("\nData Statistics by Condition & HandlerIndex:")
    for condition in ['C1', 'C2', 'C3']:
        for handler_index in ['H0', 'H1', 'H2']:
            key = (condition, handler_index)
            count = len(data_by_handler.get(key, []))
            print(f"  {condition}-{handler_index}: {count} trials")
    print("=" * 60)

    return data_by_condition, data_by_handler, detailed_data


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


def plot_horizontal_bars(data_by_condition, data_by_handler, output_dir, timestamp):
    """
    绘制水平柱状图

    2x2布局：
    - 左上：Condition的Time
    - 右上：Condition的Path
    - 左下：HandlerIndex的Time
    - 右下：HandlerIndex的Path

    每根柱子分为两部分：左边是before（实心），右边是after（斜纹）
    """
    fig = plt.figure(figsize=(18, 14))

    # 创建2x2的子图布局
    ax1 = plt.subplot(2, 2, 1)  # 左上：Condition Time
    ax2 = plt.subplot(2, 2, 2)  # 右上：Condition Path
    ax3 = plt.subplot(2, 2, 3)  # 左下：HandlerIndex Time
    ax4 = plt.subplot(2, 2, 4)  # 右下：HandlerIndex Path

    conditions = ['C1', 'C2', 'C3']
    handlers = ['H0', 'H1', 'H2']
    colors = THEME_COLORS[:3]

    # ===== 上半部分：按Condition分组 =====
    # 计算每个条件的平均值
    condition_stats = {}
    for condition in conditions:
        data_list = data_by_condition[condition]
        if data_list:
            before_time_avg = np.mean([d[0] for d in data_list])
            before_path_avg = np.mean([d[1] for d in data_list])
            after_time_avg = np.mean([d[2] for d in data_list])
            after_path_avg = np.mean([d[3] for d in data_list])
        else:
            before_time_avg = before_path_avg = after_time_avg = after_path_avg = 0

        condition_stats[condition] = {
            'before_time': before_time_avg,
            'before_path': before_path_avg,
            'after_time': after_time_avg,
            'after_path': after_path_avg
        }

    # ===== 左上图(ax1)：Condition的Time =====
    y_positions_1 = []
    y_labels_1 = []
    bar_height = 0.5
    gap_between_bars = 0.15

    for i, condition in enumerate(conditions):
        stats = condition_stats[condition]
        color = colors[i]

        y_pos = i * (bar_height + gap_between_bars)

        # Before部分（实心）
        ax1.barh(y_pos, stats['before_time'], bar_height,
                color=color, alpha=0.9, edgecolor='black', linewidth=1.5)
        # After部分（斜纹）
        ax1.barh(y_pos, stats['after_time'], bar_height,
                left=stats['before_time'],
                color=color, alpha=0.9, edgecolor='black', linewidth=1.5, hatch='//')

        # 在before部分显示数值
        if stats['before_time'] > 0.5:
            ax1.text(stats['before_time']/2, y_pos,
                    f"{stats['before_time']:.2f}s",
                    va='center', ha='center', fontsize=11, fontweight='bold', color='white')
        # 在after部分显示数值
        if stats['after_time'] > 0.5:
            ax1.text(stats['before_time'] + stats['after_time']/2, y_pos,
                    f"{stats['after_time']:.2f}s",
                    va='center', ha='center', fontsize=11, fontweight='bold', color='white')
        # 在柱子末尾显示总值
        total_time = stats['before_time'] + stats['after_time']
        ax1.text(total_time, y_pos,
                f"  {total_time:.2f}s",
                va='center', ha='left', fontsize=11, fontweight='bold')

        y_positions_1.append(y_pos)
        y_labels_1.append(condition)

    ax1.set_yticks(y_positions_1)
    ax1.set_yticklabels(y_labels_1, fontsize=12, fontweight='bold')
    ax1.set_xlabel('Time (seconds)', fontsize=13, fontweight='bold')
    ax1.set_title('Time Before/After First Valid Entry by Condition',
                  fontsize=14, fontweight='bold', pad=15)
    ax1.grid(axis='x', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)
    ax1.invert_yaxis()

    # ===== 右上图(ax2)：Condition的Path =====
    y_positions_2 = []
    y_labels_2 = []

    for i, condition in enumerate(conditions):
        stats = condition_stats[condition]
        color = colors[i]

        y_pos = i * (bar_height + gap_between_bars)

        # Before部分（实心）
        ax2.barh(y_pos, stats['before_path'], bar_height,
                color=color, alpha=0.9, edgecolor='black', linewidth=1.5)
        # After部分（斜纹）
        ax2.barh(y_pos, stats['after_path'], bar_height,
                left=stats['before_path'],
                color=color, alpha=0.9, edgecolor='black', linewidth=1.5, hatch='//')

        # 在before部分显示数值
        if stats['before_path'] > 0.05:
            ax2.text(stats['before_path']/2, y_pos,
                    f"{stats['before_path']:.2f}",
                    va='center', ha='center', fontsize=11, fontweight='bold', color='white')
        # 在after部分显示数值
        if stats['after_path'] > 0.05:
            ax2.text(stats['before_path'] + stats['after_path']/2, y_pos,
                    f"{stats['after_path']:.2f}",
                    va='center', ha='center', fontsize=11, fontweight='bold', color='white')
        # 在柱子末尾显示总值
        total_path = stats['before_path'] + stats['after_path']
        ax2.text(total_path, y_pos,
                f"  {total_path:.2f}",
                va='center', ha='left', fontsize=11, fontweight='bold')

        y_positions_2.append(y_pos)
        y_labels_2.append(condition)

    ax2.set_yticks(y_positions_2)
    ax2.set_yticklabels(y_labels_2, fontsize=12, fontweight='bold')
    ax2.set_xlabel('Path Length (slider units)', fontsize=13, fontweight='bold')
    ax2.set_title('Path Length Before/After First Valid Entry by Condition',
                  fontsize=14, fontweight='bold', pad=15)
    ax2.grid(axis='x', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)
    ax2.invert_yaxis()

    # ===== 下半部分：按Condition和HandlerIndex分组 =====
    # 计算每个条件-HandlerIndex组合的平均值
    handler_stats = {}
    for condition in conditions:
        for handler in handlers:
            key = (condition, handler)
            data_list = data_by_handler.get(key, [])
            if data_list:
                before_time_avg = np.mean([d[0] for d in data_list])
                before_path_avg = np.mean([d[1] for d in data_list])
                after_time_avg = np.mean([d[2] for d in data_list])
                after_path_avg = np.mean([d[3] for d in data_list])
            else:
                before_time_avg = before_path_avg = after_time_avg = after_path_avg = 0

            handler_stats[key] = {
                'before_time': before_time_avg,
                'before_path': before_path_avg,
                'after_time': after_time_avg,
                'after_path': after_path_avg
            }

    # ===== 左下图(ax3)：HandlerIndex的Time =====
    y_positions_3 = []
    y_labels_3 = []
    bar_height_3 = 0.25
    gap_between_bars_3 = 0.08
    gap_between_handlers = 0.5

    current_y = 0
    for handler in handlers:
        # 绘制该Handler下所有Condition的Time柱（C1/C2/C3并列）
        for i, condition in enumerate(conditions):
            key = (condition, handler)
            stats = handler_stats.get(key, {'before_time': 0, 'before_path': 0,
                                         'after_time': 0, 'after_path': 0})
            color = colors[i]

            y_pos = current_y + i * (bar_height_3 + gap_between_bars_3)

            # Before部分（实心）
            ax3.barh(y_pos, stats['before_time'], bar_height_3,
                    color=color, alpha=0.9, edgecolor='black', linewidth=1.2)
            # After部分（斜纹）
            ax3.barh(y_pos, stats['after_time'], bar_height_3,
                    left=stats['before_time'],
                    color=color, alpha=0.9, edgecolor='black', linewidth=1.2, hatch='//')

            # 在before部分显示数值
            if stats['before_time'] > 0.5:
                ax3.text(stats['before_time']/2, y_pos,
                        f"{stats['before_time']:.1f}s",
                        va='center', ha='center', fontsize=9, fontweight='bold', color='white')
            # 在after部分显示数值
            if stats['after_time'] > 0.5:
                ax3.text(stats['before_time'] + stats['after_time']/2, y_pos,
                        f"{stats['after_time']:.1f}s",
                        va='center', ha='center', fontsize=9, fontweight='bold', color='white')
            # 在柱子末尾显示总值
            total_time = stats['before_time'] + stats['after_time']
            if total_time > 0.1:
                ax3.text(total_time, y_pos,
                        f"  {total_time:.1f}s",
                        va='center', ha='left', fontsize=9, fontweight='bold')

            y_positions_3.append(y_pos)
            y_labels_3.append(f'{condition}-{handler}')

        # 更新current_y到下一个Handler
        current_y += len(conditions) * (bar_height_3 + gap_between_bars_3) + gap_between_handlers

    ax3.set_yticks(y_positions_3)
    ax3.set_yticklabels(y_labels_3, fontsize=10)
    ax3.set_xlabel('Time (seconds)', fontsize=13, fontweight='bold')
    ax3.set_title('Time Before/After First Valid Entry by HandlerIndex',
                  fontsize=14, fontweight='bold', pad=15)
    ax3.grid(axis='x', alpha=0.3, linestyle='--')
    ax3.set_axisbelow(True)
    ax3.invert_yaxis()

    # ===== 右下图(ax4)：HandlerIndex的Path =====
    y_positions_4 = []
    y_labels_4 = []

    current_y = 0
    for handler in handlers:
        # 绘制该Handler下所有Condition的Path柱（C1/C2/C3并列）
        for i, condition in enumerate(conditions):
            key = (condition, handler)
            stats = handler_stats.get(key, {'before_time': 0, 'before_path': 0,
                                         'after_time': 0, 'after_path': 0})
            color = colors[i]

            y_pos = current_y + i * (bar_height_3 + gap_between_bars_3)

            # Before部分（实心）
            ax4.barh(y_pos, stats['before_path'], bar_height_3,
                    color=color, alpha=0.9, edgecolor='black', linewidth=1.2)
            # After部分（斜纹）
            ax4.barh(y_pos, stats['after_path'], bar_height_3,
                    left=stats['before_path'],
                    color=color, alpha=0.9, edgecolor='black', linewidth=1.2, hatch='//')

            # 在before部分显示数值
            if stats['before_path'] > 0.05:
                ax4.text(stats['before_path']/2, y_pos,
                        f"{stats['before_path']:.2f}",
                        va='center', ha='center', fontsize=9, fontweight='bold', color='white')
            # 在after部分显示数值
            if stats['after_path'] > 0.05:
                ax4.text(stats['before_path'] + stats['after_path']/2, y_pos,
                        f"{stats['after_path']:.2f}",
                        va='center', ha='center', fontsize=9, fontweight='bold', color='white')
            # 在柱子末尾显示总值
            total_path = stats['before_path'] + stats['after_path']
            if total_path > 0.01:
                ax4.text(total_path, y_pos,
                        f"  {total_path:.2f}",
                        va='center', ha='left', fontsize=9, fontweight='bold')

            y_positions_4.append(y_pos)
            y_labels_4.append(f'{condition}-{handler}')

        # 更新current_y到下一个Handler
        current_y += len(conditions) * (bar_height_3 + gap_between_bars_3) + gap_between_handlers

    ax4.set_yticks(y_positions_4)
    ax4.set_yticklabels(y_labels_4, fontsize=10)
    ax4.set_xlabel('Path Length (slider units)', fontsize=13, fontweight='bold')
    ax4.set_title('Path Length Before/After First Valid Entry by HandlerIndex',
                  fontsize=14, fontweight='bold', pad=15)
    ax4.grid(axis='x', alpha=0.3, linestyle='--')
    ax4.set_axisbelow(True)
    ax4.invert_yaxis()

    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='gray', alpha=0.9, edgecolor='black', label='Before (solid)'),
        Patch(facecolor='gray', alpha=0.9, edgecolor='black', hatch='//', label='After (hatched)')
    ]
    ax1.legend(handles=legend_elements, fontsize=10, loc='upper right')
    ax2.legend(handles=legend_elements, fontsize=10, loc='upper right')
    ax3.legend(handles=legend_elements, fontsize=10, loc='upper right')
    ax4.legend(handles=legend_elements, fontsize=10, loc='upper right')

    # 统一上下图表的X轴刻度
    # 左侧：Time刻度统一
    time_xlim_max = max(ax1.get_xlim()[1], ax3.get_xlim()[1])
    ax1.set_xlim(0, time_xlim_max)
    ax3.set_xlim(0, time_xlim_max)

    # 右侧：Path刻度统一
    path_xlim_max = max(ax2.get_xlim()[1], ax4.get_xlim()[1])
    ax2.set_xlim(0, path_xlim_max)
    ax4.set_xlim(0, path_xlim_max)

    plt.tight_layout()

    # 保存图表
    output_file = os.path.join(output_dir, f"first_valid_entry_{timestamp}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Plot saved to: {output_file}")


def analyze_first_valid_entry():
    """
    主分析函数
    """
    # 时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 数据文件夹路径
    data_root = r"E:\ExperimentData\DataLogger"
    output_dir = os.path.join("output", "first_valid_entry")

    # 创建输出文件夹
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created output directory: {output_dir}")

    # 检查数据文件夹是否存在
    if not os.path.exists(data_root):
        print(f"Error: Data folder not found: {data_root}")
        return

    # 加载数据
    data_by_condition, data_by_handler, detailed_data = load_data(data_root)

    # 检查是否有数据
    if all(len(data_by_condition[c]) == 0 for c in ['C1', 'C2', 'C3']):
        print("Error: No data found")
        return

    # 保存详细CSV
    print("\nSaving detailed CSV...")
    detailed_df = pd.DataFrame(detailed_data)
    detailed_csv_path = os.path.join(output_dir, f"first_valid_entry_{timestamp}_detailed.csv")
    detailed_df.to_csv(detailed_csv_path, index=False, encoding='utf-8-sig')
    print(f"Detailed CSV saved to: {detailed_csv_path}")

    # 生成汇总数据
    print("\nGenerating summary CSV...")
    summary_data = []

    # 按Condition汇总
    for condition in ['C1', 'C2', 'C3']:
        data_list = data_by_condition[condition]
        if data_list:
            before_time_mean = np.mean([d[0] for d in data_list])
            before_time_std = np.std([d[0] for d in data_list])
            before_path_mean = np.mean([d[1] for d in data_list])
            before_path_std = np.std([d[1] for d in data_list])
            after_time_mean = np.mean([d[2] for d in data_list])
            after_time_std = np.std([d[2] for d in data_list])
            after_path_mean = np.mean([d[3] for d in data_list])
            after_path_std = np.std([d[3] for d in data_list])
            count = len(data_list)
        else:
            before_time_mean = before_time_std = 0
            before_path_mean = before_path_std = 0
            after_time_mean = after_time_std = 0
            after_path_mean = after_path_std = 0
            count = 0

        summary_data.append({
            'Condition': condition,
            'HandlerIndex': 'All',
            'BeforeTime_Mean': before_time_mean,
            'BeforeTime_Std': before_time_std,
            'BeforePath_Mean': before_path_mean,
            'BeforePath_Std': before_path_std,
            'AfterTime_Mean': after_time_mean,
            'AfterTime_Std': after_time_std,
            'AfterPath_Mean': after_path_mean,
            'AfterPath_Std': after_path_std,
            'Count': count
        })

    # 按Condition和HandlerIndex汇总
    for condition in ['C1', 'C2', 'C3']:
        for handler_index in ['H0', 'H1', 'H2']:
            key = (condition, handler_index)
            data_list = data_by_handler.get(key, [])
            if data_list:
                before_time_mean = np.mean([d[0] for d in data_list])
                before_time_std = np.std([d[0] for d in data_list])
                before_path_mean = np.mean([d[1] for d in data_list])
                before_path_std = np.std([d[1] for d in data_list])
                after_time_mean = np.mean([d[2] for d in data_list])
                after_time_std = np.std([d[2] for d in data_list])
                after_path_mean = np.mean([d[3] for d in data_list])
                after_path_std = np.std([d[3] for d in data_list])
                count = len(data_list)
            else:
                before_time_mean = before_time_std = 0
                before_path_mean = before_path_std = 0
                after_time_mean = after_time_std = 0
                after_path_mean = after_path_std = 0
                count = 0

            summary_data.append({
                'Condition': condition,
                'HandlerIndex': handler_index,
                'BeforeTime_Mean': before_time_mean,
                'BeforeTime_Std': before_time_std,
                'BeforePath_Mean': before_path_mean,
                'BeforePath_Std': before_path_std,
                'AfterTime_Mean': after_time_mean,
                'AfterTime_Std': after_time_std,
                'AfterPath_Mean': after_path_mean,
                'AfterPath_Std': after_path_std,
                'Count': count
            })

    summary_df = pd.DataFrame(summary_data)
    summary_csv_path = os.path.join(output_dir, f"first_valid_entry_{timestamp}_summary.csv")
    summary_df.to_csv(summary_csv_path, index=False, encoding='utf-8-sig')
    print(f"Summary CSV saved to: {summary_csv_path}")

    # 绘制图表
    print("\nGenerating plot...")
    plot_horizontal_bars(data_by_condition, data_by_handler, output_dir, timestamp)

    print("\nAnalysis completed!")


if __name__ == "__main__":
    analyze_first_valid_entry()
