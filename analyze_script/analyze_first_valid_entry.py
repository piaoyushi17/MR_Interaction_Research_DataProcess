#!/usr/bin/env python3
"""
分析用户第一次进入有效区间的时间和路径长度
计算：
1. 第一次进入有效区间之前的时间和路径长度
2. 第一次进入有效区间之后的时间和路径长度
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from config import THEME_COLORS
from analyze_utils import AnalysisConfig, PathManager, DataLoader, Visualizer, CSVExporter, StatisticalAnalyzer

# 配置matplotlib支持中文
Visualizer.setup_matplotlib()


def calculate_path_length(df, start_idx, end_idx):
    """
    计算指定范围内的路径长度（SliderValue的累计变化量）
    只累加同一SliderType内部的连续变化，当SliderType切换时不计算差值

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
        # 检查当前行和前一行的SliderType是否相同
        current_type = df['SliderType'].iloc[i]
        previous_type = df['SliderType'].iloc[i-1]

        # 只有当SliderType相同时才计算路径变化
        if current_type == previous_type:
            current_value = df['SliderValue'].iloc[i]
            previous_value = df['SliderValue'].iloc[i-1]
            path_length += abs(current_value - previous_value)

    return path_length

def calculate_active_time(df, start_idx, end_idx):
    """
    计算指定范围内的“有效调节时间”（Active time）：
    只累加同一 SliderType 内部连续采样之间的时间差；
    当 SliderType 切换时，不把跨 slider 的时间算进来。
    """
    if start_idx >= end_idx or start_idx < 0 or end_idx >= len(df):
        return 0.0

    active_time = 0.0
    for i in range(start_idx + 1, end_idx + 1):
        # 只有当 SliderType 相同时才累加时间差
        if df['SliderType'].iloc[i] == df['SliderType'].iloc[i - 1]:
            dt = df['PanelDuration'].iloc[i] - df['PanelDuration'].iloc[i - 1]
            if dt > 0:  # 防御：偶发重复/乱序
                active_time += dt

    return active_time



def analyze_single_csv(file_path):
    """
    分析单个CSV文件，按SliderType分别计算第一次进入有效区间前后的指标

    Returns:
        list: 每个SliderType一个字典 [{
            'slider_type': SliderType名称,
            'before_time': 第一次进入有效区间之前的时间,
            'before_path': 第一次进入有效区间之前的路径长度,
            'after_time': 第一次进入有效区间之后的时间,
            'after_path': 第一次进入有效区间之后的路径长度,
            'first_valid_idx': 第一次进入有效区间的行索引
        }, ...]
    """
    try:
        df = pd.read_csv(file_path)

        # 检查必要的列
        required_cols = ['IsInRange', 'SliderValue', 'PanelDuration', 'SliderType']
        if not all(col in df.columns for col in required_cols):
            return None

        # 排除最后一行（用于记录总持续时间）
        if len(df) <= 1:
            return None
        df = df.iloc[:-1].reset_index(drop=True)

        # 获取所有不同的SliderType
        slider_types = df['SliderType'].unique()

        results = []

        # 对每个SliderType分别统计
        for slider_type in slider_types:
            # 筛选出该SliderType的所有行
            type_mask = df['SliderType'] == slider_type
            type_indices = df[type_mask].index.tolist()

            if len(type_indices) == 0:
                continue

            # 在该SliderType的行中，找到第一次IsInRange为True的行
            first_valid_idx = None
            for idx in type_indices:
                if df['IsInRange'].iloc[idx] == True:
                    first_valid_idx = idx
                    break

            # 该SliderType的第一行和最后一行索引
            first_type_idx = type_indices[0]
            last_type_idx = type_indices[-1]

            # 如果该SliderType从未进入有效区间
            if first_valid_idx is None:
                # 所有时间和路径都算在"before"部分
                total_time = calculate_active_time(df, first_type_idx, last_type_idx)
                total_path = calculate_path_length(df, first_type_idx, last_type_idx)
                # 计算elapsed总时长（墙钟时间），用于核对active time
                total_elapsed = df['PanelDuration'].iloc[last_type_idx] - df['PanelDuration'].iloc[first_type_idx]
                results.append({
                    'slider_type': slider_type,
                    'before_time': total_time,
                    'before_path': total_path,
                    'after_time': 0.0,
                    'after_path': 0.0,
                    'before_elapsed': float(total_elapsed),
                    'after_elapsed': 0.0,
                    'before_interruption': float(total_elapsed - total_time),
                    'after_interruption': 0.0,
                    'first_valid_idx': None
                })
                continue

            # 如果该SliderType第一行就已经在有效区间内
            if first_valid_idx == first_type_idx:
                # 所有时间和路径都算在"after"部分
                total_time = calculate_active_time(df, first_type_idx, last_type_idx)
                total_path = calculate_path_length(df, first_type_idx, last_type_idx)
                # 计算elapsed总时长（墙钟时间），用于核对active time
                total_elapsed = df['PanelDuration'].iloc[last_type_idx] - df['PanelDuration'].iloc[first_type_idx]
                results.append({
                    'slider_type': slider_type,
                    'before_time': 0.0,
                    'before_path': 0.0,
                    'after_time': total_time,
                    'after_path': total_path,
                    'before_elapsed': 0.0,
                    'after_elapsed': float(total_elapsed),
                    'before_interruption': 0.0,
                    'after_interruption': float(total_elapsed - total_time),
                    'first_valid_idx': first_type_idx
                })
                continue

            # 正常情况：计算before和after
            # Before: 从该SliderType第一次出现到第一次进入有效区间
            before_time = calculate_active_time(df, first_type_idx, first_valid_idx)
            before_path = calculate_path_length(df, first_type_idx, first_valid_idx)

            # After: 从第一次进入有效区间到该SliderType最后一次出现
            after_time  = calculate_active_time(df, first_valid_idx, last_type_idx)
            after_path = calculate_path_length(df, first_valid_idx, last_type_idx)

            # --- elapsed time（墙钟时间，用于核对） ---
            before_elapsed = df['PanelDuration'].iloc[first_valid_idx] - df['PanelDuration'].iloc[first_type_idx]
            after_elapsed  = df['PanelDuration'].iloc[last_type_idx] - df['PanelDuration'].iloc[first_valid_idx]

            results.append({
                'slider_type': slider_type,
                'before_time': before_time,
                'before_path': before_path,
                'after_time': after_time,
                'after_path': after_path,
                # 核对字段：Interruption = Elapsed - Active
                'before_elapsed': float(before_elapsed),
                'after_elapsed': float(after_elapsed),
                'before_interruption': float(before_elapsed - before_time),
                'after_interruption': float(after_elapsed - after_time),
                'first_valid_idx': first_valid_idx
            })

        return results

    except Exception as e:
        print(f"  Error analyzing file: {e}")
        return None


def load_data():
    """
    加载所有参与者的数据

    Returns:
        tuple: (data_by_condition, data_by_task, detailed_data, data_by_participant_condition)
        - data_by_condition: 按Condition分组的原始trial数据
        - data_by_task: 按(Condition, Task)分组的原始trial数据
        - detailed_data: 详细数据列表
        - data_by_participant_condition: 按(Participant, Condition)聚合后的平均值数据，用于显著性分析
    """
    data_root = AnalysisConfig.DATA_ROOT

    # 自动检测所有P开头的参与者文件夹
    participant_folders = DataLoader.get_participant_folders()

    if not participant_folders:
        print("Error: No participant folders (P01, P02, etc.) found in data directory")
        return None, None, None, None, ""

    print(f"Loading data...")
    print(f"Found participant folders: {', '.join(participant_folders)}")
    print("=" * 60)

    # 存储数据
    # {Condition: [(before_time, before_path, after_time, after_path), ...]}
    data_by_condition = {'C1': [], 'C2': [], 'C3': []}
    # {(Condition, Task): [(before_time, before_path, after_time, after_path), ...]}
    data_by_task = {}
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
            # 提取条件、Task和HandlerIndex
            condition, task, handler_index = DataLoader.extract_condition_task_and_handler_from_filename(csv_file)

            if condition is None or task is None or handler_index is None:
                continue

            # 读取并分析CSV文件
            file_path = os.path.join(participant_path, csv_file)
            results = analyze_single_csv(file_path)

            if results is None or len(results) == 0:
                continue

            # results是一个列表，每个SliderType一个字典
            for result in results:
                slider_type = result['slider_type']

                # 添加到按Condition分组的列表
                data_by_condition[condition].append((
                    result['before_time'],
                    result['before_path'],
                    result['after_time'],
                    result['after_path']
                ))

                # 添加到按(Condition, Task)分组的列表
                key = (condition, task)
                if key not in data_by_task:
                    data_by_task[key] = []
                data_by_task[key].append((
                    result['before_time'],
                    result['before_path'],
                    result['after_time'],
                    result['after_path']
                ))

                # 添加到详细数据列表
                detailed_data.append({
                    'Participant': participant,
                    'Condition': condition,
                    'Task': task,
                    'HandlerIndex': handler_index,
                    'SliderType': slider_type,
                    'File': csv_file,
                    'BeforeTime': result['before_time'],
                    'BeforePath': result['before_path'],
                    'AfterTime': result['after_time'],
                    'AfterPath': result['after_path'],
                    'BeforeElapsed': result.get('before_elapsed', np.nan),
                    'AfterElapsed': result.get('after_elapsed', np.nan),
                    'BeforeInterruption': result.get('before_interruption', np.nan),
                    'AfterInterruption': result.get('after_interruption', np.nan),
                    'FirstValidIndex': result['first_valid_idx']
                })

    # 打印统计信息
    print("\n" + "=" * 60)
    print("Data Statistics by Condition:")
    for condition in ['C1', 'C2', 'C3']:
        print(f"  {condition}: {len(data_by_condition[condition])} trials")

    print("\nData Statistics by Condition & Task:")
    for condition in ['C1', 'C2', 'C3']:
        for task in ['T1', 'T2', 'T3']:
            key = (condition, task)
            count = len(data_by_task.get(key, []))
            print(f"  {condition}-{task}: {count} trials")
    print("=" * 60)

    # 按 (Participant, Condition) 聚合数据，计算每个被试者在每个条件下的平均值
    # 用于显著性分析，每个条件的样本量 = 被试数（每个被试在该条件下一个平均值）
    data_by_participant_condition = {'C1': [], 'C2': [], 'C3': []}

    # 将detailed_data转为DataFrame便于聚合
    if detailed_data:
        df_detailed = pd.DataFrame(detailed_data)
        # 按 Participant 和 Condition 分组，计算各指标的平均值
        grouped = df_detailed.groupby(['Participant', 'Condition']).agg({
            'BeforeTime': 'mean',
            'BeforePath': 'mean',
            'AfterTime': 'mean',
            'AfterPath': 'mean'
        }).reset_index()

        # ====== 关键修正：显式按 Participant 对齐，避免配对错位 ======
        wide = grouped.pivot(index='Participant', columns='Condition',
                             values=['BeforeTime', 'BeforePath', 'AfterTime', 'AfterPath'])

        # 只保留三条件都有数据的 participant，保证被试内配对严格成立
        valid_participants = wide.dropna().index.tolist()
        valid_participants.sort()

        for condition in ['C1', 'C2', 'C3']:
            data_by_participant_condition[condition] = [
                (
                    float(wide.loc[p, ('BeforeTime', condition)]),
                    float(wide.loc[p, ('BeforePath', condition)]),
                    float(wide.loc[p, ('AfterTime', condition)]),
                    float(wide.loc[p, ('AfterPath', condition)])
                )
                for p in valid_participants
            ]

        print(f"\nPaired alignment check: {len(valid_participants)} participants kept (C1/C2/C3 all present).")

        print("\nData Statistics for Significance Analysis (aggregated by Participant-Condition):")
        for condition in ['C1', 'C2', 'C3']:
            print(f"  {condition}: {len(data_by_participant_condition[condition])} samples (one per participant)")

    # ====== Active vs Elapsed 核对输出（写入最终TXT）======
    sanity_text = ""
    if detailed_data:
        df_sanity = pd.DataFrame(detailed_data)

        def _summ(x):
            x = pd.to_numeric(x, errors='coerce').dropna()
            if len(x) == 0:
                return {'n': 0, 'mean': 0.0, 'median': 0.0, 'max': 0.0, 'pct_pos': 0.0}
            eps = 1e-9
            return {
                'n': int(len(x)),
                'mean': float(x.mean()),
                'median': float(x.median()),
                'max': float(x.max()),
                'pct_pos': float((x > eps).mean() * 100.0),
            }

        def _fmt_block(title, s):
            return (
                f"\n{title}\n"
                f"  N = {s['n']}\n"
                f"  mean = {s['mean']:.6f}\n"
                f"  median = {s['median']:.6f}\n"
                f"  max = {s['max']:.6f}\n"
                f"  pct(>0) = {s['pct_pos']:.2f}%\n"
            )

        lines = []
        lines.append("=" * 80)
        lines.append("四、Active vs Elapsed 核对输出（Interruption = Elapsed - Active）")
        lines.append("=" * 80)

        # Overall
        lines.append(_fmt_block("Overall - BeforeInterruption", _summ(df_sanity['BeforeInterruption'])))
        lines.append(_fmt_block("Overall - AfterInterruption", _summ(df_sanity['AfterInterruption'])))

        # By condition
        for c in ['C1', 'C2', 'C3']:
            sub = df_sanity[df_sanity['Condition'] == c]
            lines.append(_fmt_block(f"{c} - BeforeInterruption", _summ(sub['BeforeInterruption'])))
            lines.append(_fmt_block(f"{c} - AfterInterruption", _summ(sub['AfterInterruption'])))

        sanity_text = "\n".join(lines)

    return data_by_condition, data_by_task, detailed_data, data_by_participant_condition, sanity_text


def plot_horizontal_bars(data_by_participant_condition, data_by_task, output_dir, timestamp):
    """
    绘制水平柱状图

    2x2布局：
    - 左上：Condition的Time（聚合数据 + SE）
    - 右上：Condition的Path（聚合数据 + SE）
    - 左下：Task的Time（原始trial数据）
    - 右下：Task的Path（原始trial数据）

    每根柱子分为两部分：左边是before（浅色），右边是after（深色）
    上半部分在before末端和after末端显示标准误SE的error bar
    """
    fig = plt.figure(figsize=(18, 14))

    # 创建2x2的子图布局
    ax1 = plt.subplot(2, 2, 1)  # 左上：Condition Time
    ax2 = plt.subplot(2, 2, 2)  # 右上：Condition Path
    ax3 = plt.subplot(2, 2, 3)  # 左下：Task Time
    ax4 = plt.subplot(2, 2, 4)  # 右下：Task Path

    conditions = ['C1', 'C2', 'C3']
    tasks = ['T1', 'T2', 'T3']
    colors = THEME_COLORS[:3]

    # ===== 上半部分：按Condition分组（使用聚合数据） =====
    # 计算每个条件的平均值和标准误SE
    condition_stats = {}
    for condition in conditions:
        data_list = data_by_participant_condition[condition]
        if data_list:
            n = len(data_list)
            before_time_values = [d[0] for d in data_list]
            before_path_values = [d[1] for d in data_list]
            after_time_values = [d[2] for d in data_list]
            after_path_values = [d[3] for d in data_list]

            before_time_avg = np.mean(before_time_values)
            before_path_avg = np.mean(before_path_values)
            after_time_avg = np.mean(after_time_values)
            after_path_avg = np.mean(after_path_values)

            # 计算标准误 SE = std / sqrt(n)
            before_time_se = np.std(before_time_values, ddof=1) / np.sqrt(n)
            before_path_se = np.std(before_path_values, ddof=1) / np.sqrt(n)
            after_time_se = np.std(after_time_values, ddof=1) / np.sqrt(n)
            after_path_se = np.std(after_path_values, ddof=1) / np.sqrt(n)
        else:
            before_time_avg = before_path_avg = after_time_avg = after_path_avg = 0
            before_time_se = before_path_se = after_time_se = after_path_se = 0

        condition_stats[condition] = {
            'before_time': before_time_avg,
            'before_path': before_path_avg,
            'after_time': after_time_avg,
            'after_path': after_path_avg,
            'before_time_se': before_time_se,
            'before_path_se': before_path_se,
            'after_time_se': after_time_se,
            'after_path_se': after_path_se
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

        # Before部分（浅色）
        ax1.barh(y_pos, stats['before_time'], bar_height,
                color=color, alpha=0.5, edgecolor='black', linewidth=1.5)
        # After部分（深色）
        ax1.barh(y_pos, stats['after_time'], bar_height,
                left=stats['before_time'],
                color=color, alpha=1.0, edgecolor='black', linewidth=1.5)

        # 添加SE error bar：before末端
        ax1.errorbar(stats['before_time'], y_pos,
                    xerr=stats['before_time_se'],
                    fmt='none', color='black', capsize=4, capthick=1.5, elinewidth=1.5)
        # 添加SE error bar：after末端
        total_time = stats['before_time'] + stats['after_time']
        ax1.errorbar(total_time, y_pos,
                    xerr=stats['after_time_se'],
                    fmt='none', color='black', capsize=4, capthick=1.5, elinewidth=1.5)

        # 在before部分显示数值（黑色）
        if stats['before_time'] > 0.5:
            ax1.text(stats['before_time']/2, y_pos,
                    f"{stats['before_time']:.2f}s",
                    va='center', ha='center', fontsize=11, fontweight='bold', color='black')
        # 在after部分显示数值（白色）
        if stats['after_time'] > 0.5:
            ax1.text(stats['before_time'] + stats['after_time']/2, y_pos,
                    f"{stats['after_time']:.2f}s",
                    va='center', ha='center', fontsize=11, fontweight='bold', color='white')
        # 在柱子末尾显示总值（留出SE空间）
        ax1.text(total_time + stats['after_time_se'] + 0.1, y_pos,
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

        # Before部分（浅色）
        ax2.barh(y_pos, stats['before_path'], bar_height,
                color=color, alpha=0.5, edgecolor='black', linewidth=1.5)
        # After部分（深色）
        ax2.barh(y_pos, stats['after_path'], bar_height,
                left=stats['before_path'],
                color=color, alpha=1.0, edgecolor='black', linewidth=1.5)

        # 添加SE error bar：before末端
        ax2.errorbar(stats['before_path'], y_pos,
                    xerr=stats['before_path_se'],
                    fmt='none', color='black', capsize=4, capthick=1.5, elinewidth=1.5)
        # 添加SE error bar：after末端
        total_path = stats['before_path'] + stats['after_path']
        ax2.errorbar(total_path, y_pos,
                    xerr=stats['after_path_se'],
                    fmt='none', color='black', capsize=4, capthick=1.5, elinewidth=1.5)

        # 在before部分显示数值（黑色）
        if stats['before_path'] > 0.05:
            ax2.text(stats['before_path']/2, y_pos,
                    f"{stats['before_path']:.2f}",
                    va='center', ha='center', fontsize=11, fontweight='bold', color='black')
        # 在after部分显示数值（白色）
        if stats['after_path'] > 0.05:
            ax2.text(stats['before_path'] + stats['after_path']/2, y_pos,
                    f"{stats['after_path']:.2f}",
                    va='center', ha='center', fontsize=11, fontweight='bold', color='white')
        # 在柱子末尾显示总值（留出SE空间）
        ax2.text(total_path + stats['after_path_se'] + 0.01, y_pos,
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

    # ===== 下半部分：按Condition和Task分组 =====
    # 计算每个条件-Task组合的平均值
    task_stats = {}
    for condition in conditions:
        for task in tasks:
            key = (condition, task)
            data_list = data_by_task.get(key, [])
            if data_list:
                before_time_avg = np.mean([d[0] for d in data_list])
                before_path_avg = np.mean([d[1] for d in data_list])
                after_time_avg = np.mean([d[2] for d in data_list])
                after_path_avg = np.mean([d[3] for d in data_list])
            else:
                before_time_avg = before_path_avg = after_time_avg = after_path_avg = 0

            task_stats[key] = {
                'before_time': before_time_avg,
                'before_path': before_path_avg,
                'after_time': after_time_avg,
                'after_path': after_path_avg
            }

    # ===== 左下图(ax3)：Task的Time =====
    y_positions_3 = []
    y_labels_3 = []
    bar_height_3 = 0.25
    gap_between_bars_3 = 0.08
    gap_between_tasks = 0.5

    current_y = 0
    for task in tasks:
        # 绘制该Task下所有Condition的Time柱（C1/C2/C3并列）
        for i, condition in enumerate(conditions):
            key = (condition, task)
            stats = task_stats.get(key, {'before_time': 0, 'before_path': 0,
                                         'after_time': 0, 'after_path': 0})
            color = colors[i]

            y_pos = current_y + i * (bar_height_3 + gap_between_bars_3)

            # Before部分（浅色）
            ax3.barh(y_pos, stats['before_time'], bar_height_3,
                    color=color, alpha=0.5, edgecolor='black', linewidth=1.2)
            # After部分（深色）
            ax3.barh(y_pos, stats['after_time'], bar_height_3,
                    left=stats['before_time'],
                    color=color, alpha=1.0, edgecolor='black', linewidth=1.2)

            # 在before部分显示数值（黑色）
            if stats['before_time'] > 0.5:
                ax3.text(stats['before_time']/2, y_pos,
                        f"{stats['before_time']:.1f}s",
                        va='center', ha='center', fontsize=9, fontweight='bold', color='black')
            # 在after部分显示数值（白色）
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
            y_labels_3.append(f'{condition}-{task}')

        # 更新current_y到下一个Task
        current_y += len(conditions) * (bar_height_3 + gap_between_bars_3) + gap_between_tasks

    ax3.set_yticks(y_positions_3)
    ax3.set_yticklabels(y_labels_3, fontsize=10)
    ax3.set_xlabel('Time (seconds)', fontsize=13, fontweight='bold')
    ax3.set_title('Time Before/After First Valid Entry by Task',
                  fontsize=14, fontweight='bold', pad=15)
    ax3.grid(axis='x', alpha=0.3, linestyle='--')
    ax3.set_axisbelow(True)
    ax3.invert_yaxis()

    # ===== 右下图(ax4)：Task的Path =====
    y_positions_4 = []
    y_labels_4 = []

    current_y = 0
    for task in tasks:
        # 绘制该Task下所有Condition的Path柱（C1/C2/C3并列）
        for i, condition in enumerate(conditions):
            key = (condition, task)
            stats = task_stats.get(key, {'before_time': 0, 'before_path': 0,
                                         'after_time': 0, 'after_path': 0})
            color = colors[i]

            y_pos = current_y + i * (bar_height_3 + gap_between_bars_3)

            # Before部分（浅色）
            ax4.barh(y_pos, stats['before_path'], bar_height_3,
                    color=color, alpha=0.5, edgecolor='black', linewidth=1.2)
            # After部分（深色）
            ax4.barh(y_pos, stats['after_path'], bar_height_3,
                    left=stats['before_path'],
                    color=color, alpha=1.0, edgecolor='black', linewidth=1.2)

            # 在before部分显示数值（黑色）
            if stats['before_path'] > 0.05:
                ax4.text(stats['before_path']/2, y_pos,
                        f"{stats['before_path']:.2f}",
                        va='center', ha='center', fontsize=9, fontweight='bold', color='black')
            # 在after部分显示数值（白色）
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
            y_labels_4.append(f'{condition}-{task}')

        # 更新current_y到下一个Task
        current_y += len(conditions) * (bar_height_3 + gap_between_bars_3) + gap_between_tasks

    ax4.set_yticks(y_positions_4)
    ax4.set_yticklabels(y_labels_4, fontsize=10)
    ax4.set_xlabel('Path Length (slider units)', fontsize=13, fontweight='bold')
    ax4.set_title('Path Length Before/After First Valid Entry by Task',
                  fontsize=14, fontweight='bold', pad=15)
    ax4.grid(axis='x', alpha=0.3, linestyle='--')
    ax4.set_axisbelow(True)
    ax4.invert_yaxis()

    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='gray', alpha=0.5, edgecolor='black', label='Before (light)'),
        Patch(facecolor='gray', alpha=1.0, edgecolor='black', label='After (dark)')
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
    Visualizer.save_figure(output_file, dpi=300)


def analyze_conditions_total(data_by_participant_condition, alpha=0.05):
    """
    分析C1/C2/C3的总time和总path

    Args:
        data_by_participant_condition: {Condition: [(before_time, before_path, after_time, after_path), ...], ...}
            已按(Participant, Condition)聚合的数据，每个被试在每个条件下一个样本
        alpha: 显著性水平

    Returns:
        dict: {
            'total_time': {...},
            'total_path': {...}
        }
    """
    conditions = ['C1', 'C2', 'C3']

    # 构建总time数据
    total_time_data = {}
    for condition in conditions:
        data_list = data_by_participant_condition[condition]
        total_time_data[condition] = [d[0] + d[2] for d in data_list]

    # 构建总path数据
    total_path_data = {}
    for condition in conditions:
        data_list = data_by_participant_condition[condition]
        total_path_data[condition] = [d[1] + d[3] for d in data_list]

    # 使用 StatisticalAnalyzer 进行分析
    total_time_analysis = StatisticalAnalyzer.full_analysis(
        total_time_data, "C1/C2/C3 总Time (Before+After)", alpha, conditions
    )
    total_path_analysis = StatisticalAnalyzer.full_analysis(
        total_path_data, "C1/C2/C3 总Path (Before+After)", alpha, conditions
    )

    return {
        'total_time': total_time_analysis,
        'total_path': total_path_analysis
    }


def analyze_before_after_paired(data_by_participant_condition, alpha=0.05):
    """
    分析before和after的time和path (配对检验，按条件两两比较)
    先做Friedman检验，再进行Bonferroni校正的两两比较

    Args:
        data_by_participant_condition: {Condition: [(before_time, before_path, after_time, after_path), ...], ...}
            已按(Participant, Condition)聚合的数据，每个被试在每个条件下一个样本
        alpha: 显著性水平

    Returns:
        dict: {
            'before_time': {...},
            'after_time': {...},
            'before_path': {...},
            'after_path': {...}
        }
    """
    conditions = ['C1', 'C2', 'C3']

    # 构建各指标的数据字典
    before_time_data = {c: [d[0] for d in data_by_participant_condition[c]] for c in conditions}
    after_time_data = {c: [d[2] for d in data_by_participant_condition[c]] for c in conditions}
    before_path_data = {c: [d[1] for d in data_by_participant_condition[c]] for c in conditions}
    after_path_data = {c: [d[3] for d in data_by_participant_condition[c]] for c in conditions}

    # 使用 StatisticalAnalyzer 进行分析
    return {
        'before_time': StatisticalAnalyzer.full_analysis(
            before_time_data, "Before Time 条件间比较", alpha, conditions
        ),
        'after_time': StatisticalAnalyzer.full_analysis(
            after_time_data, "After Time 条件间比较", alpha, conditions
        ),
        'before_path': StatisticalAnalyzer.full_analysis(
            before_path_data, "Before Path 条件间比较", alpha, conditions
        ),
        'after_path': StatisticalAnalyzer.full_analysis(
            after_path_data, "After Path 条件间比较", alpha, conditions
        )
    }


def save_statistical_results(conditions_results, before_after_results, output_dir, timestamp, sanity_text):
    """
    保存统计分析结果到TXT文件

    Args:
        conditions_results: analyze_conditions_total的返回结果
        before_after_results: analyze_before_after_paired的返回结果
        output_dir: 输出目录
        timestamp: 时间戳
    """
    txt_path = os.path.join(output_dir, f"statistical_analysis_{timestamp}.txt")

    # ===== 生成TXT文件（使用 StatisticalAnalyzer 返回的 text 字段）=====
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("First Valid Entry 分析结果（含统计检验）\n")
        f.write("=" * 80 + "\n")
        f.write(f"分析时间: {timestamp}\n")
        f.write("分析内容: 第一次进入有效区间前后的时间和路径长度\n")

        # 一、C1/C2/C3总time和总path的显著性检验
        f.write("\n" + "=" * 80 + "\n")
        f.write("一、C1/C2/C3 总Time和总Path的显著性检验\n")
        f.write("=" * 80 + "\n")

        # 使用 StatisticalAnalyzer 返回的格式化文本
        f.write(conditions_results['total_time']['text'])
        f.write("\n")
        f.write(conditions_results['total_path']['text'])

        # 二、Before和After的Time和Path条件间比较
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("二、Before和After的Time和Path条件间比较\n")
        f.write("=" * 80 + "\n")

        f.write(before_after_results['before_time']['text'])
        f.write("\n")
        f.write(before_after_results['after_time']['text'])
        f.write("\n")
        f.write(before_after_results['before_path']['text'])
        f.write("\n")
        f.write(before_after_results['after_path']['text'])

        # 说明
        f.write("\n\n" + "=" * 80 + "\n")
        f.write("三、分析说明\n")
        f.write("=" * 80 + "\n\n")
        f.write("说明：\n")
        f.write("  - Time单位：秒，Path单位：滑条单位\n")
        f.write("  - 本分析使用被试内设计（每个被试经历所有模式）\n")
        f.write("  - 正态性检验：Shapiro-Wilk Test (α = 0.05)\n")
        f.write("  - 主效应检验：根据正态性选择 ANOVA 或 Friedman 检验\n")
        f.write("  - 事后检验：配对t检验或Wilcoxon Signed-Rank Test + Bonferroni校正\n")
        f.write("  - Bonferroni校正：α = 0.05 / 3 = 0.0167\n")
        f.write("\n\n")
        if sanity_text:
            f.write(sanity_text)
            f.write("\n")

        f.write("=" * 80 + "\n")

    print(f"  Statistical results saved to: {txt_path}")


def analyze_first_valid_entry():
    """
    主分析函数
    """
    # 生成时间戳
    timestamp = AnalysisConfig.get_timestamp()

    # 创建路径管理器
    path_manager = PathManager("first_valid_entry")
    output_dir = path_manager.create_output_dir()

    print(f"Analysis timestamp: {timestamp}")

    # 检查数据文件夹是否存在
    if not PathManager.check_data_root():
        return

    # 加载数据
    data_by_condition, data_by_task, detailed_data, data_by_participant_condition, sanity_text = load_data()


    # 检查是否有数据
    if data_by_condition is None or all(len(data_by_condition[c]) == 0 for c in ['C1', 'C2', 'C3']):
        print("Error: No data found")
        return

    # 保存详细CSV
    print("\nSaving detailed CSV...")
    detailed_df = pd.DataFrame(detailed_data)
    detailed_csv_path = path_manager.get_csv_path("first_valid_entry", timestamp, suffix="detailed")
    CSVExporter.save_dataframe(detailed_df, detailed_csv_path)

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
            'Task': 'All',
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

    # 按Condition和Task汇总
    for condition in ['C1', 'C2', 'C3']:
        for task in ['T1', 'T2', 'T3']:
            key = (condition, task)
            data_list = data_by_task.get(key, [])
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
                'Task': task,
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
    summary_csv_path = path_manager.get_csv_path("first_valid_entry", timestamp, suffix="summary")
    CSVExporter.save_dataframe(summary_df, summary_csv_path)

    # 绘制图表（上半部分使用聚合数据+SE，下半部分使用原始trial数据）
    print("\nGenerating visualization chart...")
    plot_horizontal_bars(data_by_participant_condition, data_by_task, output_dir, timestamp)

    # 执行统计分析（使用按Participant-Condition聚合后的数据，样本容量=被试数×条件数=24）
    print("\nPerforming statistical analysis...")
    print("  Analyzing C1/C2/C3 total time and path...")
    conditions_results = analyze_conditions_total(data_by_participant_condition, alpha=0.05)

    print("  Analyzing before/after time and path...")
    before_after_results = analyze_before_after_paired(data_by_participant_condition, alpha=0.05)

    # 保存统计分析结果
    print("\nSaving statistical analysis results...")
    save_statistical_results(conditions_results, before_after_results, output_dir, timestamp, sanity_text if 'sanity_text' in locals() else "")



if __name__ == "__main__":
    analyze_first_valid_entry()
    print("\nAnalysis completed!")