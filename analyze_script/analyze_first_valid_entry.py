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
from scipy import stats
from scipy.stats import shapiro, f_oneway, friedmanchisquare, wilcoxon, ttest_rel
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import scikit_posthocs as sp
from config import THEME_COLORS
from analyze_utils import AnalysisConfig, PathManager, DataLoader, Visualizer, CSVExporter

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
                total_time = df['PanelDuration'].iloc[last_type_idx] - df['PanelDuration'].iloc[first_type_idx]
                total_path = calculate_path_length(df, first_type_idx, last_type_idx)
                results.append({
                    'slider_type': slider_type,
                    'before_time': total_time,
                    'before_path': total_path,
                    'after_time': 0.0,
                    'after_path': 0.0,
                    'first_valid_idx': None
                })
                continue

            # 如果该SliderType第一行就已经在有效区间内
            if first_valid_idx == first_type_idx:
                # 所有时间和路径都算在"after"部分
                total_time = df['PanelDuration'].iloc[last_type_idx] - df['PanelDuration'].iloc[first_type_idx]
                total_path = calculate_path_length(df, first_type_idx, last_type_idx)
                results.append({
                    'slider_type': slider_type,
                    'before_time': 0.0,
                    'before_path': 0.0,
                    'after_time': total_time,
                    'after_path': total_path,
                    'first_valid_idx': first_type_idx
                })
                continue

            # 正常情况：计算before和after
            # Before: 从该SliderType第一次出现到第一次进入有效区间
            before_time = df['PanelDuration'].iloc[first_valid_idx] - df['PanelDuration'].iloc[first_type_idx]
            before_path = calculate_path_length(df, first_type_idx, first_valid_idx)

            # After: 从第一次进入有效区间到该SliderType最后一次出现
            after_time = df['PanelDuration'].iloc[last_type_idx] - df['PanelDuration'].iloc[first_valid_idx]
            after_path = calculate_path_length(df, first_valid_idx, last_type_idx)

            results.append({
                'slider_type': slider_type,
                'before_time': before_time,
                'before_path': before_path,
                'after_time': after_time,
                'after_path': after_path,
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
        tuple: (data_by_condition, data_by_task, detailed_data)
    """
    data_root = AnalysisConfig.DATA_ROOT

    # 自动检测所有P开头的参与者文件夹
    participant_folders = DataLoader.get_participant_folders()

    if not participant_folders:
        print("Error: No participant folders (P01, P02, etc.) found in data directory")
        return None, None, None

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

    return data_by_condition, data_by_task, detailed_data


def plot_horizontal_bars(data_by_condition, data_by_task, output_dir, timestamp):
    """
    绘制水平柱状图

    2x2布局：
    - 左上：Condition的Time
    - 右上：Condition的Path
    - 左下：Task的Time
    - 右下：Task的Path

    每根柱子分为两部分：左边是before（实心），右边是after（斜纹）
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

        # Before部分（浅色）
        ax1.barh(y_pos, stats['before_time'], bar_height,
                color=color, alpha=0.5, edgecolor='black', linewidth=1.5)
        # After部分（深色）
        ax1.barh(y_pos, stats['after_time'], bar_height,
                left=stats['before_time'],
                color=color, alpha=1.0, edgecolor='black', linewidth=1.5)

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

        # Before部分（浅色）
        ax2.barh(y_pos, stats['before_path'], bar_height,
                color=color, alpha=0.5, edgecolor='black', linewidth=1.5)
        # After部分（深色）
        ax2.barh(y_pos, stats['after_path'], bar_height,
                left=stats['before_path'],
                color=color, alpha=1.0, edgecolor='black', linewidth=1.5)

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


def check_normality(data_dict, alpha=0.05):
    """
    检查各组数据的正态性

    Args:
        data_dict: {组名: [数据列表], ...}
        alpha: 显著性水平

    Returns:
        dict: {组名: {'statistic': 统计量, 'p_value': p值, 'is_normal': bool}, ...}
        bool: 是否所有组都满足正态性
    """
    results = {}
    all_normal = True

    for group_name, data in data_dict.items():
        if len(data) < 3:
            results[group_name] = {'statistic': None, 'p_value': None, 'is_normal': False}
            all_normal = False
            continue

        stat, p_value = shapiro(data)
        is_normal = p_value > alpha
        results[group_name] = {
            'statistic': stat,
            'p_value': p_value,
            'is_normal': is_normal
        }
        if not is_normal:
            all_normal = False

    return results, all_normal


def perform_anova_with_posthoc(data_dict, alpha=0.05):
    """
    执行单因素ANOVA检验和Tukey HSD事后检验

    Args:
        data_dict: {组名: [数据列表], ...}
        alpha: 显著性水平

    Returns:
        dict: {
            'anova': {'statistic': F值, 'p_value': p值},
            'posthoc': DataFrame with pairwise comparisons
        }
    """
    # 准备数据用于ANOVA
    groups = list(data_dict.keys())
    data_arrays = [data_dict[g] for g in groups]

    # 执行单因素ANOVA
    f_stat, p_value = f_oneway(*data_arrays)

    # 准备数据用于事后检验
    all_data = []
    all_groups = []
    for group_name, data in data_dict.items():
        all_data.extend(data)
        all_groups.extend([group_name] * len(data))

    # 执行Tukey HSD事后检验
    posthoc_result = pairwise_tukeyhsd(all_data, all_groups, alpha=alpha)

    # 转换事后检验结果为DataFrame
    posthoc_df = pd.DataFrame(data=posthoc_result.summary().data[1:],
                             columns=posthoc_result.summary().data[0])

    return {
        'anova': {'statistic': f_stat, 'p_value': p_value},
        'posthoc': posthoc_df
    }


def perform_friedman_with_posthoc(data_dict, alpha=0.05):
    """
    执行Friedman检验和Nemenyi事后检验

    Args:
        data_dict: {组名: [数据列表], ...}
        alpha: 显著性水平

    Returns:
        dict: {
            'friedman': {'statistic': 卡方值, 'p_value': p值},
            'posthoc': DataFrame with pairwise comparisons
        }
    """
    # 准备数据用于Friedman检验
    groups = list(data_dict.keys())
    data_arrays = [data_dict[g] for g in groups]

    # 执行Friedman检验
    stat, p_value = friedmanchisquare(*data_arrays)

    # 准备数据用于事后检验 (需要转换为DataFrame格式)
    # Nemenyi事后检验需要wide format的DataFrame
    max_len = max(len(arr) for arr in data_arrays)

    # 创建DataFrame,不足的用NaN填充
    df_dict = {}
    for i, group_name in enumerate(groups):
        data = list(data_arrays[i])
        # 填充到相同长度
        data.extend([np.nan] * (max_len - len(data)))
        df_dict[group_name] = data

    df_wide = pd.DataFrame(df_dict)

    # 执行Nemenyi事后检验
    posthoc_result = sp.posthoc_nemenyi_friedman(df_wide)

    return {
        'friedman': {'statistic': stat, 'p_value': p_value},
        'posthoc': posthoc_result
    }


def analyze_conditions_total(data_by_condition, alpha=0.05):
    """
    分析C1/C2/C3的总time和总path

    Args:
        data_by_condition: {Condition: [(before_time, before_path, after_time, after_path), ...], ...}
        alpha: 显著性水平

    Returns:
        dict: {
            'total_time': {...},
            'total_path': {...}
        }
    """
    results = {}
    conditions = ['C1', 'C2', 'C3']
    comparisons = [('C1', 'C2'), ('C1', 'C3'), ('C2', 'C3')]
    bonferroni_alpha = alpha / len(comparisons)

    # 分析总time
    total_time_data = {}
    for condition in conditions:
        data_list = data_by_condition[condition]
        # 总time = before_time + after_time
        total_time_data[condition] = [d[0] + d[2] for d in data_list]

    # 正态性检验
    normality_time, all_normal_time = check_normality(total_time_data, alpha)

    # Friedman检验
    data_arrays_time = [total_time_data[c] for c in conditions]
    friedman_stat_time, friedman_p_time = friedmanchisquare(*data_arrays_time)

    # 两两比较 (Wilcoxon Signed-Rank Test)
    pairwise_time = []
    for cond1, cond2 in comparisons:
        data1 = total_time_data[cond1]
        data2 = total_time_data[cond2]
        stat, p_value = wilcoxon(data1, data2)
        pairwise_time.append({
            'comparison': f'{cond1} vs {cond2}',
            'statistic': stat,
            'p_value': p_value,
            'significant': p_value < bonferroni_alpha
        })

    results['total_time'] = {
        'normality': normality_time,
        'friedman': {
            'statistic': friedman_stat_time,
            'p_value': friedman_p_time
        },
        'pairwise': pairwise_time,
        'bonferroni_alpha': bonferroni_alpha
    }

    # 分析总path
    total_path_data = {}
    for condition in conditions:
        data_list = data_by_condition[condition]
        # 总path = before_path + after_path
        total_path_data[condition] = [d[1] + d[3] for d in data_list]

    # 正态性检验
    normality_path, all_normal_path = check_normality(total_path_data, alpha)

    # Friedman检验
    data_arrays_path = [total_path_data[c] for c in conditions]
    friedman_stat_path, friedman_p_path = friedmanchisquare(*data_arrays_path)

    # 两两比较 (Wilcoxon Signed-Rank Test)
    pairwise_path = []
    for cond1, cond2 in comparisons:
        data1 = total_path_data[cond1]
        data2 = total_path_data[cond2]
        stat, p_value = wilcoxon(data1, data2)
        pairwise_path.append({
            'comparison': f'{cond1} vs {cond2}',
            'statistic': stat,
            'p_value': p_value,
            'significant': p_value < bonferroni_alpha
        })

    results['total_path'] = {
        'normality': normality_path,
        'friedman': {
            'statistic': friedman_stat_path,
            'p_value': friedman_p_path
        },
        'pairwise': pairwise_path,
        'bonferroni_alpha': bonferroni_alpha
    }

    return results


def analyze_before_after_paired(data_by_condition, alpha=0.05):
    """
    分析before和after的time和path (配对检验，按条件两两比较)
    先做Friedman检验，再进行Bonferroni校正的两两比较

    Args:
        data_by_condition: {Condition: [(before_time, before_path, after_time, after_path), ...], ...}
        alpha: 显著性水平

    Returns:
        dict: {
            'before_time': {friedman, descriptive_stats, pairwise_tests},
            'after_time': {friedman, descriptive_stats, pairwise_tests},
            'before_path': {friedman, descriptive_stats, pairwise_tests},
            'after_path': {friedman, descriptive_stats, pairwise_tests}
        }
    """
    results = {}
    conditions = ['C1', 'C2', 'C3']
    comparisons = [('C1', 'C2'), ('C1', 'C3'), ('C2', 'C3')]
    bonferroni_alpha = alpha / len(comparisons)  # Bonferroni校正

    # 分析before_time
    before_time_data = {}
    for condition in conditions:
        data_list = data_by_condition[condition]
        before_time_data[condition] = [d[0] for d in data_list]

    # Friedman检验
    data_arrays_before_time = [before_time_data[c] for c in conditions]
    friedman_stat_bt, friedman_p_bt = friedmanchisquare(*data_arrays_before_time)

    # 描述性统计
    before_time_desc = {}
    for condition in conditions:
        data = before_time_data[condition]
        before_time_desc[condition] = {
            'n': len(data),
            'mean': np.mean(data),
            'std': np.std(data, ddof=1),
            'median': np.median(data),
            'min': np.min(data),
            'max': np.max(data)
        }

    # 两两比较
    before_time_pairwise = []
    for cond1, cond2 in comparisons:
        data1 = before_time_data[cond1]
        data2 = before_time_data[cond2]
        stat, p_value = wilcoxon(data1, data2)
        before_time_pairwise.append({
            'comparison': f'{cond1} vs {cond2}',
            'statistic': stat,
            'p_value': p_value,
            'significant': p_value < bonferroni_alpha
        })

    results['before_time'] = {
        'friedman': {
            'statistic': friedman_stat_bt,
            'p_value': friedman_p_bt
        },
        'descriptive': before_time_desc,
        'pairwise': before_time_pairwise,
        'bonferroni_alpha': bonferroni_alpha
    }

    # 分析after_time
    after_time_data = {}
    for condition in conditions:
        data_list = data_by_condition[condition]
        after_time_data[condition] = [d[2] for d in data_list]

    # Friedman检验
    data_arrays_after_time = [after_time_data[c] for c in conditions]
    friedman_stat_at, friedman_p_at = friedmanchisquare(*data_arrays_after_time)

    # 描述性统计
    after_time_desc = {}
    for condition in conditions:
        data = after_time_data[condition]
        after_time_desc[condition] = {
            'n': len(data),
            'mean': np.mean(data),
            'std': np.std(data, ddof=1),
            'median': np.median(data),
            'min': np.min(data),
            'max': np.max(data)
        }

    # 两两比较
    after_time_pairwise = []
    for cond1, cond2 in comparisons:
        data1 = after_time_data[cond1]
        data2 = after_time_data[cond2]
        stat, p_value = wilcoxon(data1, data2)
        after_time_pairwise.append({
            'comparison': f'{cond1} vs {cond2}',
            'statistic': stat,
            'p_value': p_value,
            'significant': p_value < bonferroni_alpha
        })

    results['after_time'] = {
        'friedman': {
            'statistic': friedman_stat_at,
            'p_value': friedman_p_at
        },
        'descriptive': after_time_desc,
        'pairwise': after_time_pairwise,
        'bonferroni_alpha': bonferroni_alpha
    }

    # 分析before_path
    before_path_data = {}
    for condition in conditions:
        data_list = data_by_condition[condition]
        before_path_data[condition] = [d[1] for d in data_list]

    # Friedman检验
    data_arrays_before_path = [before_path_data[c] for c in conditions]
    friedman_stat_bp, friedman_p_bp = friedmanchisquare(*data_arrays_before_path)

    # 描述性统计
    before_path_desc = {}
    for condition in conditions:
        data = before_path_data[condition]
        before_path_desc[condition] = {
            'n': len(data),
            'mean': np.mean(data),
            'std': np.std(data, ddof=1),
            'median': np.median(data),
            'min': np.min(data),
            'max': np.max(data)
        }

    # 两两比较
    before_path_pairwise = []
    for cond1, cond2 in comparisons:
        data1 = before_path_data[cond1]
        data2 = before_path_data[cond2]
        stat, p_value = wilcoxon(data1, data2)
        before_path_pairwise.append({
            'comparison': f'{cond1} vs {cond2}',
            'statistic': stat,
            'p_value': p_value,
            'significant': p_value < bonferroni_alpha
        })

    results['before_path'] = {
        'friedman': {
            'statistic': friedman_stat_bp,
            'p_value': friedman_p_bp
        },
        'descriptive': before_path_desc,
        'pairwise': before_path_pairwise,
        'bonferroni_alpha': bonferroni_alpha
    }

    # 分析after_path
    after_path_data = {}
    for condition in conditions:
        data_list = data_by_condition[condition]
        after_path_data[condition] = [d[3] for d in data_list]

    # Friedman检验
    data_arrays_after_path = [after_path_data[c] for c in conditions]
    friedman_stat_ap, friedman_p_ap = friedmanchisquare(*data_arrays_after_path)

    # 描述性统计
    after_path_desc = {}
    for condition in conditions:
        data = after_path_data[condition]
        after_path_desc[condition] = {
            'n': len(data),
            'mean': np.mean(data),
            'std': np.std(data, ddof=1),
            'median': np.median(data),
            'min': np.min(data),
            'max': np.max(data)
        }

    # 两两比较
    after_path_pairwise = []
    for cond1, cond2 in comparisons:
        data1 = after_path_data[cond1]
        data2 = after_path_data[cond2]
        stat, p_value = wilcoxon(data1, data2)
        after_path_pairwise.append({
            'comparison': f'{cond1} vs {cond2}',
            'statistic': stat,
            'p_value': p_value,
            'significant': p_value < bonferroni_alpha
        })

    results['after_path'] = {
        'friedman': {
            'statistic': friedman_stat_ap,
            'p_value': friedman_p_ap
        },
        'descriptive': after_path_desc,
        'pairwise': after_path_pairwise,
        'bonferroni_alpha': bonferroni_alpha
    }

    return results


def save_statistical_results(conditions_results, before_after_results, output_dir, timestamp):
    """
    保存统计分析结果到CSV和TXT文件

    Args:
        conditions_results: analyze_conditions_total的返回结果
        before_after_results: analyze_before_after_paired的返回结果
        output_dir: 输出目录
        timestamp: 时间戳
    """
    # 构建文件路径
    csv_path = os.path.join(output_dir, f"statistical_analysis_{timestamp}.csv")
    txt_path = os.path.join(output_dir, f"statistical_analysis_{timestamp}.txt")

    # ===== 生成CSV文件 =====
    csv_rows = []

    # 1. C1/C2/C3总time的分析
    total_time_result = conditions_results['total_time']
    csv_rows.append(['分析项', 'C1/C2/C3 总Time (Before+After)'])

    # 正态性检验
    csv_rows.append(['', ''])
    csv_rows.append(['正态性检验 (Shapiro-Wilk)', ''])
    for condition, norm_result in total_time_result['normality'].items():
        csv_rows.append([f'{condition}', f"W={norm_result['statistic']:.4f}, p={norm_result['p_value']:.4f}, 正态={norm_result['is_normal']}"])

    # Friedman检验
    csv_rows.append(['', ''])
    csv_rows.append(['Friedman检验结果', f"χ²={total_time_result['friedman']['statistic']:.4f}, p={total_time_result['friedman']['p_value']:.6f}"])

    # 两两比较
    csv_rows.append(['', ''])
    csv_rows.append(['事后检验 (Wilcoxon Signed-Rank Test, Bonferroni校正)', ''])
    csv_rows.append(['Bonferroni校正后α', f"{total_time_result['bonferroni_alpha']:.4f}"])
    for pw in total_time_result['pairwise']:
        sig_text = '显著*' if pw['significant'] else '不显著'
        csv_rows.append([pw['comparison'], f"统计量={pw['statistic']:.4f}, p={pw['p_value']:.6f}, {sig_text}"])

    csv_rows.append(['', ''])
    csv_rows.append(['', ''])

    # 2. C1/C2/C3总path的分析
    total_path_result = conditions_results['total_path']
    csv_rows.append(['分析项', 'C1/C2/C3 总Path (Before+After)'])

    # 正态性检验
    csv_rows.append(['', ''])
    csv_rows.append(['正态性检验 (Shapiro-Wilk)', ''])
    for condition, norm_result in total_path_result['normality'].items():
        csv_rows.append([f'{condition}', f"W={norm_result['statistic']:.4f}, p={norm_result['p_value']:.4f}, 正态={norm_result['is_normal']}"])

    # Friedman检验
    csv_rows.append(['', ''])
    csv_rows.append(['Friedman检验结果', f"χ²={total_path_result['friedman']['statistic']:.4f}, p={total_path_result['friedman']['p_value']:.6f}"])

    # 两两比较
    csv_rows.append(['', ''])
    csv_rows.append(['事后检验 (Wilcoxon Signed-Rank Test, Bonferroni校正)', ''])
    csv_rows.append(['Bonferroni校正后α', f"{total_path_result['bonferroni_alpha']:.4f}"])
    for pw in total_path_result['pairwise']:
        sig_text = '显著*' if pw['significant'] else '不显著'
        csv_rows.append([pw['comparison'], f"统计量={pw['statistic']:.4f}, p={pw['p_value']:.6f}, {sig_text}"])

    csv_rows.append(['', ''])
    csv_rows.append(['', ''])

    # 3. Before Time 两两比较
    before_time_result = before_after_results['before_time']
    csv_rows.append(['分析项', 'Before Time 条件间比较'])

    # Friedman检验
    csv_rows.append(['', ''])
    csv_rows.append(['Friedman检验结果', f"χ²={before_time_result['friedman']['statistic']:.4f}, p={before_time_result['friedman']['p_value']:.6f}"])

    csv_rows.append(['', ''])
    csv_rows.append(['描述性统计', ''])
    for condition, desc in before_time_result['descriptive'].items():
        csv_rows.append([condition, f"Mean={desc['mean']:.4f}, SD={desc['std']:.4f}, Median={desc['median']:.4f}"])

    # 两两比较
    csv_rows.append(['', ''])
    csv_rows.append(['事后检验 (Wilcoxon Signed-Rank Test, Bonferroni校正)', ''])
    csv_rows.append(['Bonferroni校正后α', f"{before_time_result['bonferroni_alpha']:.4f}"])
    for pw in before_time_result['pairwise']:
        sig_text = '显著*' if pw['significant'] else '不显著'
        csv_rows.append([pw['comparison'], f"统计量={pw['statistic']:.4f}, p={pw['p_value']:.6f}, {sig_text}"])

    csv_rows.append(['', ''])
    csv_rows.append(['', ''])

    # 4. After Time 两两比较
    after_time_result = before_after_results['after_time']
    csv_rows.append(['分析项', 'After Time 条件间比较'])

    # Friedman检验
    csv_rows.append(['', ''])
    csv_rows.append(['Friedman检验结果', f"χ²={after_time_result['friedman']['statistic']:.4f}, p={after_time_result['friedman']['p_value']:.6f}"])

    csv_rows.append(['', ''])
    csv_rows.append(['描述性统计', ''])
    for condition, desc in after_time_result['descriptive'].items():
        csv_rows.append([condition, f"Mean={desc['mean']:.4f}, SD={desc['std']:.4f}, Median={desc['median']:.4f}"])

    # 两两比较
    csv_rows.append(['', ''])
    csv_rows.append(['事后检验 (Wilcoxon Signed-Rank Test, Bonferroni校正)', ''])
    csv_rows.append(['Bonferroni校正后α', f"{after_time_result['bonferroni_alpha']:.4f}"])
    for pw in after_time_result['pairwise']:
        sig_text = '显著*' if pw['significant'] else '不显著'
        csv_rows.append([pw['comparison'], f"统计量={pw['statistic']:.4f}, p={pw['p_value']:.6f}, {sig_text}"])

    csv_rows.append(['', ''])
    csv_rows.append(['', ''])

    # 5. Before Path 两两比较
    before_path_result = before_after_results['before_path']
    csv_rows.append(['分析项', 'Before Path 条件间比较'])

    # Friedman检验
    csv_rows.append(['', ''])
    csv_rows.append(['Friedman检验结果', f"χ²={before_path_result['friedman']['statistic']:.4f}, p={before_path_result['friedman']['p_value']:.6f}"])

    csv_rows.append(['', ''])
    csv_rows.append(['描述性统计', ''])
    for condition, desc in before_path_result['descriptive'].items():
        csv_rows.append([condition, f"Mean={desc['mean']:.4f}, SD={desc['std']:.4f}, Median={desc['median']:.4f}"])

    # 两两比较
    csv_rows.append(['', ''])
    csv_rows.append(['事后检验 (Wilcoxon Signed-Rank Test, Bonferroni校正)', ''])
    csv_rows.append(['Bonferroni校正后α', f"{before_path_result['bonferroni_alpha']:.4f}"])
    for pw in before_path_result['pairwise']:
        sig_text = '显著*' if pw['significant'] else '不显著'
        csv_rows.append([pw['comparison'], f"统计量={pw['statistic']:.4f}, p={pw['p_value']:.6f}, {sig_text}"])

    csv_rows.append(['', ''])
    csv_rows.append(['', ''])

    # 6. After Path 两两比较
    after_path_result = before_after_results['after_path']
    csv_rows.append(['分析项', 'After Path 条件间比较'])

    # Friedman检验
    csv_rows.append(['', ''])
    csv_rows.append(['Friedman检验结果', f"χ²={after_path_result['friedman']['statistic']:.4f}, p={after_path_result['friedman']['p_value']:.6f}"])

    csv_rows.append(['', ''])
    csv_rows.append(['描述性统计', ''])
    for condition, desc in after_path_result['descriptive'].items():
        csv_rows.append([condition, f"Mean={desc['mean']:.4f}, SD={desc['std']:.4f}, Median={desc['median']:.4f}"])

    # 两两比较
    csv_rows.append(['', ''])
    csv_rows.append(['事后检验 (Wilcoxon Signed-Rank Test, Bonferroni校正)', ''])
    csv_rows.append(['Bonferroni校正后α', f"{after_path_result['bonferroni_alpha']:.4f}"])
    for pw in after_path_result['pairwise']:
        sig_text = '显著*' if pw['significant'] else '不显著'
        csv_rows.append([pw['comparison'], f"统计量={pw['statistic']:.4f}, p={pw['p_value']:.6f}, {sig_text}"])

    # 保存CSV
    csv_df = pd.DataFrame(csv_rows)
    csv_df.to_csv(csv_path, index=False, header=False, encoding='utf-8-sig')
    print(f"  Statistical results saved to: {csv_path}")

    # ===== 生成TXT文件 =====
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("First Valid Entry 分析结果（含统计检验）\n")
        f.write("=" * 80 + "\n")
        f.write(f"分析时间: {timestamp}\n")
        f.write("分析内容: 第一次进入有效区间前后的时间和路径长度\n")
        f.write("\n")

        # 一、C1/C2/C3总time和总path的显著性检验
        f.write("=" * 80 + "\n")
        f.write("一、C1/C2/C3 总Time和总Path的显著性检验\n")
        f.write("=" * 80 + "\n\n")

        # 1. C1/C2/C3总time的分析
        f.write("-" * 80 + "\n")
        f.write("1. C1/C2/C3 总Time (Before + After)\n")
        f.write("-" * 80 + "\n\n")

        f.write("正态性检验 (Shapiro-Wilk Test):\n\n")
        for condition, norm_result in total_time_result['normality'].items():
            normal_text = "通过正态性检验 (p > 0.05)" if norm_result['is_normal'] else "不满足正态性 (p ≤ 0.05)"
            f.write(f"{condition}:\n")
            f.write(f"  W统计量 = {norm_result['statistic']:.4f}\n")
            f.write(f"  p值 = {norm_result['p_value']:.6f}\n")
            f.write(f"  结论: {normal_text}\n\n")

        f.write("主效应检验: Friedman 检验 (非参数)\n\n")
        f.write(f"χ²统计量 = {total_time_result['friedman']['statistic']:.4f}\n")
        f.write(f"p值 = {total_time_result['friedman']['p_value']:.6f}\n")
        sig_text = "模式间存在显著差异 (p < 0.05)" if total_time_result['friedman']['p_value'] < 0.05 else "模式间无显著差异 (p ≥ 0.05)"
        f.write(f"结论: {sig_text}\n\n")

        f.write(f"事后检验: Wilcoxon Signed-Rank Test (Bonferroni 校正)\n\n")
        f.write(f"Bonferroni校正后的显著性水平: α = 0.05 / 3 = {total_time_result['bonferroni_alpha']:.4f}\n\n")
        for pw in total_time_result['pairwise']:
            sig_text = f"显著差异 (p < {total_time_result['bonferroni_alpha']:.4f})" if pw['significant'] else f"无显著差异 (p ≥ {total_time_result['bonferroni_alpha']:.4f})"
            f.write(f"{pw['comparison']}:\n")
            f.write(f"  统计量 = {pw['statistic']:.4f}\n")
            f.write(f"  p值 = {pw['p_value']:.6f}\n")
            f.write(f"  结论: {sig_text}\n\n")

        # 2. C1/C2/C3总path的分析
        f.write("-" * 80 + "\n")
        f.write("2. C1/C2/C3 总Path (Before + After)\n")
        f.write("-" * 80 + "\n\n")

        f.write("正态性检验 (Shapiro-Wilk Test):\n\n")
        for condition, norm_result in total_path_result['normality'].items():
            normal_text = "通过正态性检验 (p > 0.05)" if norm_result['is_normal'] else "不满足正态性 (p ≤ 0.05)"
            f.write(f"{condition}:\n")
            f.write(f"  W统计量 = {norm_result['statistic']:.4f}\n")
            f.write(f"  p值 = {norm_result['p_value']:.6f}\n")
            f.write(f"  结论: {normal_text}\n\n")

        f.write("主效应检验: Friedman 检验 (非参数)\n\n")
        f.write(f"χ²统计量 = {total_path_result['friedman']['statistic']:.4f}\n")
        f.write(f"p值 = {total_path_result['friedman']['p_value']:.6f}\n")
        sig_text = "模式间存在显著差异 (p < 0.05)" if total_path_result['friedman']['p_value'] < 0.05 else "模式间无显著差异 (p ≥ 0.05)"
        f.write(f"结论: {sig_text}\n\n")

        f.write(f"事后检验: Wilcoxon Signed-Rank Test (Bonferroni 校正)\n\n")
        f.write(f"Bonferroni校正后的显著性水平: α = 0.05 / 3 = {total_path_result['bonferroni_alpha']:.4f}\n\n")
        for pw in total_path_result['pairwise']:
            sig_text = f"显著差异 (p < {total_path_result['bonferroni_alpha']:.4f})" if pw['significant'] else f"无显著差异 (p ≥ {total_path_result['bonferroni_alpha']:.4f})"
            f.write(f"{pw['comparison']}:\n")
            f.write(f"  统计量 = {pw['statistic']:.4f}\n")
            f.write(f"  p值 = {pw['p_value']:.6f}\n")
            f.write(f"  结论: {sig_text}\n\n")

        # 二、Before和After的Time和Path条件间比较
        f.write("=" * 80 + "\n")
        f.write("二、Before和After的Time和Path条件间比较\n")
        f.write("=" * 80 + "\n\n")

        # 3. Before Time
        f.write("-" * 80 + "\n")
        f.write("1. Before Time 条件间比较\n")
        f.write("-" * 80 + "\n\n")

        f.write("描述性统计:\n\n")
        for condition, desc in before_time_result['descriptive'].items():
            f.write(f"{condition}:\n")
            f.write(f"  样本量: {desc['n']}\n")
            f.write(f"  平均值: {desc['mean']:.4f}\n")
            f.write(f"  标准差: {desc['std']:.4f}\n")
            f.write(f"  中位数: {desc['median']:.4f}\n")
            f.write(f"  范围: [{desc['min']:.4f}, {desc['max']:.4f}]\n\n")

        f.write("主效应检验: Friedman 检验 (非参数)\n\n")
        f.write(f"χ²统计量 = {before_time_result['friedman']['statistic']:.4f}\n")
        f.write(f"p值 = {before_time_result['friedman']['p_value']:.6f}\n")
        sig_text = "模式间存在显著差异 (p < 0.05)" if before_time_result['friedman']['p_value'] < 0.05 else "模式间无显著差异 (p ≥ 0.05)"
        f.write(f"结论: {sig_text}\n\n")

        f.write(f"事后检验: Wilcoxon Signed-Rank Test (Bonferroni 校正)\n\n")
        f.write(f"Bonferroni校正后的显著性水平: α = 0.05 / 3 = {before_time_result['bonferroni_alpha']:.4f}\n\n")
        for pw in before_time_result['pairwise']:
            sig_text = f"显著差异 (p < {before_time_result['bonferroni_alpha']:.4f})" if pw['significant'] else f"无显著差异 (p ≥ {before_time_result['bonferroni_alpha']:.4f})"
            f.write(f"{pw['comparison']}:\n")
            f.write(f"  统计量 = {pw['statistic']:.4f}\n")
            f.write(f"  p值 = {pw['p_value']:.6f}\n")
            f.write(f"  结论: {sig_text}\n\n")

        # 4. After Time
        f.write("-" * 80 + "\n")
        f.write("2. After Time 条件间比较\n")
        f.write("-" * 80 + "\n\n")

        f.write("描述性统计:\n\n")
        for condition, desc in after_time_result['descriptive'].items():
            f.write(f"{condition}:\n")
            f.write(f"  样本量: {desc['n']}\n")
            f.write(f"  平均值: {desc['mean']:.4f}\n")
            f.write(f"  标准差: {desc['std']:.4f}\n")
            f.write(f"  中位数: {desc['median']:.4f}\n")
            f.write(f"  范围: [{desc['min']:.4f}, {desc['max']:.4f}]\n\n")

        f.write("主效应检验: Friedman 检验 (非参数)\n\n")
        f.write(f"χ²统计量 = {after_time_result['friedman']['statistic']:.4f}\n")
        f.write(f"p值 = {after_time_result['friedman']['p_value']:.6f}\n")
        sig_text = "模式间存在显著差异 (p < 0.05)" if after_time_result['friedman']['p_value'] < 0.05 else "模式间无显著差异 (p ≥ 0.05)"
        f.write(f"结论: {sig_text}\n\n")

        f.write(f"事后检验: Wilcoxon Signed-Rank Test (Bonferroni 校正)\n\n")
        f.write(f"Bonferroni校正后的显著性水平: α = 0.05 / 3 = {after_time_result['bonferroni_alpha']:.4f}\n\n")
        for pw in after_time_result['pairwise']:
            sig_text = f"显著差异 (p < {after_time_result['bonferroni_alpha']:.4f})" if pw['significant'] else f"无显著差异 (p ≥ {after_time_result['bonferroni_alpha']:.4f})"
            f.write(f"{pw['comparison']}:\n")
            f.write(f"  统计量 = {pw['statistic']:.4f}\n")
            f.write(f"  p值 = {pw['p_value']:.6f}\n")
            f.write(f"  结论: {sig_text}\n\n")

        # 5. Before Path
        f.write("-" * 80 + "\n")
        f.write("3. Before Path 条件间比较\n")
        f.write("-" * 80 + "\n\n")

        f.write("描述性统计:\n\n")
        for condition, desc in before_path_result['descriptive'].items():
            f.write(f"{condition}:\n")
            f.write(f"  样本量: {desc['n']}\n")
            f.write(f"  平均值: {desc['mean']:.4f}\n")
            f.write(f"  标准差: {desc['std']:.4f}\n")
            f.write(f"  中位数: {desc['median']:.4f}\n")
            f.write(f"  范围: [{desc['min']:.4f}, {desc['max']:.4f}]\n\n")

        f.write("主效应检验: Friedman 检验 (非参数)\n\n")
        f.write(f"χ²统计量 = {before_path_result['friedman']['statistic']:.4f}\n")
        f.write(f"p值 = {before_path_result['friedman']['p_value']:.6f}\n")
        sig_text = "模式间存在显著差异 (p < 0.05)" if before_path_result['friedman']['p_value'] < 0.05 else "模式间无显著差异 (p ≥ 0.05)"
        f.write(f"结论: {sig_text}\n\n")

        f.write(f"事后检验: Wilcoxon Signed-Rank Test (Bonferroni 校正)\n\n")
        f.write(f"Bonferroni校正后的显著性水平: α = 0.05 / 3 = {before_path_result['bonferroni_alpha']:.4f}\n\n")
        for pw in before_path_result['pairwise']:
            sig_text = f"显著差异 (p < {before_path_result['bonferroni_alpha']:.4f})" if pw['significant'] else f"无显著差异 (p ≥ {before_path_result['bonferroni_alpha']:.4f})"
            f.write(f"{pw['comparison']}:\n")
            f.write(f"  统计量 = {pw['statistic']:.4f}\n")
            f.write(f"  p值 = {pw['p_value']:.6f}\n")
            f.write(f"  结论: {sig_text}\n\n")

        # 6. After Path
        f.write("-" * 80 + "\n")
        f.write("4. After Path 条件间比较\n")
        f.write("-" * 80 + "\n\n")

        f.write("描述性统计:\n\n")
        for condition, desc in after_path_result['descriptive'].items():
            f.write(f"{condition}:\n")
            f.write(f"  样本量: {desc['n']}\n")
            f.write(f"  平均值: {desc['mean']:.4f}\n")
            f.write(f"  标准差: {desc['std']:.4f}\n")
            f.write(f"  中位数: {desc['median']:.4f}\n")
            f.write(f"  范围: [{desc['min']:.4f}, {desc['max']:.4f}]\n\n")

        f.write("主效应检验: Friedman 检验 (非参数)\n\n")
        f.write(f"χ²统计量 = {after_path_result['friedman']['statistic']:.4f}\n")
        f.write(f"p值 = {after_path_result['friedman']['p_value']:.6f}\n")
        sig_text = "模式间存在显著差异 (p < 0.05)" if after_path_result['friedman']['p_value'] < 0.05 else "模式间无显著差异 (p ≥ 0.05)"
        f.write(f"结论: {sig_text}\n\n")

        f.write(f"事后检验: Wilcoxon Signed-Rank Test (Bonferroni 校正)\n\n")
        f.write(f"Bonferroni校正后的显著性水平: α = 0.05 / 3 = {after_path_result['bonferroni_alpha']:.4f}\n\n")
        for pw in after_path_result['pairwise']:
            sig_text = f"显著差异 (p < {after_path_result['bonferroni_alpha']:.4f})" if pw['significant'] else f"无显著差异 (p ≥ {after_path_result['bonferroni_alpha']:.4f})"
            f.write(f"{pw['comparison']}:\n")
            f.write(f"  统计量 = {pw['statistic']:.4f}\n")
            f.write(f"  p值 = {pw['p_value']:.6f}\n")
            f.write(f"  结论: {sig_text}\n\n")

        # 说明
        f.write("=" * 80 + "\n")
        f.write("三、分析说明\n")
        f.write("=" * 80 + "\n\n")
        f.write("说明：\n")
        f.write("  - Time单位：秒，Path单位：滑条单位\n")
        f.write("  - 本分析使用被试内设计（每个被试经历所有模式）\n")
        f.write("  - 正态性检验：Shapiro-Wilk Test (α = 0.05)\n")
        f.write("  - 主效应检验：Friedman检验 (非参数检验)\n")
        f.write("  - 事后检验：Wilcoxon Signed-Rank Test + Bonferroni校正\n")
        f.write("  - Bonferroni校正：α = 0.05 / 3 = 0.0167\n")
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
    data_by_condition, data_by_task, detailed_data = load_data()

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

    # 绘制图表
    print("\nGenerating visualization chart...")
    plot_horizontal_bars(data_by_condition, data_by_task, output_dir, timestamp)

    # 执行统计分析
    print("\nPerforming statistical analysis...")
    print("  Analyzing C1/C2/C3 total time and path...")
    conditions_results = analyze_conditions_total(data_by_condition, alpha=0.05)

    print("  Analyzing before/after time and path...")
    before_after_results = analyze_before_after_paired(data_by_condition, alpha=0.05)

    # 保存统计分析结果
    print("\nSaving statistical analysis results...")
    save_statistical_results(conditions_results, before_after_results, output_dir, timestamp)


if __name__ == "__main__":
    analyze_first_valid_entry()
    print("\nAnalysis completed!")
