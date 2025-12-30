#!/usr/bin/env python3
"""
分析Slider调节路径长度的脚本
计算总路径、有效调节路径和无效调节路径的长度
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


def calculate_path_lengths(df):
    """
    计算路径长度：总路径、有效路径、无效路径

    Args:
        df: CSV数据的DataFrame

    Returns:
        tuple: (total_path, effective_path, ineffective_path)
    """
    total_path = 0.0
    effective_path = 0.0
    ineffective_path = 0.0

    for i in range(1, len(df)):
        # 当前行和上一行的SliderValue
        current_value = df['SliderValue'].iloc[i]
        previous_value = df['SliderValue'].iloc[i-1]

        # 移动距离（绝对值）
        movement = abs(current_value - previous_value)
        total_path += movement

        # 目标值和范围
        optimal_value = df['OptimalValue'].iloc[i]
        range_value = df['RangeValue'].iloc[i]

        # 计算上一行和当前行相对于目标的偏差（带符号）
        prev_deviation = previous_value - optimal_value
        curr_deviation = current_value - optimal_value

        # 计算上一行和当前行的绝对偏差
        prev_abs_deviation = abs(prev_deviation)
        curr_abs_deviation = abs(curr_deviation)

        # 判断是否在目标区间内
        prev_in_range = df['IsInRange'].iloc[i-1]
        curr_in_range = df['IsInRange'].iloc[i]

        # 判断是朝向目标还是远离目标
        # 朝向目标：绝对偏差减小
        # 远离目标：绝对偏差增大

        if curr_abs_deviation < prev_abs_deviation:
            # 朝向目标（有效路径）
            # 包括跨入目标区间的情况
            effective_path += movement
        elif curr_abs_deviation > prev_abs_deviation:
            # 远离目标（无效路径）
            # 包括跨出目标区间的情况
            ineffective_path += movement
        else:
            # 绝对偏差不变（在目标区间内平行移动，或者特殊情况）
            # 如果在目标区间内，这种移动算作无效
            if prev_in_range and curr_in_range:
                ineffective_path += movement
            # 如果跨出目标区间，算无效
            elif prev_in_range and not curr_in_range:
                ineffective_path += movement

    return total_path, effective_path, ineffective_path


def load_path_data(data_root):
    """
    加载所有参与者的路径长度数据

    Returns:
        tuple: (path_by_condition, path_by_handler, detailed_data)
               - path_by_condition: {Condition: [(total, effective, ineffective), ...]}
               - path_by_handler: {(Condition, HandlerIndex): [(total, effective, ineffective), ...]}
               - detailed_data: 详细数据列表用于CSV输出
    """
    # 检测所有P开头的参与者文件夹
    all_folders = os.listdir(data_root)
    participant_folders = sorted([f for f in all_folders
                                 if os.path.isdir(os.path.join(data_root, f))
                                 and re.match(r'^P\d+$', f)])

    print(f"Loading path length data...")
    print(f"Found participant folders: {', '.join(participant_folders)}")
    print("=" * 60)

    # 存储数据
    path_by_condition = {'C1': [], 'C2': [], 'C3': []}
    path_by_handler = {}
    detailed_data = []  # 用于CSV输出的详细数据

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

            # 读取CSV文件
            file_path = os.path.join(participant_path, csv_file)
            try:
                df = pd.read_csv(file_path)

                # 检查必要的列
                required_cols = ['SliderValue', 'OptimalValue', 'RangeValue', 'IsInRange']
                if not all(col in df.columns for col in required_cols):
                    print(f"  Warning: Required columns not found in {csv_file}")
                    continue

                # 移除最后一行（最后一行只用于统计 PanelDuration，不是实际调节数据）
                if len(df) > 1:
                    df = df.iloc[:-1].reset_index(drop=True)
                else:
                    print(f"  Warning: {csv_file} has only one row, skipping")
                    continue

                # 计算路径长度
                total_path, effective_path, ineffective_path = calculate_path_lengths(df)

                # 添加到按Condition分组的列表
                path_by_condition[condition].append((total_path, effective_path, ineffective_path))

                # 添加到按(Condition, HandlerIndex)分组的列表
                key = (condition, handler_index)
                if key not in path_by_handler:
                    path_by_handler[key] = []
                path_by_handler[key].append((total_path, effective_path, ineffective_path))

                # 添加到详细数据列表
                detailed_data.append({
                    'Participant': participant,
                    'Condition': condition,
                    'HandlerIndex': handler_index,
                    'File': csv_file,
                    'TotalPath': total_path,
                    'EffectivePath': effective_path,
                    'IneffectivePath': ineffective_path
                })

            except Exception as e:
                print(f"  Error reading {csv_file}: {e}")

    # 打印统计信息
    print("\n" + "=" * 60)
    print("Path Length Statistics by Condition:")
    for condition in ['C1', 'C2', 'C3']:
        print(f"  {condition}: {len(path_by_condition[condition])} trials")

    print("\nPath Length Statistics by Condition & HandlerIndex:")
    for condition in ['C1', 'C2', 'C3']:
        for handler_index in ['H0', 'H1', 'H2']:
            key = (condition, handler_index)
            count = len(path_by_handler.get(key, []))
            print(f"  {condition}-{handler_index}: {count} trials")
    print("=" * 60)

    return path_by_condition, path_by_handler, detailed_data


def plot_path_lengths(path_by_condition, path_by_handler, output_dir, timestamp):
    """
    绘制路径长度统计图（堆叠柱状图）

    Args:
        path_by_condition: 按Condition分组的路径数据
        path_by_handler: 按(Condition, HandlerIndex)分组的路径数据
        output_dir: 输出文件夹
        timestamp: 时间戳
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    conditions = ['C1', 'C2', 'C3']
    handler_indices = ['H0', 'H1', 'H2']
    colors = THEME_COLORS[:3]

    # ===== 左图：按Condition分组的平均路径长度（堆叠柱状图） =====
    effective_by_condition = []
    ineffective_by_condition = []

    for condition in conditions:
        path_list = path_by_condition[condition]
        if path_list:
            effective_avg = np.mean([p[1] for p in path_list])
            ineffective_avg = np.mean([p[2] for p in path_list])
        else:
            effective_avg = ineffective_avg = 0

        effective_by_condition.append(effective_avg)
        ineffective_by_condition.append(ineffective_avg)

    x = np.arange(len(conditions))
    width = 0.5

    # 为每个Condition绘制堆叠柱状图（使用主题色）
    for i, (condition, color) in enumerate(zip(conditions, colors)):
        # 下面是有效路径
        bars_eff = ax1.bar(i, effective_by_condition[i], width,
                          color=color, alpha=0.9, edgecolor='black', linewidth=1.5)

        # 上面是无效路径（带斜纹）
        bars_ineff = ax1.bar(i, ineffective_by_condition[i], width,
                            bottom=effective_by_condition[i],
                            color=color, alpha=0.5, edgecolor='black', linewidth=1.5,
                            hatch='//')

        # 在有效路径部分显示数值和百分比
        eff_val = effective_by_condition[i]
        total_val = eff_val + ineffective_by_condition[i]
        eff_pct = (eff_val / total_val * 100) if total_val > 0 else 0

        ax1.text(i, eff_val/2,
                f'{eff_val:.2f}\n({eff_pct:.1f}%)',
                ha='center', va='center', fontsize=10, fontweight='bold', color='white')

        # 在无效路径部分显示数值和百分比
        ineff_val = ineffective_by_condition[i]
        ineff_pct = (ineff_val / total_val * 100) if total_val > 0 else 0
        y_pos = eff_val + ineff_val/2

        ax1.text(i, y_pos,
                f'{ineff_val:.2f}\n({ineff_pct:.1f}%)',
                ha='center', va='center', fontsize=10, fontweight='bold', color='black')

        # 在顶部显示总路径长度
        ax1.text(i, total_val, f'Total: {total_val:.2f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')

    # 创建图例（手动）
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='gray', alpha=0.9, edgecolor='black', label='Effective Path'),
        Patch(facecolor='gray', alpha=0.5, edgecolor='black', hatch='//', label='Ineffective Path')
    ]
    ax1.legend(handles=legend_elements, fontsize=11, loc='upper right')

    ax1.set_xlabel('Condition', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Average Path Length', fontsize=14, fontweight='bold')
    ax1.set_title('Average Path Length by Condition',
                  fontsize=16, fontweight='bold', pad=20)
    ax1.set_xticks(x)
    ax1.set_xticklabels(conditions, fontsize=12)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)

    # ===== 右图：按Condition和HandlerIndex分组（堆叠柱状图） =====
    # 重新组织数据：按Condition分组
    data_by_condition = {}
    for condition in conditions:
        data_by_condition[condition] = {
            'handlers': [],
            'effective': [],
            'ineffective': []
        }
        for handler_index in handler_indices:
            key = (condition, handler_index)
            path_list = path_by_handler.get(key, [])
            if path_list:
                effective_avg = np.mean([p[1] for p in path_list])
                ineffective_avg = np.mean([p[2] for p in path_list])
            else:
                effective_avg = ineffective_avg = 0

            data_by_condition[condition]['handlers'].append(handler_index)
            data_by_condition[condition]['effective'].append(effective_avg)
            data_by_condition[condition]['ineffective'].append(ineffective_avg)

    x = np.arange(len(conditions))
    width = 0.25

    # 为每个Condition的每个HandlerIndex绘制堆叠柱状图
    for c_idx, (condition, color) in enumerate(zip(conditions, colors)):
        for h_idx, handler_index in enumerate(handler_indices):
            offset = (h_idx - 1) * width  # -0.25, 0, 0.25
            x_pos = c_idx + offset

            eff_val = data_by_condition[condition]['effective'][h_idx]
            ineff_val = data_by_condition[condition]['ineffective'][h_idx]
            total_val = eff_val + ineff_val

            # 下面是有效路径
            bars_eff = ax2.bar(x_pos, eff_val, width,
                              color=color, alpha=0.9, edgecolor='black', linewidth=1.2)

            # 上面是无效路径（带斜纹）
            bars_ineff = ax2.bar(x_pos, ineff_val, width,
                                bottom=eff_val,
                                color=color, alpha=0.5, edgecolor='black', linewidth=1.2,
                                hatch='//')

            # 在有效路径部分显示数值和百分比
            if total_val > 0:
                eff_pct = (eff_val / total_val * 100)
                if eff_val > 0.2:  # 只有足够高才显示
                    ax2.text(x_pos, eff_val/2,
                            f'{eff_val:.2f}\n({eff_pct:.1f}%)',
                            ha='center', va='center', fontsize=7, fontweight='bold', color='white')

                # 在无效路径部分显示数值和百分比
                ineff_pct = (ineff_val / total_val * 100)
                if ineff_val > 0.2:  # 只有足够高才显示
                    y_pos = eff_val + ineff_val/2
                    ax2.text(x_pos, y_pos,
                            f'{ineff_val:.2f}\n({ineff_pct:.1f}%)',
                            ha='center', va='center', fontsize=7, fontweight='bold', color='black')

                # 在顶部显示总路径长度
                ax2.text(x_pos, total_val, f'{total_val:.2f}',
                        ha='center', va='bottom', fontsize=7, fontweight='bold')

    # 创建自定义图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='gray', alpha=0.9, edgecolor='black', label='Effective Path'),
        Patch(facecolor='gray', alpha=0.5, edgecolor='black', hatch='//', label='Ineffective Path'),
        Patch(facecolor='white', alpha=0, label=''),  # 空白分隔
        Patch(facecolor='white', alpha=0, edgecolor='black', label='H0 (Left)'),
        Patch(facecolor='white', alpha=0, edgecolor='black', label='H1 (Middle)'),
        Patch(facecolor='white', alpha=0, edgecolor='black', label='H2 (Right)')
    ]

    ax2.set_xlabel('Condition', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Average Path Length', fontsize=14, fontweight='bold')
    ax2.set_title('Average Path Length by Condition and HandlerIndex',
                  fontsize=16, fontweight='bold', pad=20)
    ax2.set_xticks(x)
    ax2.set_xticklabels(conditions, fontsize=12)
    ax2.legend(handles=legend_elements, fontsize=10, ncol=3, loc='upper right')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)

    plt.tight_layout()

    # 保存图表
    output_file = os.path.join(output_dir, f"path_length_{timestamp}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Path length plot saved to: {output_file}")


def analyze_path_lengths():
    """
    主分析函数
    """
    # 时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 数据文件夹路径
    data_root = r"E:\ExperimentData\DataLogger"
    output_dir = os.path.join("output", "path_length")

    # 创建输出文件夹
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created output directory: {output_dir}")

    # 检查数据文件夹是否存在
    if not os.path.exists(data_root):
        print(f"Error: Data folder not found: {data_root}")
        return

    # 加载路径数据
    path_by_condition, path_by_handler, detailed_data = load_path_data(data_root)

    # 检查是否有数据
    if all(len(path_by_condition[c]) == 0 for c in ['C1', 'C2', 'C3']):
        print("Error: No path data found")
        return

    # 保存详细CSV
    print("\nSaving detailed CSV...")
    detailed_df = pd.DataFrame(detailed_data)
    detailed_csv_path = os.path.join(output_dir, f"path_length_{timestamp}_detailed.csv")
    detailed_df.to_csv(detailed_csv_path, index=False, encoding='utf-8-sig')
    print(f"Detailed CSV saved to: {detailed_csv_path}")

    # 生成汇总数据
    print("\nGenerating summary CSV...")
    summary_data = []

    # 按Condition汇总
    for condition in ['C1', 'C2', 'C3']:
        path_list = path_by_condition[condition]
        if path_list:
            total_avg = np.mean([p[0] for p in path_list])
            effective_avg = np.mean([p[1] for p in path_list])
            ineffective_avg = np.mean([p[2] for p in path_list])
            total_std = np.std([p[0] for p in path_list])
            effective_std = np.std([p[1] for p in path_list])
            ineffective_std = np.std([p[2] for p in path_list])
        else:
            total_avg = effective_avg = ineffective_avg = 0
            total_std = effective_std = ineffective_std = 0

        summary_data.append({
            'Condition': condition,
            'HandlerIndex': 'All',
            'TotalPath_Mean': total_avg,
            'TotalPath_Std': total_std,
            'EffectivePath_Mean': effective_avg,
            'EffectivePath_Std': effective_std,
            'IneffectivePath_Mean': ineffective_avg,
            'IneffectivePath_Std': ineffective_std,
            'Count': len(path_list)
        })

    # 按Condition和HandlerIndex汇总
    for condition in ['C1', 'C2', 'C3']:
        for handler_index in ['H0', 'H1', 'H2']:
            key = (condition, handler_index)
            path_list = path_by_handler.get(key, [])
            if path_list:
                total_avg = np.mean([p[0] for p in path_list])
                effective_avg = np.mean([p[1] for p in path_list])
                ineffective_avg = np.mean([p[2] for p in path_list])
                total_std = np.std([p[0] for p in path_list])
                effective_std = np.std([p[1] for p in path_list])
                ineffective_std = np.std([p[2] for p in path_list])
            else:
                total_avg = effective_avg = ineffective_avg = 0
                total_std = effective_std = ineffective_std = 0

            summary_data.append({
                'Condition': condition,
                'HandlerIndex': handler_index,
                'TotalPath_Mean': total_avg,
                'TotalPath_Std': total_std,
                'EffectivePath_Mean': effective_avg,
                'EffectivePath_Std': effective_std,
                'IneffectivePath_Mean': ineffective_avg,
                'IneffectivePath_Std': ineffective_std,
                'Count': len(path_list)
            })

    summary_df = pd.DataFrame(summary_data)
    summary_csv_path = os.path.join(output_dir, f"path_length_{timestamp}_summary.csv")
    summary_df.to_csv(summary_csv_path, index=False, encoding='utf-8-sig')
    print(f"Summary CSV saved to: {summary_csv_path}")

    # 绘制路径长度统计图
    print("\nGenerating path length plot...")
    plot_path_lengths(path_by_condition, path_by_handler, output_dir, timestamp)

    print("\nAnalysis completed!")


if __name__ == "__main__":
    analyze_path_lengths()
