#!/usr/bin/env python3
"""
分析Slider调节轨迹的脚本
绘制归一化的调节轨迹图，显示偏差随时间的变化
"""

import os
import pandas as pd
import re
import matplotlib.pyplot as plt
import numpy as np
import warnings
from datetime import datetime
from scipy import interpolate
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


def load_trajectory_data(data_root):
    """
    加载所有参与者的轨迹数据

    Returns:
        tuple: (trajectories_by_condition, trajectories_by_handler, target_entries_by_condition, target_entries_by_handler)
               - trajectories_by_condition: {Condition: [list of trajectories]}
               - trajectories_by_handler: {(Condition, HandlerIndex): [list of trajectories]}
               - target_entries_by_condition: {Condition: [list of target entry counts]}
               - target_entries_by_handler: {(Condition, HandlerIndex): [list of target entry counts]}
    """
    # 检测所有P开头的参与者文件夹
    all_folders = os.listdir(data_root)
    participant_folders = sorted([f for f in all_folders
                                 if os.path.isdir(os.path.join(data_root, f))
                                 and re.match(r'^P\d+$', f)])

    print(f"Loading trajectory data...")
    print(f"Found participant folders: {', '.join(participant_folders)}")
    print("=" * 60)

    # 存储数据
    trajectories_by_condition = {'C1': [], 'C2': [], 'C3': []}
    trajectories_by_handler = {}
    target_entries_by_condition = {'C1': [], 'C2': [], 'C3': []}
    target_entries_by_handler = {}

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
                required_cols = ['TimeSinceLastSwitch', 'SliderValue', 'OptimalValue', 'RangeValue', 'IsInRange', 'SliderType']
                if not all(col in df.columns for col in required_cols):
                    print(f"  Warning: Required columns not found in {csv_file}")
                    continue

                # 移除最后一行（最后一行只用于统计 PanelDuration，不是实际调节数据）
                if len(df) > 1:
                    df = df.iloc[:-1].reset_index(drop=True)
                else:
                    print(f"  Warning: {csv_file} has only one row, skipping")
                    continue

                # ========== 使用 test.py 的思路：基于 SegmentID 切片 ==========
                # 生成 Segment ID: 当 SliderType 变化时，SegmentID 增加
                df['SegmentID'] = (df['SliderType'] != df['SliderType'].shift(1)).cumsum()

                # 计算偏差
                df['Deviation'] = df['SliderValue'] - df['OptimalValue']

                # 遍历每个 Segment，分别处理
                for seg_id, segment_data in df.groupby('SegmentID'):
                    # 过滤非调节数据
                    current_type = segment_data['SliderType'].iloc[0]
                    if pd.isna(current_type) or current_type == 'None':
                        continue

                    # 过滤太短的数据（避免误触）
                    if len(segment_data) < 5:
                        continue

                    # 时间归一化：从该段开始时间归零
                    start_time = segment_data['PanelDuration'].iloc[0]
                    normalized_time = segment_data['PanelDuration'] - start_time

                    # 计算该段的目标进入次数（IsInRange从False变成True）
                    target_entry_count = 0
                    for i in range(1, len(segment_data)):
                        if segment_data['IsInRange'].iloc[i-1] == False and segment_data['IsInRange'].iloc[i] == True:
                            target_entry_count += 1

                    # 准备轨迹数据
                    traj_info = {
                        'participant': participant,
                        'file': csv_file,
                        'segment_id': seg_id,
                        'slider_type': current_type,
                        'data': pd.DataFrame({
                            'NormalizedTime': normalized_time.values,
                            'Deviation': segment_data['Deviation'].values,
                            'RangeValue': segment_data['RangeValue'].values
                        })
                    }

                    # 添加到按Condition分组的列表
                    trajectories_by_condition[condition].append(traj_info)
                    target_entries_by_condition[condition].append(target_entry_count)

                    # 添加到按(Condition, HandlerIndex)分组的列表
                    key = (condition, handler_index)
                    if key not in trajectories_by_handler:
                        trajectories_by_handler[key] = []
                        target_entries_by_handler[key] = []
                    trajectories_by_handler[key].append(traj_info)
                    target_entries_by_handler[key].append(target_entry_count)

            except Exception as e:
                print(f"  Error reading {csv_file}: {e}")

    # 打印统计信息
    print("\n" + "=" * 60)
    print("Trajectory Statistics by Condition:")
    for condition in ['C1', 'C2', 'C3']:
        print(f"  {condition}: {len(trajectories_by_condition[condition])} trajectories")

    print("\nTrajectory Statistics by Condition & HandlerIndex:")
    for condition in ['C1', 'C2', 'C3']:
        for handler_index in ['H0', 'H1', 'H2']:
            key = (condition, handler_index)
            count = len(trajectories_by_handler.get(key, []))
            print(f"  {condition}-{handler_index}: {count} trajectories")
    print("=" * 60)

    return trajectories_by_condition, trajectories_by_handler, target_entries_by_condition, target_entries_by_handler


def get_mean_trajectory_and_band(trajectory_list, max_time=30.0, step=0.01):
    """
    计算平均轨迹和标准差带
    通过插值将所有不同长度的轨迹对齐到同一时间轴

    Args:
        trajectory_list: 轨迹列表
        max_time: 最大时间（秒）
        step: 时间步长

    Returns:
        tuple: (common_time, mean_traj, sem_traj)
    """
    # 1. 创建标准时间轴
    common_time = np.arange(0, max_time, step)
    interpolated_values = []

    for traj in trajectory_list:
        data = traj['data']
        t = data['NormalizedTime'].values
        y = data['Deviation'].values

        # 移除重复时间点以避免插值错误
        _, unique_indices = np.unique(t, return_index=True)
        t = t[unique_indices]
        y = y[unique_indices]

        if len(t) < 2:
            continue

        # 创建插值函数
        f = interpolate.interp1d(t, y, kind='linear', bounds_error=False, fill_value=np.nan)

        # 将当前轨迹映射到标准时间轴
        y_interp = f(common_time)
        interpolated_values.append(y_interp)

    if not interpolated_values:
        return None, None, None

    # 转为矩阵 (n_trials x n_timepoints)
    values_matrix = np.array(interpolated_values)

    # 计算均值和标准差 (忽略NaN，即忽略已经结束的轨迹)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', r'Mean of empty slice')
        mean_traj = np.nanmean(values_matrix, axis=0)
        std_traj = np.nanstd(values_matrix, axis=0)

        # 计算样本数量用于标准误差 (SEM)
        count = np.sum(~np.isnan(values_matrix), axis=0)
        sem_traj = std_traj / np.sqrt(count)

    return common_time, mean_traj, sem_traj


def plot_refined_trajectories(trajectories, output_dir):
    """
    绘制优化后的轨迹图：均值线 + 阴影带

    Args:
        trajectories: 按Condition分组的轨迹数据
        output_dir: 输出文件夹
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    conditions = ['C1', 'C2', 'C3']
    titles = ['C1 (Gesture)', 'C2 (Controller)', 'C3 (Dynamic Binding)']
    colors = THEME_COLORS[:3]

    # 视觉截断参数
    X_LIMIT = 25.0  # 只看前25秒
    Y_LIMIT = 0.4   # 只看 +/- 0.4 的偏差

    for idx, (condition, ax) in enumerate(zip(conditions, axes)):
        traj_list = trajectories[condition]
        color = colors[idx]

        # 1. 画背景：个体轨迹 (极淡)
        for traj in traj_list:
            data = traj['data']
            ax.plot(data['NormalizedTime'], data['Deviation'],
                    color=color, alpha=0.08, linewidth=0.8, zorder=1)

        # 2. 画前景：均值 + 阴影
        t, mean, error = get_mean_trajectory_and_band(traj_list, max_time=X_LIMIT)

        if t is not None:
            # 画阴影带 (Mean ± SEM)
            upper = mean + error
            lower = mean - error

            ax.fill_between(t, lower, upper, color=color, alpha=0.3, zorder=2,
                           label='Standard Error')
            ax.plot(t, mean, color=color, linewidth=2.5, zorder=3,
                   label='Mean Trajectory')

        # 3. 画参考线
        ax.axhspan(-0.025, 0.025, color='green', alpha=0.1, zorder=0,
                  label='Optimal Range (±0.025)')
        ax.axhline(0, color='green', linestyle='--', alpha=0.5, linewidth=1)

        # 4. 美化坐标轴
        ax.set_title(titles[idx], fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
        ax.set_xlim(0, X_LIMIT)
        ax.set_ylim(-Y_LIMIT, Y_LIMIT)
        ax.grid(True, linestyle=':', alpha=0.3)

        if idx == 0:
            ax.set_ylabel('Deviation from Target', fontsize=12, fontweight='bold')
            ax.legend(loc='upper right', fontsize=10)

    plt.suptitle('Slider Adjustment Performance: Mean Trajectory & Variability',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    # 保存
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(output_dir, f"trajectory_refined_{timestamp}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Refined trajectory plot saved to: {save_path}")


def plot_single_chart_three_conditions(trajectories, output_dir):
    """
    在一个图中用3条均值轨迹展示C1/C2/C3的所有用户数据

    Args:
        trajectories: 按Condition分组的轨迹数据
        output_dir: 输出文件夹
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    conditions = ['C1', 'C2', 'C3']
    condition_labels = ['C1 (Gesture)', 'C2 (Controller)', 'C3 (Dynamic Binding)']
    colors = THEME_COLORS[:3]

    # 视觉截断参数
    X_LIMIT = 25.0  # 只看前25秒
    Y_LIMIT = 0.4   # 只看 +/- 0.4 的偏差

    for idx, (condition, label) in enumerate(zip(conditions, condition_labels)):
        traj_list = trajectories[condition]
        color = colors[idx]

        # 计算均值 + 阴影
        t, mean, error = get_mean_trajectory_and_band(traj_list, max_time=X_LIMIT)

        if t is not None:
            # 画阴影带 (Mean ± SEM)
            upper = mean + error
            lower = mean - error

            ax.fill_between(t, lower, upper, color=color, alpha=0.2, zorder=2)
            ax.plot(t, mean, color=color, linewidth=2.5, zorder=3, label=label)

    # 画参考线
    ax.axhspan(-0.025, 0.025, color='green', alpha=0.1, zorder=0,
               label='Optimal Range (±0.025)')
    ax.axhline(0, color='green', linestyle='--', alpha=0.5, linewidth=1)

    # 美化坐标轴
    ax.set_xlabel('Time (s)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Deviation from Target', fontsize=14, fontweight='bold')
    ax.set_xlim(0, X_LIMIT)
    ax.set_ylim(-Y_LIMIT, Y_LIMIT)
    ax.grid(True, linestyle=':', alpha=0.3)
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)

    plt.title('Slider Adjustment Performance: Comparison Across Conditions',
              fontsize=16, fontweight='bold', pad=15)
    plt.tight_layout()

    # 保存
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(output_dir, f"trajectory_single_chart_{timestamp}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Single chart trajectory plot saved to: {save_path}")


def plot_trajectories_by_condition(trajectories, output_dir):
    """
    绘制按Condition分组的轨迹图（3个子图）

    Args:
        trajectories: 轨迹数据字典
        output_dir: 输出文件夹
    """
    # 创建图表
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)
    conditions = ['C1', 'C2', 'C3']
    condition_names = ['C1 (Gesture)', 'C2 (Controller)', 'C3 (Dynamic Binding)']
    colors = THEME_COLORS[:3]

    # 获取RangeValue（假设所有CSV都是0.025）
    range_limit = 0.025

    # 遍历三个条件
    for idx, (condition, ax) in enumerate(zip(conditions, axes)):
        condition_name = condition_names[idx]

        # 1. 画"合适区间"的背景带
        ax.axhspan(-range_limit, range_limit, color='green', alpha=0.15,
                   label='Optimal Range (±0.025)')
        ax.axhline(0, color='green', linestyle='--', alpha=0.5, linewidth=1.5)

        # 2. 画所有轨迹
        trajectory_list = trajectories[condition]
        for i, traj_info in enumerate(trajectory_list):
            traj_data = traj_info['data']
            # 只有第一条线带label，避免图例重复
            label = 'Individual Trial' if i == 0 else ""
            ax.plot(traj_data['NormalizedTime'], traj_data['Deviation'],
                   color=colors[idx], alpha=0.25, linewidth=1.2, label=label)

        # 美化
        ax.set_title(condition_name, fontsize=14, fontweight='bold')
        ax.set_xlabel('Time (s)', fontsize=12, fontweight='bold')
        if idx == 0:
            ax.set_ylabel('Deviation from Target', fontsize=12, fontweight='bold')

        # 设置y轴范围（根据实际数据动态调整）
        all_deviations = []
        for traj_info in trajectory_list:
            all_deviations.extend(traj_info['data']['Deviation'].values)
        if all_deviations:
            y_max = max(abs(min(all_deviations)), abs(max(all_deviations)))
            y_limit = min(y_max * 1.2, 0.5)  # 最大不超过0.5
            ax.set_ylim(-y_limit, y_limit)

        ax.grid(True, linestyle=':', alpha=0.3)
        ax.legend(fontsize=10, loc='upper right')

    plt.suptitle('Slider Adjustment Trajectories (Normalized by Condition)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    # 保存图表
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"trajectory_by_condition_{timestamp}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\nTrajectory plot (by Condition) saved to: {output_file}")


def plot_trajectories_grid_3x3(trajectories_by_handler, output_dir):
    """
    绘制3×3网格布局的轨迹图（9个子图）
    行：C1, C2, C3
    列：H0, H1, H2

    Args:
        trajectories_by_handler: 按(Condition, HandlerIndex)分组的轨迹数据
        output_dir: 输出文件夹
    """
    # 创建3×3网格
    fig, axes = plt.subplots(3, 3, figsize=(18, 15), sharex=True, sharey=True)
    conditions = ['C1', 'C2', 'C3']
    handler_indices = ['H0', 'H1', 'H2']
    colors = THEME_COLORS[:3]
    range_limit = 0.025

    # 遍历每个子图
    for row_idx, condition in enumerate(conditions):
        for col_idx, handler_index in enumerate(handler_indices):
            ax = axes[row_idx, col_idx]
            key = (condition, handler_index)
            trajectory_list = trajectories_by_handler.get(key, [])

            # 1. 画"合适区间"的背景带
            ax.axhspan(-range_limit, range_limit, color='green', alpha=0.15)
            ax.axhline(0, color='green', linestyle='--', alpha=0.5, linewidth=1.5)

            # 2. 画所有轨迹
            for i, traj_info in enumerate(trajectory_list):
                traj_data = traj_info['data']
                ax.plot(traj_data['NormalizedTime'], traj_data['Deviation'],
                       color=colors[row_idx], alpha=0.3, linewidth=1.0)

            # 设置标题
            if row_idx == 0:
                ax.set_title(f'{handler_index}', fontsize=12, fontweight='bold')
            if col_idx == 0:
                ax.set_ylabel(f'{condition}\nDeviation', fontsize=11, fontweight='bold')
            if row_idx == 2:
                ax.set_xlabel('Time (s)', fontsize=10)

            # 添加轨迹数量注释
            ax.text(0.98, 0.98, f'n={len(trajectory_list)}',
                   transform=ax.transAxes, fontsize=9,
                   verticalalignment='top', horizontalalignment='right',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

            ax.grid(True, linestyle=':', alpha=0.3)

    plt.suptitle('Slider Adjustment Trajectories (3×3 Grid: Condition × HandlerIndex)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    # 保存图表
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"trajectory_grid_3x3_{timestamp}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Trajectory plot (3×3 Grid) saved to: {output_file}")


def plot_trajectories_by_rows(trajectories_by_handler, output_dir):
    """
    绘制3行布局的轨迹图（每行3个子图）
    每行代表一个Condition，包含3个HandlerIndex

    Args:
        trajectories_by_handler: 按(Condition, HandlerIndex)分组的轨迹数据
        output_dir: 输出文件夹
    """
    # 创建3行×3列的子图
    fig, axes = plt.subplots(3, 3, figsize=(20, 12), sharex=True, sharey=True)
    conditions = ['C1', 'C2', 'C3']
    condition_names = ['C1 (Gesture)', 'C2 (Controller)', 'C3 (Dynamic Binding)']
    handler_indices = ['H0', 'H1', 'H2']
    colors = THEME_COLORS[:3]
    range_limit = 0.025

    # 遍历每一行（每个Condition）
    for row_idx, (condition, condition_name) in enumerate(zip(conditions, condition_names)):
        # 遍历每一列（每个HandlerIndex）
        for col_idx, handler_index in enumerate(handler_indices):
            ax = axes[row_idx, col_idx]
            key = (condition, handler_index)
            trajectory_list = trajectories_by_handler.get(key, [])

            # 1. 画"合适区间"的背景带
            ax.axhspan(-range_limit, range_limit, color='green', alpha=0.15,
                       label='Optimal Range' if col_idx == 2 else "")
            ax.axhline(0, color='green', linestyle='--', alpha=0.5, linewidth=1.5)

            # 2. 画所有轨迹
            for i, traj_info in enumerate(trajectory_list):
                traj_data = traj_info['data']
                label = 'Individual Trial' if i == 0 and col_idx == 2 else ""
                ax.plot(traj_data['NormalizedTime'], traj_data['Deviation'],
                       color=colors[row_idx], alpha=0.3, linewidth=1.2, label=label)

            # 设置标题和标签
            if row_idx == 0:
                ax.set_title(f'{handler_index}', fontsize=12, fontweight='bold')
            if col_idx == 0:
                ax.set_ylabel(f'{condition_name}\nDeviation', fontsize=11, fontweight='bold')
            if row_idx == 2:
                ax.set_xlabel('Time (s)', fontsize=10)

            # 添加轨迹数量注释
            ax.text(0.02, 0.98, f'n={len(trajectory_list)}',
                   transform=ax.transAxes, fontsize=9,
                   verticalalignment='top', horizontalalignment='left',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

            ax.grid(True, linestyle=':', alpha=0.3)

            # 只在最后一列添加图例
            if col_idx == 2:
                ax.legend(fontsize=8, loc='upper right')

    plt.suptitle('Slider Adjustment Trajectories by Condition and HandlerIndex',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    # 保存图表
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"trajectory_by_rows_{timestamp}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Trajectory plot (3 Rows) saved to: {output_file}")


def plot_target_entries_count(target_entries_by_condition, target_entries_by_handler, output_dir):
    """
    绘制目标进入次数统计图 (带误差线)
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    conditions = ['C1', 'C2', 'C3']
    handler_indices = ['H0', 'H1', 'H2']
    colors = THEME_COLORS[:3]

    # ===== 左图：按Condition分组 =====
    avg_overshoot_by_condition = []
    sem_overshoot_by_condition = []  # 存储误差 (Standard Error)

    for condition in conditions:
        target_entries_list = target_entries_by_condition[condition]
        if target_entries_list:
            avg = np.mean(target_entries_list)
            # 计算标准误差: std / sqrt(n)
            sem = np.std(target_entries_list, ddof=1) / np.sqrt(len(target_entries_list))
        else:
            avg = 0
            sem = 0
        avg_overshoot_by_condition.append(avg)
        sem_overshoot_by_condition.append(sem)

    # 关键修改：添加 yerr 参数和 capsize
    bars1 = ax1.bar(conditions, avg_overshoot_by_condition,
                    yerr=sem_overshoot_by_condition, capsize=5, error_kw={'elinewidth': 1.5, 'ecolor': 'black'},
                    color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

    # 在柱子上显示数值 (注意要稍微把字往上提一点，避开误差线)
    for bar, value, err in zip(bars1, avg_overshoot_by_condition, sem_overshoot_by_condition):
        height = bar.get_height()
        # 文字位置 = 柱子高度 + 误差线高度 + 一点余量
        ax1.text(bar.get_x() + bar.get_width()/2., height + err + 0.1,
                f'{value:.2f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax1.set_xlabel('Condition', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Average Target Entry Count', fontsize=14, fontweight='bold')
    ax1.set_title('Average Target Entry Count by Condition\n(Error Bars: Standard Error)',
                  fontsize=16, fontweight='bold', pad=20)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)

    # ===== 右图：按Condition和HandlerIndex分组 =====
    bar_width = 0.25
    x = np.arange(len(conditions))

    for i, handler_index in enumerate(handler_indices):
        values = []
        sems = [] # 存储每组的误差
        
        for condition in conditions:
            key = (condition, handler_index)
            target_entries_list = target_entries_by_handler.get(key, [])
            if target_entries_list:
                avg = np.mean(target_entries_list)
                sem = np.std(target_entries_list, ddof=1) / np.sqrt(len(target_entries_list))
            else:
                avg = 0
                sem = 0
            values.append(avg)
            sems.append(sem)

        # 绘制
        for j, condition in enumerate(conditions):
            if values[j] > 0:
                # 关键修改：添加 yerr
                bar = ax2.bar(x[j] + i * bar_width, values[j], bar_width,
                             yerr=sems[j], capsize=3, error_kw={'elinewidth': 1, 'ecolor': '#333333'},
                             color=colors[j], alpha=0.8, edgecolor='black', linewidth=1.5)

                # 显示数值
                height = values[j]
                err = sems[j]
                ax2.text(x[j] + i * bar_width, height + err + 0.1,
                        f'{height:.2f}',
                        ha='center', va='bottom', fontsize=9, fontweight='bold')

    # 图例和其他设置不变
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='gray', alpha=0.8, edgecolor='black',
                            label=handler_index) for handler_index in handler_indices]

    ax2.set_xlabel('Condition', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Average Target Entry Count', fontsize=14, fontweight='bold')
    ax2.set_title('Average Target Entry Count by Condition and HandlerIndex',
                  fontsize=16, fontweight='bold', pad=20)
    ax2.set_xticks(x + bar_width)
    ax2.set_xticklabels(conditions, fontsize=12)
    ax2.legend(handles=legend_elements, title='HandlerIndex', fontsize=11, title_fontsize=12)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)

    plt.tight_layout()

    # 保存图表
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"target_entries_count_with_errorbars_{timestamp}.png")
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Target entries count plot (with Error Bars) saved to: {output_file}")


def analyze_trajectories():
    """
    主分析函数
    """
    # 数据文件夹路径
    data_root = r"E:\ExperimentData\DataLogger"
    output_dir = os.path.join("output", "trajectory")

    # 创建输出文件夹
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # 检查数据文件夹是否存在
    if not os.path.exists(data_root):
        print(f"Error: Data folder not found: {data_root}")
        return

    # 加载轨迹数据
    trajectories_by_condition, trajectories_by_handler, target_entries_by_condition, target_entries_by_handler = load_trajectory_data(data_root)

    # 检查是否有数据
    if all(len(trajectories_by_condition[c]) == 0 for c in ['C1', 'C2', 'C3']):
        print("Error: No trajectory data found")
        return

    # 绘制单图三条轨迹（C1/C2/C3在一个图中）
    print("\nGenerating single chart with three conditions...")
    plot_single_chart_three_conditions(trajectories_by_condition, output_dir)

    # 绘制优化版轨迹图（均值 + 误差带）
    print("\nGenerating refined trajectory plot (Mean + SEM)...")
    plot_refined_trajectories(trajectories_by_condition, output_dir)

    # 绘制按Condition分组的图表（3个子图 - 所有原始轨迹）
    print("\nGenerating trajectory plot by Condition...")
    plot_trajectories_by_condition(trajectories_by_condition, output_dir)

    # 绘制3×3网格布局
    print("\nGenerating 3×3 grid trajectory plot...")
    plot_trajectories_grid_3x3(trajectories_by_handler, output_dir)

    # 绘制3行布局
    print("\nGenerating 3-row trajectory plot...")
    plot_trajectories_by_rows(trajectories_by_handler, output_dir)

    # 绘制目标进入次数统计图
    print("\nGenerating target entries count plot...")
    plot_target_entries_count(target_entries_by_condition, target_entries_by_handler, output_dir)

    print("\nAll analyses completed!")


if __name__ == "__main__":
    analyze_trajectories()
