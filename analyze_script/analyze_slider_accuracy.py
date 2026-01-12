#!/usr/bin/env python3
"""
分析每个被试者在不同SliderType下的调节精度

计算每个CSV文件中，每种SliderType最后一次出现时的SliderValue
与OptimalValue之间的绝对误差。
"""

import os
import pandas as pd
import re
import numpy as np
from collections import defaultdict
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from config import THEME_COLORS


def extract_info_from_filename(filename):
    """
    从文件名中提取参与者和条件信息
    例如: 10_19_175258_C3_T1_0.csv -> (C3, participant)
    """
    match = re.search(r'_C(\d+)_', filename)
    condition = f"C{match.group(1)}" if match else None
    return condition


def analyze_slider_accuracy():
    """分析slider调节精度的主函数"""

    # 生成时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 数据文件夹路径
    data_root = r"E:\ExperimentData\DataLogger"

    # 创建输出文件夹
    output_dir = os.path.join("output", "slider_accuracy")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    print(f"Analysis timestamp: {timestamp}")

    # 检查文件夹是否存在
    if not os.path.exists(data_root):
        print(f"Error: Data folder not found: {data_root}")
        return

    # 自动检测所有P开头的参与者文件夹
    all_folders = os.listdir(data_root)
    participant_folders = sorted([f for f in all_folders
                                  if os.path.isdir(os.path.join(data_root, f))
                                  and re.match(r'^P\d+$', f)])

    if not participant_folders:
        print("Error: No participant folders found")
        return

    print("Starting slider accuracy analysis...")
    print(f"Found participant folders: {', '.join(participant_folders)}")
    print("=" * 60)

    # 存储所有分析结果
    all_results = []

    for participant in participant_folders:
        participant_path = os.path.join(data_root, participant)

        print(f"\nProcessing {participant}...")

        # 获取所有CSV文件
        csv_files = [f for f in os.listdir(participant_path) if f.endswith('.csv')]
        print(f"  Found {len(csv_files)} CSV files")

        for csv_file in csv_files:
            # 提取条件
            condition = extract_info_from_filename(csv_file)

            if condition is None:
                print(f"  Warning: Cannot extract condition from: {csv_file}")
                continue

            # 读取CSV文件
            file_path = os.path.join(participant_path, csv_file)
            try:
                df = pd.read_csv(file_path)

                # 检查必要的列
                required_cols = ['SliderType', 'SliderValue', 'OptimalValue']
                if not all(col in df.columns for col in required_cols):
                    print(f"  Warning: Missing required columns in {csv_file}")
                    continue

                # 找到每种SliderType最后一次出现的记录
                slider_types = df['SliderType'].unique()

                for slider_type in slider_types:
                    # 过滤出该SliderType的所有行
                    slider_data = df[df['SliderType'] == slider_type]

                    if len(slider_data) == 0:
                        continue

                    # 获取最后一行
                    last_row = slider_data.iloc[-1]

                    slider_value = last_row['SliderValue']
                    optimal_value = last_row['OptimalValue']

                    # 计算绝对误差
                    absolute_error = abs(slider_value - optimal_value)

                    # 存储结果
                    all_results.append({
                        'Participant': participant,
                        'Condition': condition,
                        'SliderType': slider_type,
                        'SliderValue_Last': slider_value,
                        'OptimalValue': optimal_value,
                        'Absolute_Error': absolute_error
                    })

                print(f"  {csv_file}: {condition}, found {len(slider_types)} slider types")

            except Exception as e:
                print(f"  Error reading {csv_file}: {e}")

    if not all_results:
        print("\nNo data found!")
        return

    # 转换为DataFrame
    results_df = pd.DataFrame(all_results)

    # 计算每个被试者的平均绝对误差（6个绝对差值的平均）
    participant_avg = results_df.groupby('Participant')['Absolute_Error'].mean().reset_index()
    participant_avg.columns = ['Participant', 'Mean_Absolute_Error']

    # 将平均值合并到结果DataFrame
    results_df = results_df.merge(participant_avg, on='Participant', how='left')

    # 统一文件名前缀
    file_prefix = f"slider_accuracy_{timestamp}"

    # ===== 保存原始数据版本 =====
    print("\n" + "=" * 60)
    print("Saving original data (with all data points)...")
    print("=" * 60)

    csv_filename = f"{file_prefix}.csv"
    csv_path = os.path.join(output_dir, csv_filename)
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"CSV saved to: {csv_path}")

    # 创建螺旋线可视化（原始数据）
    print("Generating spiral visualization (original data)...")
    create_spiral_visualization(results_df, output_dir, file_prefix, suffix="")

    # ===== 剔除离群数据并保存 =====
    print("\n" + "=" * 60)
    print("Detecting and removing outliers...")
    print("=" * 60)

    # 使用IQR方法检测离群值
    results_no_outliers = remove_outliers_by_condition(results_df)

    csv_filename_no_outliers = f"{file_prefix}_no_outliers.csv"
    csv_path_no_outliers = os.path.join(output_dir, csv_filename_no_outliers)
    results_no_outliers.to_csv(csv_path_no_outliers, index=False, encoding='utf-8-sig')
    print(f"CSV saved to: {csv_path_no_outliers}")

    # 创建螺旋线可视化（剔除离群数据）
    print("Generating spiral visualization (without outliers)...")
    create_spiral_visualization(results_no_outliers, output_dir, file_prefix, suffix="_no_outliers")

    print("\nAnalysis completed!")


def remove_outliers_by_condition(results_df):
    """
    使用IQR方法按条件检测并剔除离群值

    Args:
        results_df: 原始结果DataFrame

    Returns:
        剔除离群值后的DataFrame
    """
    # 获取所有条件
    conditions = results_df['Condition'].unique()

    # 存储非离群值的数据
    non_outliers = []
    outliers_info = []

    for condition in conditions:
        # 获取该条件下的所有绝对误差
        condition_data = results_df[results_df['Condition'] == condition].copy()
        errors = condition_data['Absolute_Error'].values

        # 计算IQR（四分位距）
        Q1 = np.percentile(errors, 25)
        Q3 = np.percentile(errors, 75)
        IQR = Q3 - Q1

        # 定义离群值边界
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # 筛选非离群值
        condition_non_outliers = condition_data[
            (condition_data['Absolute_Error'] >= lower_bound) &
            (condition_data['Absolute_Error'] <= upper_bound)
        ]

        # 识别离群值
        condition_outliers = condition_data[
            (condition_data['Absolute_Error'] < lower_bound) |
            (condition_data['Absolute_Error'] > upper_bound)
        ]

        non_outliers.append(condition_non_outliers)

        # 记录离群值信息
        if len(condition_outliers) > 0:
            outliers_info.append({
                'condition': condition,
                'count': len(condition_outliers),
                'values': condition_outliers['Absolute_Error'].values
            })

    # 合并所有非离群值数据
    results_no_outliers = pd.concat(non_outliers, ignore_index=True)

    # 重新计算每个被试者的平均绝对误差
    participant_avg = results_no_outliers.groupby('Participant')['Absolute_Error'].mean().reset_index()
    participant_avg.columns = ['Participant', 'Mean_Absolute_Error']

    # 更新平均值
    results_no_outliers = results_no_outliers.drop(columns=['Mean_Absolute_Error'])
    results_no_outliers = results_no_outliers.merge(participant_avg, on='Participant', how='left')

    # 打印离群值信息
    print(f"Total data points before: {len(results_df)}")
    print(f"Total data points after: {len(results_no_outliers)}")
    print(f"Outliers removed: {len(results_df) - len(results_no_outliers)}")

    for outlier_info in outliers_info:
        print(f"  {outlier_info['condition']}: {outlier_info['count']} outliers - {outlier_info['values']}")

    return results_no_outliers


def create_spiral_visualization(results_df, output_dir, file_prefix, suffix=""):
    """
    创建螺旋线可视化

    Args:
        results_df: 结果DataFrame
        output_dir: 输出文件夹
        file_prefix: 文件名前缀
        suffix: 文件名后缀（如 "_no_outliers"）
    """
    # 获取所有条件
    conditions = sorted(results_df['Condition'].unique(), key=lambda x: int(x[1:]))

    # 为每个条件准备数据
    condition_data = {}
    max_radius_overall = 0  # 记录所有条件中的最大半径

    for condition in conditions:
        # 获取该条件下的所有绝对误差，并从小到大排序
        errors = results_df[results_df['Condition'] == condition]['Absolute_Error'].values
        errors_sorted = np.sort(errors)
        condition_data[condition] = errors_sorted
        max_radius_overall = max(max_radius_overall, errors_sorted.max())

    # 创建图形：左图=所有条件在同一圆心，右图=条件分开
    fig = plt.figure(figsize=(18, 6))

    # 颜色映射（从配置文件读取）
    colors = THEME_COLORS

    # ===== 左图：所有条件在同一圆心 =====
    ax_combined = fig.add_subplot(141, projection='polar')

    # 先绘制0.025参考圆（灰色虚线）
    circle_theta = np.linspace(0, 2 * np.pi, 100)
    reference_r = np.full(100, 0.025)
    ax_combined.plot(circle_theta, reference_r, color='gray', linestyle='--',
                    linewidth=1.5, alpha=0.7, label='Target (0.025)', zorder=1)

    # 统计所有条件的圈内外点数
    total_inside = 0
    total_outside = 0

    for idx, condition in enumerate(conditions):
        errors = condition_data[condition]
        n_points = len(errors)

        # 统计圈内外点数
        inside = np.sum(errors <= 0.025)
        outside = np.sum(errors > 0.025)
        total_inside += inside
        total_outside += outside

        # 为每个点计算角度（均匀分布，所有条件都从0°开始）
        theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)

        # 半径就是绝对误差值
        r = errors

        # 绘制螺旋线
        ax_combined.plot(theta, r, 'o-', label=condition, color=colors[idx],
                        linewidth=2, markersize=6, alpha=0.7, zorder=2)

        # 标注最远的点
        max_idx = np.argmax(errors)
        max_val = errors[max_idx]
        max_theta = theta[max_idx]
        ax_combined.text(max_theta, max_val, f'{max_val:.4f}',
                        fontsize=9, ha='left', va='bottom',
                        color=colors[idx], fontweight='bold')

    # 移除角度标签和径向圆圈
    ax_combined.set_xticklabels([])
    ax_combined.set_yticklabels([])
    ax_combined.grid(False)

    ax_combined.set_title('All Conditions',
                          fontsize=14, fontweight='bold', pad=20)
    ax_combined.legend(loc='upper right', bbox_to_anchor=(1.2, 1.1), fontsize=11)

    # 在图下方添加统计信息
    ax_combined.text(0.5, -0.15, f'Inside: {total_inside} | Outside: {total_outside}',
                    transform=ax_combined.transAxes, fontsize=11, ha='center',
                    fontweight='bold', bbox=dict(boxstyle='round,pad=0.5',
                    facecolor='lightgray', alpha=0.5))

    # ===== 右图：条件分开，水平排列 =====
    n_conditions = len(conditions)

    for idx, condition in enumerate(conditions):
        # 为每个条件创建极坐标子图
        ax = fig.add_subplot(1, 4, idx + 2, projection='polar')

        errors = condition_data[condition]
        n_points = len(errors)
        max_r_condition = errors.max()

        # 统计圈内外点数
        inside = np.sum(errors <= 0.025)
        outside = np.sum(errors > 0.025)

        # 角度均匀分布
        theta = np.linspace(0, 2 * np.pi, n_points, endpoint=False)
        r = errors

        # 先画半透明实心圆（到最远的螺旋线点）
        circle_theta = np.linspace(0, 2 * np.pi, 100)
        circle_r = np.full(100, max_r_condition)
        ax.fill(circle_theta, circle_r, color=colors[idx], alpha=0.15)

        # 绘制0.025参考圆（灰色虚线）
        reference_r = np.full(100, 0.025)
        ax.plot(circle_theta, reference_r, color='gray', linestyle='--',
               linewidth=1.5, alpha=0.7, label='Target (0.025)')

        # 绘制螺旋线
        ax.plot(theta, r, 'o-', color=colors[idx], linewidth=2, markersize=6, alpha=0.8)

        # 标注最远的点
        max_idx = np.argmax(errors)
        max_val = errors[max_idx]
        max_theta = theta[max_idx]
        ax.text(max_theta, max_val, f'{max_val:.4f}',
                fontsize=9, ha='left', va='bottom',
                color=colors[idx], fontweight='bold')

        # 移除角度标签和径向圆圈
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.grid(False)

        # 统一比例尺
        ax.set_ylim(0, max_radius_overall)

        ax.set_title(f'{condition}', fontsize=14, fontweight='bold', pad=15)

        # 在图下方添加统计信息
        ax.text(0.5, -0.15, f'Inside: {inside} | Outside: {outside}',
                transform=ax.transAxes, fontsize=11, ha='center',
                fontweight='bold', bbox=dict(boxstyle='round,pad=0.5',
                facecolor='lightgray', alpha=0.5))

    plt.tight_layout()

    # 保存图表
    png_filename = f"{file_prefix}{suffix}.png"
    png_path = os.path.join(output_dir, png_filename)
    plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"PNG saved to: {png_path}")

    # 显示图表
    plt.show()


if __name__ == "__main__":
    analyze_slider_accuracy()
