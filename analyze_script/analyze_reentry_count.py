#!/usr/bin/env python3
"""
分析首次进入有效区间后，IsInRange从False变True的次数（重新进入次数）
以及在区间外时的偏差统计
"""

import os
import pandas as pd
import numpy as np
from analyze_utils import AnalysisConfig, PathManager, DataLoader, Visualizer, CSVExporter, StatisticalAnalyzer

# 配置matplotlib支持中文
Visualizer.setup_matplotlib()


def analyze_single_csv(file_path):
    """
    分析单个CSV文件，统计每个SliderType在首次进入有效区间后的重新进入次数和偏差

    Returns:
        list: 每个SliderType一个字典 [{
            'slider_type': SliderType名称,
            'reentry_count': 重新进入次数（首次进入后从False变True的次数）,
            'out_of_range_count': 首次进入后在区间外的采样点数,
            'max_deviation': 区间外的最大偏差,
            'mean_deviation': 区间外的平均偏差,
            'has_first_valid': 是否有首次进入有效区间
        }, ...]
        或 None（如果文件无效）
    """
    try:
        df = pd.read_csv(file_path)

        # 检查必要的列
        required_cols = ['IsInRange', 'SliderType', 'SliderValue', 'OptimalValue', 'RangeValue']
        if not all(col in df.columns for col in required_cols):
            return None

        # 排除最后一行（用于记录总持续时间）
        if len(df) <= 1:
            return None
        df = df.iloc[:-1].reset_index(drop=True)

        # 获取所有不同的SliderType
        slider_types = df['SliderType'].unique()

        results = []

        # 对每个SliderType分析
        for slider_type in slider_types:
            # 筛选出该SliderType的所有行
            type_df = df[df['SliderType'] == slider_type].reset_index(drop=True)

            if len(type_df) == 0:
                continue

            # 找到第一次IsInRange为True的位置
            first_valid_idx = None
            for i in range(len(type_df)):
                if type_df['IsInRange'].iloc[i] == True:
                    first_valid_idx = i
                    break

            # 如果从未进入有效区间
            if first_valid_idx is None:
                results.append({
                    'slider_type': slider_type,
                    'reentry_count': 0,
                    'out_of_range_count': 0,
                    'max_deviation': np.nan,
                    'mean_deviation': np.nan,
                    'has_first_valid': False
                })
                continue

            # 分析首次进入后的数据
            after_first_df = type_df.iloc[first_valid_idx:].reset_index(drop=True)

            # 统计重新进入次数：IsInRange从False变True的次数
            reentry_count = 0
            for i in range(1, len(after_first_df)):
                prev_in_range = after_first_df['IsInRange'].iloc[i - 1]
                curr_in_range = after_first_df['IsInRange'].iloc[i]
                if prev_in_range == False and curr_in_range == True:
                    reentry_count += 1

            # 统计区间外的偏差
            out_of_range_df = after_first_df[after_first_df['IsInRange'] == False]
            out_of_range_count = len(out_of_range_df)

            if out_of_range_count > 0:
                # 计算偏差：|SliderValue - OptimalValue| - RangeValue
                deviations = abs(out_of_range_df['SliderValue'] - out_of_range_df['OptimalValue']) - out_of_range_df['RangeValue']
                # 偏差应该是正值（超出范围的部分）
                deviations = deviations.clip(lower=0)
                max_deviation = deviations.max()
                mean_deviation = deviations.mean()
            else:
                max_deviation = np.nan
                mean_deviation = np.nan

            results.append({
                'slider_type': slider_type,
                'reentry_count': reentry_count,
                'out_of_range_count': out_of_range_count,
                'max_deviation': max_deviation,
                'mean_deviation': mean_deviation,
                'has_first_valid': True
            })

        return results

    except Exception as e:
        print(f"  Error analyzing file: {e}")
        return None


def load_data():
    """
    加载所有参与者的数据

    Returns:
        tuple: (detailed_data, data_by_participant_condition)
    """
    data_root = AnalysisConfig.DATA_ROOT

    # 自动检测所有P开头的参与者文件夹
    participant_folders = DataLoader.get_participant_folders()

    if not participant_folders:
        print("Error: No participant folders (P01, P02, etc.) found in data directory")
        return None, None

    print(f"Loading data...")
    print(f"Found participant folders: {', '.join(participant_folders)}")
    print("=" * 60)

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
                detailed_data.append({
                    'Participant': participant,
                    'Condition': condition,
                    'Task': task,
                    'HandlerIndex': handler_index,
                    'SliderType': result['slider_type'],
                    'File': csv_file,
                    'HasFirstValid': result['has_first_valid'],
                    'ReentryCount': result['reentry_count'],
                    'OutOfRangeCount': result['out_of_range_count'],
                    'MaxDeviation': result['max_deviation'],
                    'MeanDeviation': result['mean_deviation']
                })

    # 打印统计信息
    print("\n" + "=" * 60)
    df_detailed = pd.DataFrame(detailed_data)
    print(f"Total slider type records: {len(df_detailed)}")

    for condition in ['C1', 'C2', 'C3']:
        cond_df = df_detailed[df_detailed['Condition'] == condition]
        total_reentry = cond_df['ReentryCount'].sum()
        has_reentry = (cond_df['ReentryCount'] > 0).sum()
        print(f"  {condition}: {len(cond_df)} samples, {has_reentry} with reentry, total reentry count = {total_reentry}")
    print("=" * 60)

    # 按 (Participant, Condition) 聚合数据
    data_by_participant_condition = {'C1': [], 'C2': [], 'C3': []}

    if detailed_data:
        # 按 Participant 和 Condition 分组，计算总reentry次数
        grouped = df_detailed.groupby(['Participant', 'Condition']).agg({
            'ReentryCount': 'sum'
        }).reset_index()

        # 按 Participant 对齐，保证配对
        wide = grouped.pivot(index='Participant', columns='Condition', values='ReentryCount')

        # 只保留三条件都有数据的 participant
        valid_participants = wide.dropna().index.tolist()
        valid_participants.sort()

        for condition in ['C1', 'C2', 'C3']:
            data_by_participant_condition[condition] = [
                float(wide.loc[p, condition])
                for p in valid_participants
            ]

        print(f"\nPaired alignment check: {len(valid_participants)} participants kept (C1/C2/C3 all present).")

        print("\nData Statistics for Significance Analysis (aggregated by Participant-Condition):")
        for condition in ['C1', 'C2', 'C3']:
            vals = data_by_participant_condition[condition]
            if vals:
                print(f"  {condition}: {len(vals)} samples, mean reentry = {np.mean(vals):.2f}")

    return detailed_data, data_by_participant_condition


def save_results(detailed_data, data_by_participant_condition, output_dir, timestamp):
    """
    保存分析结果
    """
    # 1. 保存详细CSV
    print("\nSaving detailed CSV...")
    detailed_df = pd.DataFrame(detailed_data)
    detailed_csv_path = os.path.join(output_dir, f"reentry_count_{timestamp}_detailed.csv")
    CSVExporter.save_dataframe(detailed_df, detailed_csv_path)

    # 2. 生成汇总数据
    print("Generating summary CSV...")
    summary_data = []

    for condition in ['C1', 'C2', 'C3']:
        cond_df = detailed_df[detailed_df['Condition'] == condition]
        # 只统计有首次进入的样本
        valid_df = cond_df[cond_df['HasFirstValid'] == True]

        sample_count = len(valid_df)
        total_reentry = valid_df['ReentryCount'].sum()
        samples_with_reentry = (valid_df['ReentryCount'] > 0).sum()

        # 聚合后的统计
        agg_vals = data_by_participant_condition[condition]
        agg_mean = np.mean(agg_vals) if agg_vals else 0
        agg_std = np.std(agg_vals, ddof=1) if len(agg_vals) > 1 else 0
        agg_se = agg_std / np.sqrt(len(agg_vals)) if agg_vals else 0

        # 偏差统计（只看有区间外数据的样本）
        out_df = valid_df[valid_df['OutOfRangeCount'] > 0]
        if len(out_df) > 0:
            max_dev_overall = out_df['MaxDeviation'].max()
            mean_dev_overall = out_df['MeanDeviation'].mean()
            out_sample_count = len(out_df)
        else:
            max_dev_overall = np.nan
            mean_dev_overall = np.nan
            out_sample_count = 0

        summary_data.append({
            'Condition': condition,
            'SampleCount': sample_count,
            'SamplesWithReentry': samples_with_reentry,
            'TotalReentryCount': total_reentry,
            'AggregatedMean': agg_mean,
            'AggregatedStd': agg_std,
            'AggregatedSE': agg_se,
            'OutOfRangeSampleCount': out_sample_count,
            'MaxDeviationOverall': max_dev_overall,
            'MeanDeviationOverall': mean_dev_overall
        })

    summary_df = pd.DataFrame(summary_data)
    summary_csv_path = os.path.join(output_dir, f"reentry_count_{timestamp}_summary.csv")
    CSVExporter.save_dataframe(summary_df, summary_csv_path)

    # 3. 执行统计分析
    print("\nPerforming statistical analysis...")
    analysis_result = StatisticalAnalyzer.full_analysis(
        data_by_participant_condition,
        "重新进入次数 (C1/C2/C3)",
        alpha=0.05,
        conditions=['C1', 'C2', 'C3']
    )

    # 4. 按被试统计详情
    all_participants = sorted(detailed_df['Participant'].unique())

    # 统计每个被试在每个条件下的重新进入情况
    participant_stats = []
    for participant in all_participants:
        for condition in ['C1', 'C2', 'C3']:
            p_cond_df = detailed_df[(detailed_df['Participant'] == participant) &
                                     (detailed_df['Condition'] == condition)]
            if len(p_cond_df) == 0:
                continue

            total_reentry = p_cond_df['ReentryCount'].sum()
            # 有重新进入的slider详情
            reentry_sliders = p_cond_df[p_cond_df['ReentryCount'] > 0]

            participant_stats.append({
                'participant': participant,
                'condition': condition,
                'total_reentry': total_reentry,
                'reentry_details': reentry_sliders[['SliderType', 'ReentryCount', 'MaxDeviation', 'MeanDeviation']].to_dict('records') if len(reentry_sliders) > 0 else []
            })

    # 5. 保存统计分析TXT
    txt_path = os.path.join(output_dir, f"reentry_count_{timestamp}_statistics.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("首次进入有效区间后的重新进入次数分析\n")
        f.write("=" * 80 + "\n")
        f.write(f"分析时间: {timestamp}\n")
        f.write("分析内容: 首次IsInRange为True后，从False变True的次数（重新进入次数）\n")
        f.write("样本粒度: 每个SliderType为一个样本\n")
        f.write("\n")

        # 汇总统计
        f.write("=" * 80 + "\n")
        f.write("一、汇总统计\n")
        f.write("=" * 80 + "\n")
        for row in summary_data:
            f.write(f"\n{row['Condition']}:\n")
            f.write(f"  SliderType样本数: {row['SampleCount']}\n")
            f.write(f"  有重新进入的样本数: {row['SamplesWithReentry']}\n")
            f.write(f"  总重新进入次数: {row['TotalReentryCount']}\n")
            f.write(f"  被试聚合后平均值: {row['AggregatedMean']:.2f}\n")
            f.write(f"  被试聚合后标准差: {row['AggregatedStd']:.2f}\n")
            f.write(f"  被试聚合后标准误: {row['AggregatedSE']:.2f}\n")
            f.write(f"\n  区间外偏差统计（首次进入后）:\n")
            f.write(f"    有区间外数据的样本数: {row['OutOfRangeSampleCount']}\n")
            if not np.isnan(row['MaxDeviationOverall']):
                f.write(f"    最大偏差: {row['MaxDeviationOverall']:.4f}\n")
                f.write(f"    平均偏差: {row['MeanDeviationOverall']:.4f}\n")
            else:
                f.write(f"    (无区间外数据)\n")

        # 被试详情
        f.write("\n" + "=" * 80 + "\n")
        f.write("二、有重新进入的被试详情\n")
        f.write("=" * 80 + "\n")

        for condition in ['C1', 'C2', 'C3']:
            f.write(f"\n{condition}:\n")
            f.write("-" * 40 + "\n")

            cond_stats = [s for s in participant_stats if s['condition'] == condition and s['total_reentry'] > 0]

            if len(cond_stats) == 0:
                f.write("  (无重新进入情况)\n")
                continue

            for stat in cond_stats:
                f.write(f"\n  {stat['participant']}: 总重新进入 {stat['total_reentry']} 次\n")
                for detail in stat['reentry_details']:
                    max_dev = detail['MaxDeviation']
                    mean_dev = detail['MeanDeviation']
                    max_dev_str = f"{max_dev:.4f}" if not np.isnan(max_dev) else "N/A"
                    mean_dev_str = f"{mean_dev:.4f}" if not np.isnan(mean_dev) else "N/A"
                    f.write(f"    - {detail['SliderType']}: {detail['ReentryCount']}次, "
                            f"最大偏差={max_dev_str}, 平均偏差={mean_dev_str}\n")

        # 显著性分析
        f.write("\n" + "=" * 80 + "\n")
        f.write("三、显著性分析\n")
        f.write("=" * 80 + "\n")
        f.write(analysis_result['text'])

        f.write("\n\n" + "=" * 80 + "\n")
        f.write("四、分析说明\n")
        f.write("=" * 80 + "\n")
        f.write("\n说明:\n")
        f.write("  - 重新进入: 首次IsInRange为True后，IsInRange从False变True\n")
        f.write("  - 偏差计算: |SliderValue - OptimalValue| - RangeValue\n")
        f.write("  - 本分析使用被试内设计（每个被试经历所有模式）\n")
        f.write("  - 正态性检验: Shapiro-Wilk Test (α = 0.05)\n")
        f.write("  - 主效应检验: 根据正态性选择 ANOVA 或 Friedman 检验\n")
        f.write("  - 事后检验: 配对t检验或Wilcoxon Signed-Rank Test + Bonferroni校正\n")
        f.write("\n")
        f.write("=" * 80 + "\n")

    print(f"  Statistical results saved to: {txt_path}")

    return analysis_result


def main():
    """
    主分析函数
    """
    # 生成时间戳
    timestamp = AnalysisConfig.get_timestamp()

    # 创建路径管理器
    path_manager = PathManager("reentry_count")
    output_dir = path_manager.create_output_dir()

    print(f"Analysis timestamp: {timestamp}")

    # 检查数据文件夹是否存在
    if not PathManager.check_data_root():
        return

    # 加载数据
    detailed_data, data_by_participant_condition = load_data()

    # 检查是否有数据
    if detailed_data is None or len(detailed_data) == 0:
        print("Error: No data found")
        return

    # 保存结果并执行统计分析
    save_results(detailed_data, data_by_participant_condition, output_dir, timestamp)

    print("\nAnalysis completed!")


if __name__ == "__main__":
    main()
