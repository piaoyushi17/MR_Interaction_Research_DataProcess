#!/usr/bin/env python3
"""
分析每个SliderType最后一行是否在有效区间内（isInRange）的比例
按Condition统计，按被试聚合后进行显著性分析
"""

import os
import pandas as pd
import numpy as np
from analyze_utils import AnalysisConfig, PathManager, DataLoader, Visualizer, CSVExporter, StatisticalAnalyzer

# 配置matplotlib支持中文
Visualizer.setup_matplotlib()


def analyze_single_csv(file_path):
    """
    分析单个CSV文件，找出每个SliderType最后一行的IsInRange状态

    Returns:
        list: 每个SliderType一个字典 [{
            'slider_type': SliderType名称,
            'is_in_range': 最后一行是否在有效区间内 (True/False)
        }, ...]
        或 None（如果文件无效）
    """
    try:
        df = pd.read_csv(file_path)

        # 检查必要的列
        required_cols = ['IsInRange', 'SliderType']
        if not all(col in df.columns for col in required_cols):
            return None

        # 排除最后一行（用于记录总持续时间）
        if len(df) <= 1:
            return None
        df = df.iloc[:-1].reset_index(drop=True)

        # 获取所有不同的SliderType
        slider_types = df['SliderType'].unique()

        results = []

        # 对每个SliderType，找到其最后一行
        for slider_type in slider_types:
            # 筛选出该SliderType的所有行
            type_mask = df['SliderType'] == slider_type
            type_df = df[type_mask]

            if len(type_df) == 0:
                continue

            # 获取最后一行的IsInRange
            last_row_is_in_range = type_df.iloc[-1]['IsInRange']

            results.append({
                'slider_type': slider_type,
                'is_in_range': bool(last_row_is_in_range)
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
        - detailed_data: 详细数据列表（每个SliderType一条记录）
        - data_by_participant_condition: 按(Participant, Condition)聚合后的isInRange比例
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
                    'IsInRange': result['is_in_range']
                })

    # 打印统计信息
    print("\n" + "=" * 60)
    df_detailed = pd.DataFrame(detailed_data)
    print(f"Total records: {len(df_detailed)}")

    for condition in ['C1', 'C2', 'C3']:
        cond_df = df_detailed[df_detailed['Condition'] == condition]
        count = len(cond_df)
        in_range_count = cond_df['IsInRange'].sum()
        ratio = in_range_count / count if count > 0 else 0
        print(f"  {condition}: {count} records, {in_range_count} in range ({ratio:.2%})")
    print("=" * 60)

    # 按 (Participant, Condition) 聚合数据，计算每个被试在每个条件下的isInRange比例
    data_by_participant_condition = {'C1': [], 'C2': [], 'C3': []}

    if detailed_data:
        # 按 Participant 和 Condition 分组，计算isInRange比例
        grouped = df_detailed.groupby(['Participant', 'Condition']).agg({
            'IsInRange': 'mean'  # True=1, False=0, mean就是比例
        }).reset_index()

        # 按 Participant 对齐，保证配对
        wide = grouped.pivot(index='Participant', columns='Condition', values='IsInRange')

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
                print(f"  {condition}: {len(vals)} samples, mean ratio = {np.mean(vals):.4f}")

    return detailed_data, data_by_participant_condition


def save_results(detailed_data, data_by_participant_condition, output_dir, timestamp):
    """
    保存分析结果

    Args:
        detailed_data: 详细数据列表
        data_by_participant_condition: 按被试-条件聚合的数据
        output_dir: 输出目录
        timestamp: 时间戳
    """
    # 1. 保存详细CSV
    print("\nSaving detailed CSV...")
    detailed_df = pd.DataFrame(detailed_data)
    detailed_csv_path = os.path.join(output_dir, f"last_in_range_{timestamp}_detailed.csv")
    CSVExporter.save_dataframe(detailed_df, detailed_csv_path)

    # 2. 生成汇总数据
    print("Generating summary CSV...")
    summary_data = []

    for condition in ['C1', 'C2', 'C3']:
        cond_df = detailed_df[detailed_df['Condition'] == condition]
        if len(cond_df) > 0:
            count = len(cond_df)
            in_range_count = cond_df['IsInRange'].sum()
            ratio = in_range_count / count

            # 被试聚合后的统计
            agg_vals = data_by_participant_condition[condition]
            agg_mean = np.mean(agg_vals) if agg_vals else 0
            agg_std = np.std(agg_vals, ddof=1) if len(agg_vals) > 1 else 0
            agg_se = agg_std / np.sqrt(len(agg_vals)) if agg_vals else 0
        else:
            count = in_range_count = ratio = 0
            agg_mean = agg_std = agg_se = 0

        summary_data.append({
            'Condition': condition,
            'TotalRecords': count,
            'InRangeCount': in_range_count,
            'InRangeRatio': ratio,
            'AggregatedMean': agg_mean,
            'AggregatedStd': agg_std,
            'AggregatedSE': agg_se,
            'ParticipantCount': len(data_by_participant_condition[condition])
        })

    summary_df = pd.DataFrame(summary_data)
    summary_csv_path = os.path.join(output_dir, f"last_in_range_{timestamp}_summary.csv")
    CSVExporter.save_dataframe(summary_df, summary_csv_path)

    # 3. 执行统计分析
    print("\nPerforming statistical analysis...")
    analysis_result = StatisticalAnalyzer.full_analysis(
        data_by_participant_condition,
        "最后一行IsInRange比例 (C1/C2/C3)",
        alpha=0.05,
        conditions=['C1', 'C2', 'C3']
    )

    # 4. 统计每个条件下所有SliderType都在范围内的被试人数，以及不在范围内的详情
    all_participants = detailed_df['Participant'].unique()

    # 按条件统计
    perfect_counts = {}  # 每个条件下所有slider都在范围内的人数
    imperfect_details = {}  # 每个条件下有slider不在范围内的详情

    for condition in ['C1', 'C2', 'C3']:
        cond_df = detailed_df[detailed_df['Condition'] == condition]
        perfect_count = 0
        imperfect_list = []

        for participant in all_participants:
            p_cond_df = cond_df[cond_df['Participant'] == participant]
            if len(p_cond_df) == 0:
                continue

            # 检查该被试在该条件下是否所有slider都在范围内
            not_in_range = p_cond_df[p_cond_df['IsInRange'] == False]

            if len(not_in_range) == 0:
                perfect_count += 1
            else:
                # 记录不在范围内的slider类型
                slider_types = not_in_range['SliderType'].tolist()
                imperfect_list.append({
                    'participant': participant,
                    'slider_types': slider_types
                })

        perfect_counts[condition] = perfect_count
        imperfect_details[condition] = imperfect_list

    # 5. 保存统计分析TXT
    txt_path = os.path.join(output_dir, f"last_in_range_{timestamp}_statistics.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("最后一行 IsInRange 比例分析结果\n")
        f.write("=" * 80 + "\n")
        f.write(f"分析时间: {timestamp}\n")
        f.write("分析内容: 每个SliderType最后一行是否在有效区间内的比例\n")
        f.write("聚合方式: 按被试聚合（每个被试在每个条件下计算一个比例）\n")
        f.write("\n")

        # 汇总统计
        f.write("=" * 80 + "\n")
        f.write("一、汇总统计\n")
        f.write("=" * 80 + "\n")
        for row in summary_data:
            f.write(f"\n{row['Condition']}:\n")
            f.write(f"  总记录数: {row['TotalRecords']}\n")
            f.write(f"  在范围内数量: {row['InRangeCount']}\n")
            f.write(f"  原始比例: {row['InRangeRatio']:.4f} ({row['InRangeRatio']:.2%})\n")
            f.write(f"  被试聚合后平均值: {row['AggregatedMean']:.4f} ({row['AggregatedMean']:.2%})\n")
            f.write(f"  被试聚合后标准差: {row['AggregatedStd']:.4f}\n")
            f.write(f"  被试聚合后标准误: {row['AggregatedSE']:.4f}\n")
            f.write(f"  被试数: {row['ParticipantCount']}\n")

        # 完美完成统计
        f.write("\n" + "=" * 80 + "\n")
        f.write("二、所有SliderType都在范围内的被试统计\n")
        f.write("=" * 80 + "\n")

        total_participants = len(all_participants)
        for condition in ['C1', 'C2', 'C3']:
            perfect = perfect_counts[condition]
            f.write(f"\n{condition}: {perfect}/{total_participants} 人所有SliderType都在范围内\n")

        # 不完美的被试详情
        f.write("\n" + "-" * 40 + "\n")
        f.write("有SliderType不在范围内的被试详情:\n")
        f.write("-" * 40 + "\n")

        has_imperfect = False
        for condition in ['C1', 'C2', 'C3']:
            if imperfect_details[condition]:
                has_imperfect = True
                f.write(f"\n{condition}:\n")
                for item in imperfect_details[condition]:
                    slider_str = ", ".join(item['slider_types'])
                    f.write(f"  {item['participant']}: {slider_str}\n")

        if not has_imperfect:
            f.write("\n  (无)\n")

        # 显著性分析
        f.write("\n" + "=" * 80 + "\n")
        f.write("三、显著性分析\n")
        f.write("=" * 80 + "\n")
        f.write(analysis_result['text'])

        f.write("\n\n" + "=" * 80 + "\n")
        f.write("四、分析说明\n")
        f.write("=" * 80 + "\n")
        f.write("\n说明:\n")
        f.write("  - 本分析使用被试内设计（每个被试经历所有模式）\n")
        f.write("  - 正态性检验: Shapiro-Wilk Test (α = 0.05)\n")
        f.write("  - 主效应检验: 根据正态性选择 ANOVA 或 Friedman 检验\n")
        f.write("  - 事后检验: 配对t检验或Wilcoxon Signed-Rank Test + Bonferroni校正\n")
        f.write("  - Bonferroni校正: α = 0.05 / 3 = 0.0167\n")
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
    path_manager = PathManager("last_in_range")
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
