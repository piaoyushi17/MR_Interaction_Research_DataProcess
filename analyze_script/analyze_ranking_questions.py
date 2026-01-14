#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析3个排序题目的数据
1. 统计每个选项（动态绑定、控制器、手势）在各排名位置的频次
2. 计算平均排名和标准差
3. 使用卡方检验检验不同选项的排名分布是否有显著差异
4. 使用Friedman检验比较三个选项的排名
5. 使用Wilcoxon Signed-Rank Test进行事后两两比较（Bonferroni校正）
6. 针对每个问题分别进行分析
"""

import pandas as pd
import os
import numpy as np
from scipy.stats import chi2_contingency, friedmanchisquare, wilcoxon
from analyze_utils import AnalysisConfig, PathManager, DataLoader, CSVExporter


def analyze_ranking_questions():
    """
    分析3个排序题目的数据，统计排名分布，并进行卡方检验
    """
    print("=" * 70)
    print("3个排序题目分析（含卡方检验）")
    print("=" * 70)

    # 加载最新的主观量表数据
    df = DataLoader.load_latest_subjective_scale()
    if df is None:
        print("Error: Failed to load subjective scale data")
        return

    # 3个排序题目的列定义
    # 每个题目有3个选项：动态绑定、控制器、手势
    # 排序值：1=第一名（最喜欢），2=第二名，3=第三名
    ranking_questions = {
        '问题72': {
            '动态绑定': 78,
            '控制器': 79,
            '手势': 80
        },
        '问题73': {
            '动态绑定': 81,
            '控制器': 82,
            '手势': 83
        },
        '问题74': {
            '动态绑定': 84,
            '控制器': 85,
            '手势': 86
        }
    }

    # 选项名称列表
    options = ['动态绑定', '控制器', '手势']

    # 用于生成txt文件的内容
    txt_lines = []
    txt_lines.append("=" * 70)
    txt_lines.append("3个排序题目分析结果（含卡方检验）")
    txt_lines.append("=" * 70)
    txt_lines.append(f"分析时间: {AnalysisConfig.get_timestamp()}")
    txt_lines.append(f"数据来源: 最新的主观量表cleaned文件")
    txt_lines.append(f"样本数量: {len(df)} 个被试")
    txt_lines.append("")
    txt_lines.append("排序说明：")
    txt_lines.append("  - 排序值：1 = 第一名（最喜欢），2 = 第二名，3 = 第三名")
    txt_lines.append("  - 三个选项：动态绑定、控制器、手势")
    txt_lines.append("  - 平均排名越小表示越受欢迎")
    txt_lines.append("")

    # 用于存储所有结果的列表
    all_summary_results = []
    all_frequency_results = []
    all_chi2_results = []
    all_posthoc_results = []

    # ========== 分析每个问题 ==========
    for question_name, question_cols in ranking_questions.items():
        print("\n" + "=" * 70)
        print(f"{question_name}")
        print("=" * 70)
        txt_lines.append("=" * 70)
        txt_lines.append(f"{question_name}")
        txt_lines.append("=" * 70)

        # ========== 1. 统计各选项的排名分布 ==========
        print("\n" + "-" * 70)
        print("1. 排名分布统计")
        print("-" * 70)
        txt_lines.append("")
        txt_lines.append("1. 排名分布统计")

        # 构建频次表（行=选项，列=排名）
        frequency_table = []

        for option in options:
            col_idx = question_cols[option]
            rankings = df.iloc[:, col_idx].values

            # 统计每个排名的频次
            rank_counts = {1: 0, 2: 0, 3: 0}
            for rank in rankings:
                if rank in rank_counts:
                    rank_counts[int(rank)] += 1

            frequency_table.append([option, rank_counts[1], rank_counts[2], rank_counts[3]])

            output = f"\n{option}:"
            output += f"\n  第1名: {rank_counts[1]} 人 ({rank_counts[1]/len(df)*100:.1f}%)"
            output += f"\n  第2名: {rank_counts[2]} 人 ({rank_counts[2]/len(df)*100:.1f}%)"
            output += f"\n  第3名: {rank_counts[3]} 人 ({rank_counts[3]/len(df)*100:.1f}%)"

            print(output)
            txt_lines.append(output)

            # 保存到结果列表
            all_frequency_results.append({
                '问题': question_name,
                '选项': option,
                '第1名频次': rank_counts[1],
                '第2名频次': rank_counts[2],
                '第3名频次': rank_counts[3],
                '第1名占比(%)': rank_counts[1]/len(df)*100,
                '第2名占比(%)': rank_counts[2]/len(df)*100,
                '第3名占比(%)': rank_counts[3]/len(df)*100
            })

        # ========== 2. 计算平均排名和标准差 ==========
        print("\n" + "-" * 70)
        print("2. 平均排名统计")
        print("-" * 70)
        txt_lines.append("")
        txt_lines.append("2. 平均排名统计")

        summary_results = []
        for option in options:
            col_idx = question_cols[option]
            rankings = df.iloc[:, col_idx].values

            mean_rank = np.mean(rankings)
            std_rank = np.std(rankings, ddof=1)
            median_rank = np.median(rankings)

            result = {
                '问题': question_name,
                '选项': option,
                '平均排名': mean_rank,
                '标准差': std_rank,
                '中位数': median_rank
            }
            summary_results.append(result)

            output = f"\n{option}:"
            output += f"\n  平均排名: {mean_rank:.4f} (排名越小越受欢迎)"
            output += f"\n  标准差: {std_rank:.4f}"
            output += f"\n  中位数: {median_rank:.1f}"

            print(output)
            txt_lines.append(output)

            all_summary_results.append(result)

        # ========== 3. 卡方检验 ==========
        print("\n" + "-" * 70)
        print("3. 卡方检验 (Chi-Square Test)")
        print("-" * 70)
        txt_lines.append("")
        txt_lines.append("3. 卡方检验 (Chi-Square Test)")

        # 构建列联表：行=选项，列=排名
        contingency_table = np.array([[row[1], row[2], row[3]] for row in frequency_table])

        # 执行卡方检验
        chi2_stat, p_value, dof, expected_freq = chi2_contingency(contingency_table)

        output = f"\n列联表:"
        output += f"\n{'选项':<12} | 第1名 | 第2名 | 第3名"
        output += f"\n{'-'*40}"
        for i, row in enumerate(frequency_table):
            output += f"\n{row[0]:<12} | {row[1]:5d} | {row[2]:5d} | {row[3]:5d}"

        print(output)
        txt_lines.append(output)

        output = f"\n卡方统计量 (Chi2): {chi2_stat:.4f}"
        output += f"\n自由度 (df): {dof}"
        output += f"\np值: {p_value:.6f}"
        output += f"\n结论: {'不同选项的排名分布存在显著差异 (p < 0.05)' if p_value < 0.05 else '不同选项的排名分布无显著差异 (p >= 0.05)'}"

        output_txt = f"\n卡方统计量 (χ²): {chi2_stat:.4f}"
        output_txt += f"\n自由度 (df): {dof}"
        output_txt += f"\np值: {p_value:.6f}"
        output_txt += f"\n结论: {'不同选项的排名分布存在显著差异 (p < 0.05)' if p_value < 0.05 else '不同选项的排名分布无显著差异 (p ≥ 0.05)'}"

        print(output)
        txt_lines.append(output_txt)

        # 保存卡方检验结果
        all_chi2_results.append({
            '问题': question_name,
            'Chi2统计量': chi2_stat,
            '自由度': dof,
            'p值': p_value,
            '是否显著': '是' if p_value < 0.05 else '否'
        })

        # ========== 4. Friedman检验（针对被试内设计） ==========
        print("\n" + "-" * 70)
        print("4. Friedman检验 (比较三个选项的排名)")
        print("-" * 70)
        txt_lines.append("")
        txt_lines.append("4. Friedman检验 (比较三个选项的排名)")

        # 提取三个选项的排名数据
        option_data = []
        for option in options:
            col_idx = question_cols[option]
            option_data.append(df.iloc[:, col_idx].values)

        # 执行Friedman检验
        friedman_stat, friedman_p = friedmanchisquare(*option_data)

        output = f"\nFriedman统计量: {friedman_stat:.4f}"
        output += f"\np值: {friedman_p:.6f}"
        output += f"\n结论: {'三个选项的排名存在显著差异 (p < 0.05)' if friedman_p < 0.05 else '三个选项的排名无显著差异 (p >= 0.05)'}"

        output_txt = f"\nFriedman统计量: {friedman_stat:.4f}"
        output_txt += f"\np值: {friedman_p:.6f}"
        output_txt += f"\n结论: {'三个选项的排名存在显著差异 (p < 0.05)' if friedman_p < 0.05 else '三个选项的排名无显著差异 (p ≥ 0.05)'}"

        print(output)
        txt_lines.append(output_txt)

        # ========== 5. 事后检验 (Post-hoc Tests) ==========
        print("\n" + "-" * 70)
        print("5. 事后检验: Wilcoxon Signed-Rank Test (Bonferroni 校正)")
        print("-" * 70)
        txt_lines.append("")
        txt_lines.append("5. 事后检验: Wilcoxon Signed-Rank Test (Bonferroni 校正)")

        # Bonferroni校正：α = 0.05 / 3 = 0.0167
        alpha_corrected = 0.05 / 3
        print(f"\nBonferroni校正后的显著性水平: α = 0.05 / 3 = {alpha_corrected:.4f}")
        txt_lines.append(f"\nBonferroni校正后的显著性水平: α = 0.05 / 3 = {alpha_corrected:.4f}")

        # 进行两两比较
        comparisons = [
            ('动态绑定', '控制器'),
            ('动态绑定', '手势'),
            ('控制器', '手势')
        ]

        for comp1, comp2 in comparisons:
            data1 = df.iloc[:, question_cols[comp1]].values
            data2 = df.iloc[:, question_cols[comp2]].values

            # Wilcoxon Signed-Rank Test
            statistic, p_value = wilcoxon(data1, data2)
            is_significant = p_value < alpha_corrected

            output = f"\n{comp1} vs {comp2}:"
            output += f"\n  统计量 = {statistic:.4f}"
            output += f"\n  p值 = {p_value:.6f}"
            output += f"\n  结论: {'显著差异 (p < {:.4f})'.format(alpha_corrected) if is_significant else '无显著差异 (p >= {:.4f})'.format(alpha_corrected)}"

            output_txt = f"\n{comp1} vs {comp2}:"
            output_txt += f"\n  统计量 = {statistic:.4f}"
            output_txt += f"\n  p值 = {p_value:.6f}"
            output_txt += f"\n  结论: {'显著差异 (p < {:.4f})'.format(alpha_corrected) if is_significant else '无显著差异 (p ≥ {:.4f})'.format(alpha_corrected)}"

            print(output)
            txt_lines.append(output_txt)

            # 保存事后检验结果
            all_posthoc_results.append({
                '问题': question_name,
                '比较': f"{comp1} vs {comp2}",
                '检验方法': 'Wilcoxon',
                '统计量': statistic,
                'p值': p_value,
                f'是否显著(alpha={alpha_corrected:.4f})': '是' if is_significant else '否'
            })

        txt_lines.append("")

    # ========== 跨问题比较 ==========
    print("\n\n" + "=" * 70)
    print("跨问题比较：各选项在不同问题中的平均排名")
    print("=" * 70)
    txt_lines.append("\n")
    txt_lines.append("=" * 70)
    txt_lines.append("跨问题比较：各选项在不同问题中的平均排名")
    txt_lines.append("=" * 70)

    # 计算每个选项在三个问题中的平均排名
    cross_comparison = []
    for option in options:
        print(f"\n{option}:")
        txt_lines.append(f"\n{option}:")

        option_ranks = []
        for question_name, question_cols in ranking_questions.items():
            col_idx = question_cols[option]
            rankings = df.iloc[:, col_idx].values
            mean_rank = np.mean(rankings)
            option_ranks.append(mean_rank)

            output = f"  {question_name}: {mean_rank:.4f}"
            print(output)
            txt_lines.append(output)

            cross_comparison.append({
                '选项': option,
                '问题': question_name,
                '平均排名': mean_rank
            })

        # 计算该选项在所有问题中的总平均排名
        overall_mean = np.mean(option_ranks)
        output = f"  总平均排名: {overall_mean:.4f}"
        print(output)
        txt_lines.append(output)

    # ========== 分析说明 ==========
    txt_lines.append("")
    txt_lines.append("=" * 70)
    txt_lines.append("分析说明")
    txt_lines.append("=" * 70)
    txt_lines.append("\n说明：")
    txt_lines.append("  - 排序值范围：1-3，1表示第一名（最喜欢），3表示第三名（最不喜欢）")
    txt_lines.append("  - 平均排名：越小表示该选项越受欢迎")
    txt_lines.append("  - 卡方检验：检验不同选项的排名分布是否存在显著差异")
    txt_lines.append("    * H0（零假设）：不同选项的排名分布相同（无偏好差异）")
    txt_lines.append("    * H1（备择假设）：不同选项的排名分布不同（存在偏好差异）")
    txt_lines.append("    * 显著性水平：α = 0.05")
    txt_lines.append("  - Friedman检验：非参数检验，用于比较三个相关样本（被试内设计）")
    txt_lines.append("    * 检验三个选项的排名是否存在显著差异")
    txt_lines.append("  - 事后检验：Wilcoxon Signed-Rank Test + Bonferroni校正 (α = 0.05/3 = 0.0167)")
    txt_lines.append("    * 在Friedman检验显著后，进行两两比较以确定具体差异")
    txt_lines.append("=" * 70)

    # ========== 保存结果 ==========
    path_manager = PathManager('ranking_questions')
    path_manager.create_output_dir()
    timestamp = AnalysisConfig.get_timestamp()

    # 转换为DataFrame
    summary_df = pd.DataFrame(all_summary_results)
    frequency_df = pd.DataFrame(all_frequency_results)
    chi2_df = pd.DataFrame(all_chi2_results)
    posthoc_df = pd.DataFrame(all_posthoc_results)
    cross_comparison_df = pd.DataFrame(cross_comparison)

    # 1. 保存平均排名统计
    csv_path_summary = path_manager.get_csv_path('ranking_questions', timestamp, 'summary')
    CSVExporter.save_dataframe(summary_df, csv_path_summary, sort_columns=['问题', '选项'])

    # 2. 保存频次分布
    csv_path_frequency = path_manager.get_csv_path('ranking_questions', timestamp, 'frequency')
    CSVExporter.save_dataframe(frequency_df, csv_path_frequency, sort_columns=['问题', '选项'])

    # 3. 保存卡方检验结果
    csv_path_chi2 = path_manager.get_csv_path('ranking_questions', timestamp, 'chi_square')
    CSVExporter.save_dataframe(chi2_df, csv_path_chi2, sort_columns=['问题'])

    # 4. 保存事后检验结果
    csv_path_posthoc = path_manager.get_csv_path('ranking_questions', timestamp, 'posthoc')
    CSVExporter.save_dataframe(posthoc_df, csv_path_posthoc, sort_columns=['问题', '比较'])

    # 5. 保存跨问题比较结果
    csv_path_cross = path_manager.get_csv_path('ranking_questions', timestamp, 'cross_comparison')
    CSVExporter.save_dataframe(cross_comparison_df, csv_path_cross, sort_columns=['选项', '问题'])

    # 6. 保存每个被试的详细排序数据
    participant_data = []
    for idx, row in df.iterrows():
        participant_id = idx + 1
        for question_name, question_cols in ranking_questions.items():
            record = {
                '被试编号': participant_id,
                '问题': question_name
            }
            for option, col_idx in question_cols.items():
                record[option] = row.iloc[col_idx]
            participant_data.append(record)

    participant_df = pd.DataFrame(participant_data)
    csv_path_participant = path_manager.get_csv_path('ranking_questions', timestamp, 'participant_data')
    CSVExporter.save_dataframe(participant_df, csv_path_participant, sort_columns=['被试编号', '问题'])

    # 7. 保存txt报告
    txt_path = os.path.join(path_manager.output_dir, f'ranking_questions_{timestamp}_report.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(txt_lines))
    print(f"\nTXT report saved to: {txt_path}")

    print("\n" + "=" * 70)
    print("分析完成！")
    print("=" * 70)


if __name__ == "__main__":
    analyze_ranking_questions()
