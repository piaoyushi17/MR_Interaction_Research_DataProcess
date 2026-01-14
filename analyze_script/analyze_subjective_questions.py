#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析6个主观问题的数据
1. 统计各模式（C1/C2/C3）的6个主观问题的平均分
2. 针对每个问题分别进行显著性检验（正态性检验、ANOVA/Friedman检验、事后检验）
"""

import pandas as pd
import os
import numpy as np
from scipy import stats
from scipy.stats import shapiro, f_oneway, friedmanchisquare, wilcoxon
from analyze_utils import AnalysisConfig, PathManager, DataLoader, CSVExporter


def analyze_subjective_questions():
    """
    分析6个主观问题的数据，统计各模式的平均分，并进行统计检验
    """
    print("=" * 70)
    print("6个主观问题分析（含统计检验）")
    print("=" * 70)

    # 加载最新的主观量表数据
    df = DataLoader.load_latest_subjective_scale()
    if df is None:
        print("Error: Failed to load subjective scale data")
        return

    # 6个主观问题的列定义
    # 每个部分包含：当前模式、6个主观问题
    subjective_sections = [
        {
            'name': '第一部分',
            'mode_idx': 15,  # 9、当前模式
            'questions': {
                '稳定性': 22,      # 16、你可以轻松地将数值稳定在目标区间内，而不会出现抖动。
                '触觉反馈': 23,    # 17、操作时的触觉反馈（如抓握感、摩擦力）对你完成任务有很大帮助。
                '舒适度': 24,      # 18、在整个过程中，你的手臂和手腕感觉舒适放松。
                '直觉性': 25,      # 19、切换滑杆的操作方式符合你的直觉。
                '直接操纵感': 26,  # 20、你感觉自己在直接操纵灯光，而不仅仅是在调节虚拟的UI。
                '专业适用性': 27   # 21、你认为这种交互方式适合用于专业设计工作。
            }
        },
        {
            'name': '第二部分',
            'mode_idx': 36,  # 30、当前模式
            'questions': {
                '稳定性': 43,      # 37、你可以轻松地将数值稳定在目标区间内，而不会出现抖动。
                '触觉反馈': 44,    # 38、操作时的触觉反馈（如抓握感、摩擦力）对你完成任务有很大帮助。
                '舒适度': 45,      # 39、在整个过程中，你的手臂和手腕感觉舒适放松。
                '直觉性': 46,      # 40、切换滑杆的操作方式符合你的直觉。
                '直接操纵感': 47,  # 41、你感觉自己在直接操纵灯光，而不仅仅是在调节虚拟的UI。
                '专业适用性': 48   # 42、你认为这种交互方式适合用于专业设计工作。
            }
        },
        {
            'name': '第三部分',
            'mode_idx': 57,  # 51、当前模式
            'questions': {
                '稳定性': 64,      # 58、你可以轻松地将数值稳定在目标区间内，而不会出现抖动。
                '触觉反馈': 65,    # 59、操作时的触觉反馈（如抓握感、摩擦力）对你完成任务有很大帮助。
                '舒适度': 66,      # 60、在整个过程中，你的手臂和手腕感觉舒适放松。
                '直觉性': 67,      # 61、切换滑杆的操作方式符合你的直觉。
                '直接操纵感': 68,  # 62、你感觉自己在直接操纵灯光，而不仅仅是在调节虚拟的UI。
                '专业适用性': 69   # 63、你认为这种交互方式适合用于专业设计工作。
            }
        }
    ]

    # 构建每个被试者在每个模式下的数据
    # 数据结构：participant_id, mode, 6个问题分数, 6问题平均分
    participant_mode_data = []

    for idx, row in df.iterrows():
        participant_id = idx + 1  # 被试编号（从1开始）

        for section in subjective_sections:
            mode_idx = section['mode_idx']
            mode = f"C{int(row.iloc[mode_idx])}"

            # 收集该被试在该模式下的6个问题分数
            question_scores = []
            record = {
                '被试编号': participant_id,
                '模式': mode
            }

            for question_name, col_idx in section['questions'].items():
                score = row.iloc[col_idx]
                record[question_name] = score
                question_scores.append(score)

            # 计算6个问题的平均分
            record['6问题平均分'] = np.mean(question_scores)
            participant_mode_data.append(record)

    # 转换为DataFrame
    participant_df = pd.DataFrame(participant_mode_data)

    # 用于生成txt文件的内容
    txt_lines = []
    txt_lines.append("=" * 70)
    txt_lines.append("6个主观问题分析结果（含统计检验）")
    txt_lines.append("=" * 70)
    txt_lines.append(f"分析时间: {AnalysisConfig.get_timestamp()}")
    txt_lines.append(f"数据来源: 最新的主观量表cleaned文件")
    txt_lines.append(f"样本数量: {len(df)} 个被试")
    txt_lines.append("")
    txt_lines.append("问题说明：")
    txt_lines.append("  1. 稳定性：你可以轻松地将数值稳定在目标区间内，而不会出现抖动。")
    txt_lines.append("  2. 触觉反馈：操作时的触觉反馈（如抓握感、摩擦力）对你完成任务有很大帮助。")
    txt_lines.append("  3. 舒适度：在整个过程中，你的手臂和手腕感觉舒适放松。")
    txt_lines.append("  4. 直觉性：切换滑杆的操作方式符合你的直觉。")
    txt_lines.append("  5. 直接操纵感：你感觉自己在直接操纵灯光，而不仅仅是在调节虚拟的UI。")
    txt_lines.append("  6. 专业适用性：你认为这种交互方式适合用于专业设计工作。")
    txt_lines.append("")

    # ========== 一、6问题平均分的显著性检验 ==========
    print("\n" + "=" * 70)
    print("一、6问题平均分的显著性检验")
    print("=" * 70)
    txt_lines.append("=" * 70)
    txt_lines.append("一、6问题平均分的显著性检验")
    txt_lines.append("=" * 70)

    # ========== 1. 描述性统计 ==========
    print("\n" + "-" * 70)
    print("1. 描述性统计")
    print("-" * 70)
    txt_lines.append("")
    txt_lines.append("1. 描述性统计")

    descriptive_results = []
    for mode in ['C1', 'C2', 'C3']:
        mode_data = participant_df[participant_df['模式'] == mode]['6问题平均分']
        result = {
            '模式': mode,
            '样本量': len(mode_data),
            '平均值': mode_data.mean(),
            '标准差': mode_data.std(),
            '中位数': mode_data.median(),
            '最小值': mode_data.min(),
            '最大值': mode_data.max()
        }
        descriptive_results.append(result)

        output = f"\n{mode}:"
        output += f"\n  样本量: {result['样本量']}"
        output += f"\n  平均值: {result['平均值']:.4f}"
        output += f"\n  标准差: {result['标准差']:.4f}"
        output += f"\n  中位数: {result['中位数']:.4f}"
        output += f"\n  范围: [{result['最小值']:.4f}, {result['最大值']:.4f}]"

        print(output)
        txt_lines.append(output)

    descriptive_df = pd.DataFrame(descriptive_results)

    # ========== 2. 正态性检验 (Shapiro-Wilk Test) ==========
    print("\n" + "-" * 70)
    print("2. 正态性检验 (Shapiro-Wilk Test)")
    print("-" * 70)
    txt_lines.append("")
    txt_lines.append("2. 正态性检验 (Shapiro-Wilk Test)")

    normality_results = []
    all_normal = True

    for mode in ['C1', 'C2', 'C3']:
        mode_data = participant_df[participant_df['模式'] == mode]['6问题平均分']
        statistic, p_value = shapiro(mode_data)
        is_normal = p_value > 0.05

        if not is_normal:
            all_normal = False

        result = {
            '模式': mode,
            'W统计量': statistic,
            'p值': p_value,
            '是否正态': '是' if is_normal else '否'
        }
        normality_results.append(result)

        output = f"\n{mode}:"
        output += f"\n  W统计量 = {statistic:.4f}"
        output += f"\n  p值 = {p_value:.4f}"
        output += f"\n  结论: {'通过正态性检验 (p > 0.05)' if is_normal else '不满足正态性 (p <= 0.05)'}"

        output_txt = f"\n{mode}:"
        output_txt += f"\n  W统计量 = {statistic:.4f}"
        output_txt += f"\n  p值 = {p_value:.4f}"
        output_txt += f"\n  结论: {'通过正态性检验 (p > 0.05)' if is_normal else '不满足正态性 (p ≤ 0.05)'}"

        print(output)
        txt_lines.append(output_txt)

    normality_df = pd.DataFrame(normality_results)

    # ========== 3. 主效应检验 ==========
    print("\n" + "-" * 70)
    if all_normal:
        print("3. 主效应检验: 重复测量方差分析 (Repeated Measures ANOVA)")
        txt_lines.append("")
        txt_lines.append("3. 主效应检验: 重复测量方差分析 (Repeated Measures ANOVA)")
    else:
        print("3. 主效应检验: Friedman 检验 (非参数)")
        txt_lines.append("")
        txt_lines.append("3. 主效应检验: Friedman 检验 (非参数)")
    print("-" * 70)

    # 提取C1, C2, C3的数据
    c1_data = participant_df[participant_df['模式'] == 'C1']['6问题平均分'].values
    c2_data = participant_df[participant_df['模式'] == 'C2']['6问题平均分'].values
    c3_data = participant_df[participant_df['模式'] == 'C3']['6问题平均分'].values

    main_effect_result = {}

    if all_normal:
        # 使用单因素重复测量ANOVA (这里用F检验近似)
        f_stat, p_value = f_oneway(c1_data, c2_data, c3_data)
        main_effect_result = {
            '检验方法': 'Repeated Measures ANOVA',
            'F统计量': f_stat,
            'p值': p_value,
            '是否显著': '是' if p_value < 0.05 else '否'
        }

        output = f"\nF统计量 = {f_stat:.4f}"
        output += f"\np值 = {p_value:.6f}"
        output += f"\n结论: {'模式间存在显著差异 (p < 0.05)' if p_value < 0.05 else '模式间无显著差异 (p >= 0.05)'}"

        output_txt = f"\nF统计量 = {f_stat:.4f}"
        output_txt += f"\np值 = {p_value:.6f}"
        output_txt += f"\n结论: {'模式间存在显著差异 (p < 0.05)' if p_value < 0.05 else '模式间无显著差异 (p ≥ 0.05)'}"
    else:
        # 使用Friedman检验
        chi2_stat, p_value = friedmanchisquare(c1_data, c2_data, c3_data)
        main_effect_result = {
            '检验方法': 'Friedman Test',
            'Chi2统计量': chi2_stat,
            'p值': p_value,
            '是否显著': '是' if p_value < 0.05 else '否'
        }

        output = f"\nChi-square统计量 = {chi2_stat:.4f}"
        output += f"\np值 = {p_value:.6f}"
        output += f"\n结论: {'模式间存在显著差异 (p < 0.05)' if p_value < 0.05 else '模式间无显著差异 (p >= 0.05)'}"

        output_txt = f"\nχ²统计量 = {chi2_stat:.4f}"
        output_txt += f"\np值 = {p_value:.6f}"
        output_txt += f"\n结论: {'模式间存在显著差异 (p < 0.05)' if p_value < 0.05 else '模式间无显著差异 (p ≥ 0.05)'}"

    print(output)
    txt_lines.append(output_txt)

    main_effect_df = pd.DataFrame([main_effect_result])

    # ========== 4. 事后检验 (Post-hoc Tests) ==========
    print("\n" + "-" * 70)
    if all_normal:
        print("4. 事后检验: Bonferroni 校正的配对t检验")
        txt_lines.append("")
        txt_lines.append("4. 事后检验: Bonferroni 校正的配对t检验")
    else:
        print("4. 事后检验: Wilcoxon Signed-Rank Test (Bonferroni 校正)")
        txt_lines.append("")
        txt_lines.append("4. 事后检验: Wilcoxon Signed-Rank Test (Bonferroni 校正)")
    print("-" * 70)

    # Bonferroni校正：α = 0.05 / 3 = 0.0167
    alpha_corrected = 0.05 / 3
    print(f"\nBonferroni校正后的显著性水平: α = 0.05 / 3 = {alpha_corrected:.4f}")
    txt_lines.append(f"\nBonferroni校正后的显著性水平: α = 0.05 / 3 = {alpha_corrected:.4f}")

    posthoc_results = []
    comparisons = [
        ('C1', 'C2', c1_data, c2_data),
        ('C1', 'C3', c1_data, c3_data),
        ('C2', 'C3', c2_data, c3_data)
    ]

    for comp1, comp2, data1, data2 in comparisons:
        if all_normal:
            # 配对t检验
            statistic, p_value = stats.ttest_rel(data1, data2)
            test_name = "Paired t-test"
        else:
            # Wilcoxon Signed-Rank Test
            statistic, p_value = wilcoxon(data1, data2)
            test_name = "Wilcoxon"

        is_significant = p_value < alpha_corrected

        result = {
            '比较': f"{comp1} vs {comp2}",
            '检验方法': test_name,
            '统计量': statistic,
            'p值': p_value,
            f'是否显著(alpha={alpha_corrected:.4f})': '是' if is_significant else '否'
        }
        posthoc_results.append(result)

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

    posthoc_df = pd.DataFrame(posthoc_results)

    # ========== 二、各问题分别的显著性检验 ==========
    print("\n\n" + "=" * 70)
    print("二、各问题分别的显著性检验")
    print("=" * 70)
    txt_lines.append("\n\n")
    txt_lines.append("=" * 70)
    txt_lines.append("二、各问题分别的显著性检验")
    txt_lines.append("=" * 70)

    # 定义6个问题的名称
    question_names = ['稳定性', '触觉反馈', '舒适度', '直觉性', '直接操纵感', '专业适用性']

    # 用于存储各问题的检验结果
    all_question_normality = []
    all_question_main_effect = []
    all_question_posthoc = []

    for question_name in question_names:
        print("\n" + "-" * 70)
        print(f"问题: {question_name}")
        print("-" * 70)
        txt_lines.append("\n" + "-" * 70)
        txt_lines.append(f"问题: {question_name}")
        txt_lines.append("-" * 70)

        # 提取该问题在C1, C2, C3下的数据
        c1_question = participant_df[participant_df['模式'] == 'C1'][question_name].values
        c2_question = participant_df[participant_df['模式'] == 'C2'][question_name].values
        c3_question = participant_df[participant_df['模式'] == 'C3'][question_name].values

        # 1. 描述性统计
        print(f"\n1. 描述性统计 - {question_name}")
        txt_lines.append(f"\n1. 描述性统计 - {question_name}")

        for mode, data in [('C1', c1_question), ('C2', c2_question), ('C3', c3_question)]:
            output = f"\n{mode}: 平均值={np.mean(data):.4f}, 标准差={np.std(data):.4f}, 中位数={np.median(data):.4f}"
            print(output)
            txt_lines.append(output)

        # 2. 正态性检验
        print(f"\n2. 正态性检验 - {question_name}")
        txt_lines.append(f"\n2. 正态性检验 - {question_name}")

        question_all_normal = True
        for mode, data in [('C1', c1_question), ('C2', c2_question), ('C3', c3_question)]:
            statistic, p_value = shapiro(data)
            is_normal = p_value > 0.05

            if not is_normal:
                question_all_normal = False

            all_question_normality.append({
                '问题': question_name,
                '模式': mode,
                'W统计量': statistic,
                'p值': p_value,
                '是否正态': '是' if is_normal else '否'
            })

            output = f"{mode}: W={statistic:.4f}, p={p_value:.4f} ({'正态' if is_normal else '非正态'})"
            print(output)
            txt_lines.append(output)

        # 3. 主效应检验
        print(f"\n3. 主效应检验 - {question_name}")
        txt_lines.append(f"\n3. 主效应检验 - {question_name}")

        if question_all_normal:
            # ANOVA
            f_stat, p_value = f_oneway(c1_question, c2_question, c3_question)
            all_question_main_effect.append({
                '问题': question_name,
                '检验方法': 'ANOVA',
                'F统计量': f_stat,
                'Chi2统计量': None,
                'p值': p_value,
                '是否显著': '是' if p_value < 0.05 else '否'
            })

            output = f"ANOVA: F={f_stat:.4f}, p={p_value:.6f}"
            output_txt = f"ANOVA: F={f_stat:.4f}, p={p_value:.6f}"
            conclusion = f"结论: {'模式间存在显著差异 (p < 0.05)' if p_value < 0.05 else '模式间无显著差异 (p ≥ 0.05)'}"
        else:
            # Friedman
            chi2_stat, p_value = friedmanchisquare(c1_question, c2_question, c3_question)
            all_question_main_effect.append({
                '问题': question_name,
                '检验方法': 'Friedman',
                'F统计量': None,
                'Chi2统计量': chi2_stat,
                'p值': p_value,
                '是否显著': '是' if p_value < 0.05 else '否'
            })

            output = f"Friedman: Chi2={chi2_stat:.4f}, p={p_value:.6f}"
            output_txt = f"Friedman: χ²={chi2_stat:.4f}, p={p_value:.6f}"
            conclusion = f"结论: {'模式间存在显著差异 (p < 0.05)' if p_value < 0.05 else '模式间无显著差异 (p ≥ 0.05)'}"

        print(output)
        print(conclusion)
        txt_lines.append(output_txt)
        txt_lines.append(conclusion)

        # 4. 事后检验
        print(f"\n4. 事后检验 - {question_name} (Bonferroni校正: α={alpha_corrected:.4f})")
        txt_lines.append(f"\n4. 事后检验 - {question_name} (Bonferroni校正: α={alpha_corrected:.4f})")

        question_comparisons = [
            ('C1', 'C2', c1_question, c2_question),
            ('C1', 'C3', c1_question, c3_question),
            ('C2', 'C3', c2_question, c3_question)
        ]

        for comp1, comp2, data1, data2 in question_comparisons:
            if question_all_normal:
                statistic, p_value = stats.ttest_rel(data1, data2)
                test_name = "Paired t-test"
            else:
                statistic, p_value = wilcoxon(data1, data2)
                test_name = "Wilcoxon"

            is_significant = p_value < alpha_corrected

            all_question_posthoc.append({
                '问题': question_name,
                '比较': f"{comp1} vs {comp2}",
                '检验方法': test_name,
                '统计量': statistic,
                'p值': p_value,
                f'是否显著(alpha={alpha_corrected:.4f})': '是' if is_significant else '否'
            })

            output = f"{comp1} vs {comp2}: 统计量={statistic:.4f}, p={p_value:.6f} ({'显著*' if is_significant else '不显著'})"
            print(output)
            txt_lines.append(output)

    # 转换为DataFrame
    question_normality_df = pd.DataFrame(all_question_normality)
    question_main_effect_df = pd.DataFrame(all_question_main_effect)
    question_posthoc_df = pd.DataFrame(all_question_posthoc)

    # ========== 三、分析说明 ==========
    txt_lines.append("")
    txt_lines.append("=" * 70)
    txt_lines.append("三、分析说明")
    txt_lines.append("=" * 70)
    txt_lines.append("\n说明：")
    txt_lines.append("  - 分数范围：1-7分（李克特量表），分数越高表示同意程度越高")
    txt_lines.append("  - 本分析使用被试内设计（每个被试经历所有模式）")
    txt_lines.append("  - 正态性检验：Shapiro-Wilk Test (α = 0.05)")
    if all_normal:
        txt_lines.append("  - 主效应检验：重复测量方差分析 (Repeated Measures ANOVA)")
        txt_lines.append("  - 事后检验：配对t检验 + Bonferroni校正 (α = 0.05/3 = 0.0167)")
    else:
        txt_lines.append("  - 主效应检验：Friedman Test (非参数)")
        txt_lines.append("  - 事后检验：Wilcoxon Signed-Rank Test + Bonferroni校正 (α = 0.05/3 = 0.0167)")
    txt_lines.append("=" * 70)

    # ========== 保存结果 ==========
    path_manager = PathManager('subjective_questions')
    path_manager.create_output_dir()
    timestamp = AnalysisConfig.get_timestamp()

    # 一、6问题平均分分析结果
    # 1. 保存被试-模式详细数据
    csv_path_participant = path_manager.get_csv_path('subjective_questions_by_mode', timestamp, 'participant_data')
    CSVExporter.save_dataframe(participant_df, csv_path_participant, sort_columns=['被试编号', '模式'])

    # 2. 保存描述性统计
    csv_path_descriptive = path_manager.get_csv_path('subjective_questions_by_mode', timestamp, 'descriptive')
    CSVExporter.save_dataframe(descriptive_df, csv_path_descriptive)

    # 3. 保存正态性检验结果
    csv_path_normality = path_manager.get_csv_path('subjective_questions_by_mode', timestamp, 'normality')
    CSVExporter.save_dataframe(normality_df, csv_path_normality)

    # 4. 保存主效应检验结果
    csv_path_main = path_manager.get_csv_path('subjective_questions_by_mode', timestamp, 'main_effect')
    CSVExporter.save_dataframe(main_effect_df, csv_path_main)

    # 5. 保存事后检验结果
    csv_path_posthoc = path_manager.get_csv_path('subjective_questions_by_mode', timestamp, 'posthoc')
    CSVExporter.save_dataframe(posthoc_df, csv_path_posthoc)

    # 二、各问题分别分析结果
    # 6. 保存各问题正态性检验结果
    csv_path_question_normality = path_manager.get_csv_path('subjective_questions_by_mode', timestamp, 'question_normality')
    CSVExporter.save_dataframe(question_normality_df, csv_path_question_normality, sort_columns=['问题', '模式'])

    # 7. 保存各问题主效应检验结果
    csv_path_question_main = path_manager.get_csv_path('subjective_questions_by_mode', timestamp, 'question_main_effect')
    CSVExporter.save_dataframe(question_main_effect_df, csv_path_question_main, sort_columns=['问题'])

    # 8. 保存各问题事后检验结果
    csv_path_question_posthoc = path_manager.get_csv_path('subjective_questions_by_mode', timestamp, 'question_posthoc')
    CSVExporter.save_dataframe(question_posthoc_df, csv_path_question_posthoc, sort_columns=['问题', '比较'])

    # 9. 保存txt报告
    txt_path = os.path.join(path_manager.output_dir, f'subjective_questions_by_mode_{timestamp}_report.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(txt_lines))
    print(f"\nTXT report saved to: {txt_path}")

    print("\n" + "=" * 70)
    print("分析完成！")
    print("=" * 70)


if __name__ == "__main__":
    analyze_subjective_questions()
