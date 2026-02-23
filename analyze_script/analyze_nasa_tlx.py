#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析NASA-TLX量表数据
1. 统计各模式（C1/C2/C3）的NASA量表6维度平均分，并进行统计检验
2. 针对NASA-TLX的每个维度（脑力需求、体力需求、时间压力、绩效、努力程度、挫败感）
   分别进行C1/C2/C3的显著性检验（正态性检验、ANOVA/Friedman检验、事后检验）
"""

import pandas as pd
import os
import numpy as np
from scipy import stats
from scipy.stats import shapiro, f_oneway, friedmanchisquare, wilcoxon
from analyze_utils import AnalysisConfig, PathManager, DataLoader, CSVExporter, StatisticalAnalyzer


def _clean_paired(x, y):
    """Remove NaN pairs and return float numpy arrays."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    return x[mask], y[mask]


def _effect_size_r_from_t(t_stat, n):
    """Convert paired t statistic to r (signed). r = t / sqrt(t^2 + df)."""
    try:
        t_stat = float(t_stat)
        n = int(n)
    except Exception:
        return np.nan
    df = n - 1
    if df <= 0 or not np.isfinite(t_stat):
        return np.nan
    denom = np.sqrt(t_stat * t_stat + df)
    if denom == 0:
        return np.nan
    return t_stat / denom


def _effect_size_r_from_wilcoxon_details(details):
    """Effect size r for Wilcoxon signed-rank via normal approximation z/sqrt(n_used)."""
    n = int(details.get('n_used', 0) or 0)
    w_plus = float(details.get('w_plus', np.nan))
    if n <= 0 or not np.isfinite(w_plus):
        return np.nan
    mean_w = n * (n + 1) / 4.0
    sd_w = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sd_w == 0:
        return np.nan
    z = (w_plus - mean_w) / sd_w
    return z / np.sqrt(n)


def _pairwise_effect_sizes(x, y, zero_method='wilcox'):
    """Return (r, r_rb) for paired comparison (direction: x - y)."""
    details = StatisticalAnalyzer.wilcoxon_rank_biserial_details(x, y, zero_method=zero_method)
    r_rb = details.get('r_rb', np.nan)
    r = _effect_size_r_from_wilcoxon_details(details)
    return r, r_rb


def analyze_nasa_tlx():
    """
    分析NASA-TLX量表数据，统计各模式的平均分，并进行统计检验
    """
    print("=" * 70)
    print("NASA-TLX 量表分析（含统计检验）")
    print("=" * 70)

    # 加载最新的主观量表数据
    df = DataLoader.load_latest_subjective_scale()
    if df is None:
        print("Error: Failed to load subjective scale data")
        return

    # NASA-TLX量表的列定义（使用列索引避免编码问题）
    # 每个部分包含：当前模式、脑力需求、体力需求、时间压力、绩效、努力程度、挫败感
    nasa_sections = [
        {
            'name': '第一部分',
            'mode_idx': 15,  # 9、当前模式
            'dimensions': {
                '脑力需求': 16,    # 10、脑力需求
                '体力需求': 17,    # 11、体力需求
                '时间压力': 18,    # 12、时间压力
                '绩效': 19,        # 13、绩效
                '努力程度': 20,    # 14、努力程度
                '挫败感': 21       # 15、挫败感
            }
        },
        {
            'name': '第二部分',
            'mode_idx': 36,  # 30、当前模式
            'dimensions': {
                '脑力需求': 37,    # 31、脑力需求
                '体力需求': 38,    # 32、体力需求
                '时间压力': 39,    # 33、时间压力
                '绩效': 40,        # 34、绩效
                '努力程度': 41,    # 35、努力程度
                '挫败感': 42       # 36、挫败感
            }
        },
        {
            'name': '第三部分',
            'mode_idx': 57,  # 51、当前模式
            'dimensions': {
                '脑力需求': 58,    # 52、脑力需求
                '体力需求': 59,    # 53、体力需求
                '时间压力': 60,    # 54、时间压力
                '绩效': 61,        # 55、绩效
                '努力程度': 62,    # 56、努力程度
                '挫败感': 63       # 57、挫败感
            }
        }
    ]

    # 构建每个被试者在每个模式下的数据
    # 数据结构：participant_id, mode, 6个维度分数, 6维度平均分
    participant_mode_data = []

    for idx, row in df.iterrows():
        participant_id = idx + 1  # 被试编号（从1开始）

        for section in nasa_sections:
            mode_idx = section['mode_idx']
            mode = f"C{int(row.iloc[mode_idx])}"

            # 收集该被试在该模式下的6个维度分数
            dim_scores = []
            record = {
                '被试编号': participant_id,
                '模式': mode
            }

            for dim_name, col_idx in section['dimensions'].items():
                score = row.iloc[col_idx]
                record[dim_name] = score
                dim_scores.append(score)

            # 计算6维度的平均分
            record['NASA-TLX平均分'] = np.mean(dim_scores)
            participant_mode_data.append(record)

    # 转换为DataFrame
    participant_df = pd.DataFrame(participant_mode_data)

    # 用于生成txt文件的内容
    txt_lines = []
    txt_lines.append("=" * 70)
    txt_lines.append("NASA-TLX 量表分析结果（含统计检验）")
    txt_lines.append("=" * 70)
    txt_lines.append(f"分析时间: {AnalysisConfig.get_timestamp()}")
    txt_lines.append(f"数据来源: 最新的主观量表cleaned文件")
    txt_lines.append(f"样本数量: {len(df)} 个被试")
    txt_lines.append("")

    # ========== 一、6维度平均分的显著性检验 ==========
    print("\n" + "=" * 70)
    print("一、6维度平均分的显著性检验")
    print("=" * 70)
    txt_lines.append("=" * 70)
    txt_lines.append("一、6维度平均分的显著性检验")
    txt_lines.append("=" * 70)

    # ========== 1. 描述性统计 ==========
    print("\n" + "-" * 70)
    print("1. 描述性统计")
    print("-" * 70)
    txt_lines.append("")
    txt_lines.append("1. 描述性统计")

    descriptive_results = []
    for mode in ['C1', 'C2', 'C3']:
        mode_data = participant_df[participant_df['模式'] == mode]['NASA-TLX平均分']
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
        mode_data = participant_df[participant_df['模式'] == mode]['NASA-TLX平均分']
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
    c1_data = participant_df[participant_df['模式'] == 'C1']['NASA-TLX平均分'].values
    c2_data = participant_df[participant_df['模式'] == 'C2']['NASA-TLX平均分'].values
    c3_data = participant_df[participant_df['模式'] == 'C3']['NASA-TLX平均分'].values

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
        kendalls_w = StatisticalAnalyzer.kendalls_w_from_friedman(chi2_stat, n=len(c1_data), k=3)
        main_effect_result = {
            '检验方法': 'Friedman Test',
            'Chi2统计量': chi2_stat,
            "Kendall's W": kendalls_w,
            'p值': p_value,
            '是否显著': '是' if p_value < 0.05 else '否'
        }

        output = f"\nChi-square统计量 = {chi2_stat:.4f}"
        output += f"\nKendall's W = {kendalls_w:.4f}"
        output += f"\np值 = {p_value:.6f}"
        output += f"\n结论: {'模式间存在显著差异 (p < 0.05)' if p_value < 0.05 else '模式间无显著差异 (p >= 0.05)'}"

        output_txt = f"\nχ²统计量 = {chi2_stat:.4f}"
        output_txt += f"\nKendall's W = {kendalls_w:.4f}"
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
        # 清理NaN配剑
        x, y = _clean_paired(data1, data2)

        r_effect = np.nan
        r_rb = np.nan

        if all_normal:
            # 配对t检验
            statistic, p_value = stats.ttest_rel(x, y)
            test_name = "Paired t-test"
            r_effect = _effect_size_r_from_t(statistic, n=len(x))
            _, r_rb = _pairwise_effect_sizes(x, y, zero_method='wilcox')
        else:
            # Wilcoxon Signed-Rank Test
            try:
                statistic, p_value = wilcoxon(x, y)
            except ValueError:
                statistic, p_value = np.nan, np.nan
            test_name = "Wilcoxon"
            r_effect, r_rb = _pairwise_effect_sizes(x, y, zero_method='wilcox')

        is_significant = (p_value < alpha_corrected) if np.isfinite(p_value) else False

        result = {
            '比较': f"{comp1} vs {comp2}",
            '检验方法': test_name,
            '统计量': statistic,
            'p值': p_value,
            'r效应量': r_effect,
            'Rank-biserial r': r_rb,
            f'是否显著(alpha={alpha_corrected:.4f})': '是' if is_significant else '否'
        }
        posthoc_results.append(result)

        output = f"\n{comp1} vs {comp2}:"
        output += f"\n  统计量 = {statistic:.4f}" if np.isfinite(statistic) else f"\n  统计量 = NaN"
        output += f"\n  p值 = {p_value:.6f}" if np.isfinite(p_value) else f"\n  p值 = NaN"
        output += f"\n  Rank-biserial r = {r_rb:.4f}" if np.isfinite(r_rb) else f"\n  Rank-biserial r = NaN"
        output += f"\n  结论: {'显著差异 (p < {:.4f})'.format(alpha_corrected) if is_significant else '无显著差异 (p >= {:.4f})'.format(alpha_corrected)}"

        output_txt = f"\n{comp1} vs {comp2}:"
        output_txt += f"\n  统计量 = {statistic:.4f}" if np.isfinite(statistic) else f"\n  统计量 = NaN"
        output_txt += f"\n  p值 = {p_value:.6f}" if np.isfinite(p_value) else f"\n  p值 = NaN"
        output_txt += f"\n  Rank-biserial r = {r_rb:.4f}" if np.isfinite(r_rb) else f"\n  Rank-biserial r = NaN"
        output_txt += f"\n  结论: {'显著差异 (p < {:.4f})'.format(alpha_corrected) if is_significant else '无显著差异 (p ≥ {:.4f})'.format(alpha_corrected)}"

        print(output)
        txt_lines.append(output_txt)

    posthoc_df = pd.DataFrame(posthoc_results)

    # ========== 5. 各维度分别分析 ==========
    print("\n\n" + "=" * 70)
    print("二、各维度分别的显著性检验")
    print("=" * 70)
    txt_lines.append("\n\n")
    txt_lines.append("=" * 70)
    txt_lines.append("二、各维度分别的显著性检验")
    txt_lines.append("=" * 70)

    # 定义6个维度的名称
    dimension_names = ['脑力需求', '体力需求', '时间压力', '绩效', '努力程度', '挫败感']

    # 用于存储各维度的检验结果
    all_dimension_normality = []
    all_dimension_main_effect = []
    all_dimension_posthoc = []

    for dim_name in dimension_names:
        print("\n" + "-" * 70)
        print(f"维度: {dim_name}")
        print("-" * 70)
        txt_lines.append("\n" + "-" * 70)
        txt_lines.append(f"维度: {dim_name}")
        txt_lines.append("-" * 70)

        # 提取该维度在C1, C2, C3下的数据
        c1_dim = participant_df[participant_df['模式'] == 'C1'][dim_name].values
        c2_dim = participant_df[participant_df['模式'] == 'C2'][dim_name].values
        c3_dim = participant_df[participant_df['模式'] == 'C3'][dim_name].values

        # 5.1 描述性统计
        print(f"\n1. 描述性统计 - {dim_name}")
        txt_lines.append(f"\n1. 描述性统计 - {dim_name}")

        for mode, data in [('C1', c1_dim), ('C2', c2_dim), ('C3', c3_dim)]:
            output = f"\n{mode}: 平均值={np.mean(data):.4f}, 标准差={np.std(data):.4f}, 中位数={np.median(data):.4f}"
            print(output)
            txt_lines.append(output)

        # 5.2 正态性检验
        print(f"\n2. 正态性检验 - {dim_name}")
        txt_lines.append(f"\n2. 正态性检验 - {dim_name}")

        dim_all_normal = True
        for mode, data in [('C1', c1_dim), ('C2', c2_dim), ('C3', c3_dim)]:
            statistic, p_value = shapiro(data)
            is_normal = p_value > 0.05

            if not is_normal:
                dim_all_normal = False

            all_dimension_normality.append({
                '维度': dim_name,
                '模式': mode,
                'W统计量': statistic,
                'p值': p_value,
                '是否正态': '是' if is_normal else '否'
            })

            output = f"{mode}: W={statistic:.4f}, p={p_value:.4f} ({'正态' if is_normal else '非正态'})"
            print(output)
            txt_lines.append(output)

        # 5.3 主效应检验
        print(f"\n3. 主效应检验 - {dim_name}")
        txt_lines.append(f"\n3. 主效应检验 - {dim_name}")

        if dim_all_normal:
            # ANOVA
            f_stat, p_value = f_oneway(c1_dim, c2_dim, c3_dim)
            all_dimension_main_effect.append({
                '维度': dim_name,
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
            chi2_stat, p_value = friedmanchisquare(c1_dim, c2_dim, c3_dim)
            kendalls_w = StatisticalAnalyzer.kendalls_w_from_friedman(chi2_stat, n=len(c1_dim), k=3)
            all_dimension_main_effect.append({
                '维度': dim_name,
                '检验方法': 'Friedman',
                'F统计量': None,
                'Chi2统计量': chi2_stat,
                "Kendall's W": kendalls_w,
                'p值': p_value,
                '是否显著': '是' if p_value < 0.05 else '否'
            })

            output = f"Friedman: Chi2={chi2_stat:.4f}, Kendall's W={kendalls_w:.4f}, p={p_value:.6f}"
            output_txt = f"Friedman: χ²={chi2_stat:.4f}, Kendall's W={kendalls_w:.4f}, p={p_value:.6f}"
            conclusion = f"结论: {'模式间存在显著差异 (p < 0.05)' if p_value < 0.05 else '模式间无显著差异 (p ≥ 0.05)'}"

        print(output)
        print(conclusion)
        txt_lines.append(output_txt)
        txt_lines.append(conclusion)

        # 5.4 事后检验
        print(f"\n4. 事后检验 - {dim_name} (Bonferroni校正: α={alpha_corrected:.4f})")
        txt_lines.append(f"\n4. 事后检验 - {dim_name} (Bonferroni校正: α={alpha_corrected:.4f})")

        dim_comparisons = [
            ('C1', 'C2', c1_dim, c2_dim),
            ('C1', 'C3', c1_dim, c3_dim),
            ('C2', 'C3', c2_dim, c3_dim)
        ]

        for comp1, comp2, data1, data2 in dim_comparisons:
            x, y = _clean_paired(data1, data2)

            r_effect = np.nan
            r_rb = np.nan

            if dim_all_normal:
                statistic, p_value = stats.ttest_rel(x, y)
                test_name = "Paired t-test"
                r_effect = _effect_size_r_from_t(statistic, n=len(x))
                _, r_rb = _pairwise_effect_sizes(x, y, zero_method='wilcox')
            else:
                try:
                    statistic, p_value = wilcoxon(x, y)
                except ValueError:
                    statistic, p_value = np.nan, np.nan
                test_name = "Wilcoxon"
                r_effect, r_rb = _pairwise_effect_sizes(x, y, zero_method='wilcox')

            is_significant = (p_value < alpha_corrected) if np.isfinite(p_value) else False

            all_dimension_posthoc.append({
                '维度': dim_name,
                '比较': f"{comp1} vs {comp2}",
                '检验方法': test_name,
                '统计量': statistic,
                'p值': p_value,
                'r效应量': r_effect,
                'Rank-biserial r': r_rb,
                f'是否显著(alpha={alpha_corrected:.4f})': '是' if is_significant else '否'
            })

            output = (
                f"{comp1} vs {comp2}: "
                f"统计量={statistic:.4f}, p={p_value:.6f}, "
                f"Rank-biserial r={r_rb:.4f} "
                f"({'显著*' if is_significant else '不显著'})"
            )
            print(output)
            txt_lines.append(output)

    # 转换为DataFrame
    dimension_normality_df = pd.DataFrame(all_dimension_normality)
    dimension_main_effect_df = pd.DataFrame(all_dimension_main_effect)
    dimension_posthoc_df = pd.DataFrame(all_dimension_posthoc)

    # ========== 6. 汇总说明 ==========
    txt_lines.append("")
    txt_lines.append("=" * 70)
    txt_lines.append("三、分析说明")
    txt_lines.append("=" * 70)
    txt_lines.append("\n说明：")
    txt_lines.append("  - NASA-TLX分数范围：0-20分，分数越高表示负荷越大")
    txt_lines.append("  - 本分析使用被试内设计（每个被试经历所有模式）")
    txt_lines.append("  - 正态性检验：Shapiro-Wilk Test (α = 0.05)")
    if all_normal:
        txt_lines.append("  - 主效应检验：重复测量方差分析 (Repeated Measures ANOVA)")
        txt_lines.append("  - 事后检验：配对t检验 + Bonferroni校正 (α = 0.05/3 = 0.0167)")
    else:
        txt_lines.append("  - 主效应检验：Friedman Test (非参数) (附带效应量 Kendall's W)")
        txt_lines.append("  - 事后检验：Wilcoxon Signed-Rank Test + Bonferroni校正 (α = 0.05/3 = 0.0167) (附带效应量 Rank-biserial r)")
    txt_lines.append("=" * 70)

    # ========== 保存结果 ==========
    path_manager = PathManager('nasa_tlx')
    path_manager.create_output_dir()
    timestamp = AnalysisConfig.get_timestamp()

    # 一、6维度平均分分析结果
    # 1. 保存被试-模式详细数据
    csv_path_participant = path_manager.get_csv_path('nasa_tlx_by_mode', timestamp, 'participant_data')
    CSVExporter.save_dataframe(participant_df, csv_path_participant, sort_columns=['被试编号', '模式'])

    # 2. 保存描述性统计
    csv_path_descriptive = path_manager.get_csv_path('nasa_tlx_by_mode', timestamp, 'descriptive')
    CSVExporter.save_dataframe(descriptive_df, csv_path_descriptive)

    # 3. 保存正态性检验结果
    csv_path_normality = path_manager.get_csv_path('nasa_tlx_by_mode', timestamp, 'normality')
    CSVExporter.save_dataframe(normality_df, csv_path_normality)

    # 4. 保存主效应检验结果
    csv_path_main = path_manager.get_csv_path('nasa_tlx_by_mode', timestamp, 'main_effect')
    CSVExporter.save_dataframe(main_effect_df, csv_path_main)

    # 5. 保存事后检验结果
    csv_path_posthoc = path_manager.get_csv_path('nasa_tlx_by_mode', timestamp, 'posthoc')
    CSVExporter.save_dataframe(posthoc_df, csv_path_posthoc)

    # 二、各维度分别分析结果
    # 6. 保存各维度正态性检验结果
    csv_path_dim_normality = path_manager.get_csv_path('nasa_tlx_by_mode', timestamp, 'dimension_normality')
    CSVExporter.save_dataframe(dimension_normality_df, csv_path_dim_normality, sort_columns=['维度', '模式'])

    # 7. 保存各维度主效应检验结果
    csv_path_dim_main = path_manager.get_csv_path('nasa_tlx_by_mode', timestamp, 'dimension_main_effect')
    CSVExporter.save_dataframe(dimension_main_effect_df, csv_path_dim_main, sort_columns=['维度'])

    # 8. 保存各维度事后检验结果
    csv_path_dim_posthoc = path_manager.get_csv_path('nasa_tlx_by_mode', timestamp, 'dimension_posthoc')
    CSVExporter.save_dataframe(dimension_posthoc_df, csv_path_dim_posthoc, sort_columns=['维度', '比较'])

    # 9. 保存txt报告
    txt_path = os.path.join(path_manager.output_dir, f'nasa_tlx_by_mode_{timestamp}_report.txt')
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(txt_lines))
    print(f"\nTXT report saved to: {txt_path}")

    print("\n" + "=" * 70)
    print("分析完成！")
    print("=" * 70)


if __name__ == "__main__":
    analyze_nasa_tlx()