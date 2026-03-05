#!/usr/bin/env python3
"""
分析首次进入有效区间后（HasFirstValid=True），IsInRange从False变True的次数（重新进入次数）
以及在区间外时的偏差统计（越界严重度）。

本脚本不引入任何额外去抖/防抖逻辑：完全使用Unity/Pico官方输入实现产生的原始 IsInRange 跳变结果。

新增：
- OutOfRangeTime（区间外持续时间，秒）
- MeanDeviationTW（时间加权平均超额误差）
- MeanDeviationSample（按采样点平均超额误差，用于对照）
- 对上述各指标按“被试内三条件（C1/C2/C3）”进行 Friedman + 配对 Wilcoxon(Bonferroni) 显著性分析
- 同时增加 FinalInRangeRate（最后一条在区间内的slider样本比例）的显著性分析
"""

import os
import pandas as pd
import numpy as np
import sys
import matplotlib.pyplot as plt
from config import THEME_COLORS

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from analyze_utils import AnalysisConfig, PathManager, DataLoader, Visualizer, CSVExporter

Visualizer.setup_matplotlib()

# ===================== 统计检验（统一非参数 + 常数保护） =====================
from scipy.stats import friedmanchisquare, wilcoxon

def _is_constant(x, eps=1e-12):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return True
    return float(np.nanmax(x) - np.nanmin(x)) <= eps

def _paired_nonparametric_report(data_by_cond, label, alpha=0.05, conditions=('C1','C2','C3')):
    """被试内三条件：Friedman + Wilcoxon(配对) + Bonferroni。自动跳过常数输入。"""
    c1, c2, c3 = [np.asarray(data_by_cond[c], dtype=float) for c in conditions]
    # 常数保护：如果三条件都无方差且数值完全相同，则显著性检验不适用
    if _is_constant(c1) and _is_constant(c2) and _is_constant(c3) and np.allclose(c1, c2, equal_nan=True) and np.allclose(c2, c3, equal_nan=True):
        return (
            f"【统计检验】{label}\n"
            f"  该指标在 C1/C2/C3 中均为常数（无方差且相同），不适用显著性检验。仅报告描述性统计。\n"
        )

    out = []
    out.append(f"【统计检验】{label}")
    # Friedman
    try:
        stat, p = friedmanchisquare(c1, c2, c3)
        out.append(f"  Friedman: chi2={stat:.6f}, p={p:.6g}")
    except Exception as e:
        out.append(f"  Friedman: failed ({e})")
        p = np.nan

    # Post-hoc Wilcoxon
    out.append("  事后检验：Wilcoxon Signed-Rank（配对）+ Bonferroni 校正")
    pairs = [(conditions[0], conditions[1]), (conditions[0], conditions[2]), (conditions[1], conditions[2])]
    alpha_corr = alpha / len(pairs)
    for a, b in pairs:
        xa = np.asarray(data_by_cond[a], dtype=float)
        xb = np.asarray(data_by_cond[b], dtype=float)
        # 若两组完全相同（差值全0），wilcoxon 会报错；此时 p=1
        try:
            if np.allclose(xa, xb, equal_nan=True):
                w_stat, pw = 0.0, 1.0
            else:
                w_stat, pw = wilcoxon(xa, xb, zero_method='wilcox', alternative='two-sided', mode='auto')
            sig = "*" if (pw < alpha_corr) else "n.s."
            out.append(f"    {a} vs {b}: W={w_stat:.6f}, p={pw:.6g} (alpha={alpha_corr:.6g}) -> {sig}")
        except Exception as e:
            out.append(f"    {a} vs {b}: failed ({e})")
    out.append("")
    return "\n".join(out)

# ======================================================================




def analyze_single_csv(file_path):
    """
    分析单个CSV文件，统计每个SliderType在首次进入有效区间后的重新进入次数和偏差（越界严重度）

    重要口径（不引入额外防抖）：
      1) 重新进入次数：首次进入后，IsInRange 从 False -> True 的次数（原始计数）
      2) 超额误差（excess error）：deviation_excess = max(0, |value-opt| - range)
      3) MeanDeviationTW：仅在区间外段，按时间加权的平均超额误差（推荐解释口径）
      4) MeanDeviationSample：仅在区间外点，按采样点均值（对照/审计）
      5) OutOfRangeTime：仅在区间外段，累计持续时间（秒）
      6) panel_end_time 用CSV最后一行 PanelDuration（panel销毁时追加），把最后状态持续到结束纳入时间统计

    Returns:
        list[dict] or None
    """
    try:
        df = pd.read_csv(file_path)

        required_cols = ['IsInRange','SliderType','SliderValue','OptimalValue','RangeValue','PanelDuration']
        if not all(col in df.columns for col in required_cols):
            return None
        if len(df) <= 1:
            return None

        panel_end_time = float(df['PanelDuration'].iloc[-1])
        df = df.iloc[:-1].reset_index(drop=True)

        slider_types = df['SliderType'].dropna().unique()
        results = []

        for slider_type in slider_types:
            type_df = df[df['SliderType'] == slider_type].reset_index(drop=True)
            if len(type_df) == 0:
                continue

            in_range = type_df['IsInRange'].astype(bool).tolist()
            final_in_range = bool(type_df['IsInRange'].astype(bool).iloc[-1])
            first_valid_idx = next((i for i, v in enumerate(in_range) if v), None)

            if first_valid_idx is None:
                # 从未进入：进入后指标不可定义
                results.append({
                    'slider_type': slider_type,
                    'has_first_valid': False,
                    'final_in_range': bool(final_in_range),
                    'reentry_count': 0,
                    'out_of_range_count': 0,
                    'out_of_range_time': 0.0,
                    'max_deviation': np.nan,
                    'mean_deviation_time_weighted': np.nan,
                    'mean_deviation_sample': np.nan,
                })
                continue

            after_df = type_df.iloc[first_valid_idx:].reset_index(drop=True)

            dev = (after_df['SliderValue'] - after_df['OptimalValue']).abs() - after_df['RangeValue']
            dev = dev.clip(lower=0).astype(float).to_numpy()

            t = after_df['PanelDuration'].astype(float).to_numpy()
            inr = after_df['IsInRange'].astype(bool).to_numpy()

            if len(t) == 0:
                continue

            # 扩展到 panel_end_time：最后状态持续到结束
            t_ext = np.append(t, panel_end_time)
            dev_ext = np.append(dev, dev[-1])
            inr_ext = np.append(inr, inr[-1])

            # 1) 原始重新进入次数：首次进入后，False->True 的次数
            reentry_count = 0
            for i in range(1, len(inr)):
                if (not bool(inr[i - 1])) and bool(inr[i]):
                    reentry_count += 1

            # 2) 区间外统计（时间加权）
            out_of_range_count = int((~inr).sum())
            max_dev = float(np.max(dev_ext)) if len(dev_ext) else np.nan
            mean_dev_sample = float(dev[inr == False].mean()) if out_of_range_count > 0 else np.nan

            out_time = 0.0
            area_out = 0.0  # ∫ deviation_excess dt（仅区间外）

            for i in range(len(t_ext) - 1):
                dt = float(t_ext[i + 1] - t_ext[i])
                if dt <= 0:
                    continue
                dev_trap = 0.5 * float(dev_ext[i] + dev_ext[i + 1])
                # 只要该时间段两端任一端在区间外，就视为区间外段（保守并集）
                is_out = (not bool(inr_ext[i])) or (not bool(inr_ext[i + 1]))
                if is_out and dev_trap > 0:
                    out_time += dt
                    area_out += dev_trap * dt

            mean_dev_time_weighted = (area_out / out_time) if out_time > 0 else np.nan

            results.append({
                'slider_type': slider_type,
                'has_first_valid': True,
                'final_in_range': bool(final_in_range),
                'reentry_count': int(reentry_count),
                'out_of_range_count': int(out_of_range_count),
                'out_of_range_time': float(out_time),
                'max_deviation': float(max_dev),
                'mean_deviation_time_weighted': float(mean_dev_time_weighted) if not np.isnan(mean_dev_time_weighted) else np.nan,
                'mean_deviation_sample': float(mean_dev_sample) if not np.isnan(mean_dev_sample) else np.nan,
            })

        return results

    except Exception as e:
        print(f"  Error analyzing file: {e}")
        return None


def _paired_lists_from_wide(wide, conditions=('C1','C2','C3')):
    """从宽表里提取配对样本，返回 (valid_participants, {cond:[...]})"""
    w = wide.copy()
    valid = w.dropna().index.tolist()
    valid.sort()
    out = {}
    for c in conditions:
        out[c] = [float(w.loc[p, c]) for p in valid]
    return valid, out


def load_data():
    """加载所有CSV并返回详细df，以及每个指标的 participant-level 配对数据"""
    data_root = AnalysisConfig.DATA_ROOT
    participant_folders = DataLoader.get_participant_folders()
    if not participant_folders:
        print("Error: No participant folders (P01, P02, etc.) found in data directory")
        return None, None, None

    print("Loading data...")
    print(f"Found participant folders: {', '.join(participant_folders)}")
    print("=" * 60)

    detailed_rows = []

    for participant in participant_folders:
        participant_path = os.path.join(data_root, participant)
        print(f"Processing {participant}...")
        csv_files = [f for f in os.listdir(participant_path) if f.endswith('.csv')]

        for csv_file in csv_files:
            condition, task, handler_index = DataLoader.extract_condition_task_and_handler_from_filename(csv_file)
            if condition is None or task is None or handler_index is None:
                continue

            file_path = os.path.join(participant_path, csv_file)
            results = analyze_single_csv(file_path)
            if not results:
                continue

            for r in results:
                detailed_rows.append({
                    'Participant': participant,
                    'Condition': condition,
                    'Task': task,
                    'HandlerIndex': handler_index,
                    'SliderType': r['slider_type'],
                    'File': csv_file,

                    'HasFirstValid': bool(r['has_first_valid']),
                    'FinalInRange': bool(r.get('final_in_range', False)),
                    'ReentryCount': r['reentry_count'],

                    'OutOfRangeCount': r['out_of_range_count'],
                    'OutOfRangeTime': r['out_of_range_time'],

                    'MaxDeviation': r['max_deviation'],
                    'MeanDeviationTW': r['mean_deviation_time_weighted'],
                    'MeanDeviationSample': r['mean_deviation_sample'],
                })

    df = pd.DataFrame(detailed_rows)
    if df.empty:
        return None, None, None

    print("\n" + "=" * 60)
    print(f"Total slider type records: {len(df)}")
    for c in ['C1','C2','C3']:
        cond_df = df[df['Condition'] == c]
        print(f"  {c}: {len(cond_df)} slider samples, HasFirstValid true = {(cond_df['HasFirstValid']==True).sum()}")
    print("=" * 60)

    # ===== participant-level 聚合（每个 participant × condition 一个值）=====
    metrics = {}

    # 只在 HasFirstValid==True 的样本上定义“首次进入后”的指标
    valid = df[df['HasFirstValid'] == True].copy()

    # FinalInRangeRate：在每个 participant×condition 下，FinalInRange=True 的比例（分母为该条件下出现的 SliderType 样本数）
    total_counts = df.groupby(['Participant','Condition']).size().rename('TotalSliders').reset_index()
    fin_counts = df.groupby(['Participant','Condition'])['FinalInRange'].sum().rename('FinalInRangeSliders').reset_index()
    fin = pd.merge(total_counts, fin_counts, on=['Participant','Condition'], how='left')
    fin['FinalInRangeRate'] = fin['FinalInRangeSliders'] / fin['TotalSliders']
    wide = fin.pivot(index='Participant', columns='Condition', values='FinalInRangeRate')
    participants, paired = _paired_lists_from_wide(wide)
    metrics['FinalInRangeRate'] = {'participants': participants, 'data': paired}

    # ReentryCount：对同一 participant×condition，把所有 slider 的 reentry 次数求和
    g_re = valid.groupby(['Participant','Condition'])['ReentryCount'].sum().reset_index()
    wide = g_re.pivot(index='Participant', columns='Condition', values='ReentryCount')
    participants, paired = _paired_lists_from_wide(wide)
    metrics['ReentryCount'] = {'participants': participants, 'data': paired}

    # OutOfRangeTime：求和（进入后总共在区间外待了多久）
    g_ot = valid.groupby(['Participant','Condition'])['OutOfRangeTime'].sum().reset_index()
    wide = g_ot.pivot(index='Participant', columns='Condition', values='OutOfRangeTime')
    participants, paired = _paired_lists_from_wide(wide)
    metrics['OutOfRangeTime'] = {'participants': participants, 'data': paired}

    # MaxDeviation：进入后“超额误差”的最大值（跨 slider 取 max；如果该participant×condition 在进入后从未出界，则 max=0）
    # 向量化实现：只对 OutOfRangeCount>0 的 slider 取 MaxDeviation 的最大值，否则为0
    tmp_md = valid.copy()
    tmp_md['MaxDeviationFilled'] = tmp_md['MaxDeviation'].where(tmp_md['OutOfRangeCount'] > 0, np.nan)
    g_md = tmp_md.groupby(['Participant','Condition'])['MaxDeviationFilled'].max().fillna(0.0).reset_index()
    g_md = g_md.rename(columns={'MaxDeviationFilled': 'MaxDeviation'})
    wide = g_md.pivot(index='Participant', columns='Condition', values='MaxDeviation')
    participants, paired = _paired_lists_from_wide(wide)
    metrics['MaxDeviation'] = {'participants': participants, 'data': paired}

    # MeanDeviationTW：按“区间外时间”加权的平均超额误差（跨 slider 汇总）
    # MeanDeviationTW_agg = sum(MeanDeviationTW_i * OutOfRangeTime_i) / sum(OutOfRangeTime_i)
    # 说明：这里用向量化groupby计算，避免 DataFrameGroupBy.apply 的 future warning
    tw_num = (valid['MeanDeviationTW'] * valid['OutOfRangeTime']).groupby([valid['Participant'], valid['Condition']]).sum()
    tw_den = valid['OutOfRangeTime'].groupby([valid['Participant'], valid['Condition']]).sum()
    tw = (tw_num / tw_den).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    g_tw = tw.rename('MeanDeviationTW').reset_index().rename(columns={'level_0':'Participant','level_1':'Condition'})
    wide = g_tw.pivot(index='Participant', columns='Condition', values='MeanDeviationTW')
    participants, paired = _paired_lists_from_wide(wide)
    metrics['MeanDeviationTW'] = {'participants': participants, 'data': paired}

    # succ_table：participant×condition 的覆盖与最终达标情况（用于导出/审计）
    has_counts = df.groupby(['Participant','Condition'])['HasFirstValid'].sum().rename('HasFirstValidSliders').reset_index()
    succ_table = pd.merge(fin, has_counts, on=['Participant','Condition'], how='left')

    return df, metrics, succ_table


def _write_desc_stats(f, name_cn, metric_key, df, by_condition=True):
    f.write(f"\n{name_cn}（{metric_key}）\n")
    f.write("-" * 60 + "\n")
    if by_condition:
        for c in ['C1','C2','C3']:
            sub = df[df['Condition'] == c]
            vals = pd.to_numeric(sub[metric_key], errors='coerce').dropna()
            if len(vals) == 0:
                f.write(f"{c}: N=0\n")
                continue
            f.write(f"{c}: N={len(vals)}, mean={vals.mean():.6f}, std={vals.std(ddof=1) if len(vals)>1 else 0:.6f}, median={vals.median():.6f}, min={vals.min():.6f}, max={vals.max():.6f}\n")
    else:
        vals = pd.to_numeric(df[metric_key], errors='coerce').dropna()
        f.write(f"Overall: N={len(vals)}, mean={vals.mean():.6f}, std={vals.std(ddof=1) if len(vals)>1 else 0:.6f}, median={vals.median():.6f}, min={vals.min():.6f}, max={vals.max():.6f}\n")


def plot_out_of_range_time(metrics, output_dir, timestamp):
    """
    绘制各条件的区间外累计时长横向柱形图，带有标准误(SE)误差线
    """
    if 'OutOfRangeTime' not in metrics:
        return

    data = metrics['OutOfRangeTime']['data']
    conditions = ['C1', 'C2', 'C3']
    condition_labels = {
        'C1': 'C1(纯手势)',
        'C2': 'C2(控制器射线)',
        'C3': 'C3(动态绑定)'
    }

    colors = THEME_COLORS[:3]

    fig, ax1 = plt.subplots(figsize=(10, 8))

    y_positions = []
    y_labels = []
    bar_height = 0.5
    gap_between_bars = 0.15

    for i, condition in enumerate(conditions):
        vals = data.get(condition, [])
        if not vals:
            mean_val = 0
            err_val = 0
        else:
            mean_val = np.mean(vals)
            # 计算标准误(SE)用于误差线
            err_val = np.std(vals, ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0

        color = colors[i]
        y_pos = i * (bar_height + gap_between_bars)

        # 绘制带误差线的横向柱形图
        ax1.barh(y_pos, mean_val, height=bar_height, color=color, alpha=0.8, edgecolor='black', linewidth=1.5, xerr=err_val, capsize=8, error_kw={'elinewidth': 1.5, 'capthick': 1.5})

        # 显示数值标签
        if mean_val > 0.01:
            ax1.text(mean_val / 2, y_pos, f"{mean_val:.2f}s", va='center', ha='center', fontsize=11, fontweight='bold', color='black')

        y_positions.append(y_pos)
        y_labels.append(condition_labels[condition])

    ax1.set_yticks(y_positions)
    ax1.set_yticklabels(y_labels, fontsize=12, fontweight='bold')
    ax1.set_xlabel('平均时间(单位：秒)', fontsize=13, fontweight='bold')
    ax1.set_title('区间外累计时长', fontsize=14, fontweight='bold', pad=15)
    ax1.grid(axis='x', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)
    ax1.invert_yaxis()

    max_val = max(
        [(np.mean(data.get(c, [0])) + (np.std(data.get(c, [0]), ddof=1) / np.sqrt(len(data.get(c, [0]))) if len(data.get(c, [0])) > 1 else 0)) for c in conditions],
        default=0
    )
    if max_val > 0:
        ax1.set_xlim(0, max_val * 1.15)

    plt.tight_layout()

    output_file = os.path.join(output_dir, f"out_of_range_time_{timestamp}.png")
    Visualizer.save_figure(output_file, dpi=300)


def plot_max_deviation(metrics, output_dir, timestamp):
    """
    绘制各条件的最大越界幅度横向柱形图，带有标准误(SE)误差线
    """
    if 'MaxDeviation' not in metrics:
        return

    data = metrics['MaxDeviation']['data']
    conditions = ['C1', 'C2', 'C3']
    condition_labels = {
        'C1': 'C1(纯手势)',
        'C2': 'C2(控制器射线)',
        'C3': 'C3(动态绑定)'
    }

    colors = THEME_COLORS[:3]

    fig, ax1 = plt.subplots(figsize=(10, 8))

    y_positions = []
    y_labels = []
    bar_height = 0.5
    gap_between_bars = 0.15

    for i, condition in enumerate(conditions):
        vals = data.get(condition, [])
        if not vals:
            mean_val = 0
            err_val = 0
        else:
            mean_val = np.mean(vals)
            # 计算标准误(SE)用于误差线
            err_val = np.std(vals, ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0

        color = colors[i]
        y_pos = i * (bar_height + gap_between_bars)

        # 绘制带误差线的横向柱形图
        ax1.barh(y_pos, mean_val, height=bar_height, color=color, alpha=0.8, edgecolor='black', linewidth=1.5, xerr=err_val, capsize=8, error_kw={'elinewidth': 1.5, 'capthick': 1.5})

        # 显示数值标签
        if mean_val > 0.001:
            ax1.text(mean_val / 2, y_pos, f"{mean_val:.3f}", va='center', ha='center', fontsize=11, fontweight='bold', color='black')

        y_positions.append(y_pos)
        y_labels.append(condition_labels[condition])

    ax1.set_yticks(y_positions)
    ax1.set_yticklabels(y_labels, fontsize=12, fontweight='bold')
    ax1.set_xlabel('平均最大越界幅度', fontsize=13, fontweight='bold')
    ax1.set_title('最大越界幅度', fontsize=14, fontweight='bold', pad=15)
    ax1.grid(axis='x', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)
    ax1.invert_yaxis()

    max_val = max(
        [(np.mean(data.get(c, [0])) + (np.std(data.get(c, [0]), ddof=1) / np.sqrt(len(data.get(c, [0]))) if len(data.get(c, [0])) > 1 else 0)) for c in conditions],
        default=0
    )
    if max_val > 0:
        ax1.set_xlim(0, max_val * 1.15)

    plt.tight_layout()

    output_file = os.path.join(output_dir, f"max_deviation_{timestamp}.png")
    Visualizer.save_figure(output_file, dpi=300)


def save_results(df_detailed, metrics, succ_table, output_dir, timestamp):
    print("\nSaving detailed CSV...")
    detailed_csv_path = os.path.join(output_dir, f"reentry_count_{timestamp}_detailed.csv")
    CSVExporter.save_dataframe(df_detailed, detailed_csv_path)

    # summary（按 Condition）
    summary_rows = []
    for c in ['C1','C2','C3']:
        cond_all = df_detailed[df_detailed['Condition'] == c]
        cond_valid = cond_all[cond_all['HasFirstValid'] == True]

        # reentry（原始）
        re_sum = int(cond_valid['ReentryCount'].sum()) if len(cond_valid) else 0
        re_mean = float(cond_valid['ReentryCount'].mean()) if len(cond_valid) else np.nan

        # out-of-range (首次进入后)
        out_any = cond_valid[cond_valid['OutOfRangeCount'] > 0]
        max_dev = float(out_any['MaxDeviation'].max()) if len(out_any) else 0.0
        mean_tw = float(out_any['MeanDeviationTW'].mean()) if len(out_any) else 0.0

        # out_of_range_time（总时长）
        out_time_sum = float(cond_valid['OutOfRangeTime'].sum()) if len(cond_valid) else 0.0
        out_time_mean = float(cond_valid['OutOfRangeTime'].mean()) if len(cond_valid) else np.nan

        summary_rows.append({
            'Condition': c,
            'SliderSamples': int(len(cond_all)),
            'SliderSamples_HasFirstValid': int(len(cond_valid)),
            'ReentryCount_Sum': re_sum,
            'ReentryCount_MeanPerSlider': re_mean,
            'OutOfRangeTime_Sum': out_time_sum,
            'OutOfRangeTime_MeanPerSlider': out_time_mean,
            'MaxDeviation_OverallMax': max_dev,
            'MeanDeviationTW_MeanAcrossOutSamples': mean_tw,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv_path = os.path.join(output_dir, f"reentry_count_{timestamp}_summary.csv")
    CSVExporter.save_dataframe(summary_df, summary_csv_path)

    # ===== statistical analysis =====
    txt_path = os.path.join(output_dir, f"reentry_count_{timestamp}_statistics.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("首次进入后稳定性指标统计与显著性分析（无去抖，原始IsInRange跳变）\n")
        f.write("=" * 80 + "\n\n")

        f.write("一、指标定义\n")
        f.write("-" * 60 + "\n")
        f.write("1) 重新进入次数(ReentryCount)：首次进入有效区间后，IsInRange 由 False->True 的次数（原始计数）\n")
        f.write("2) 超额误差(excess error)：max(0, |SliderValue-OptimalValue| - RangeValue)\n")
        f.write("3) 最大偏差(MaxDeviation)：首次进入后，超额误差的最大值；若进入后从未出界，则为0\n")
        f.write("4) 平均偏差(TW, MeanDeviationTW)：仅在区间外段，按时间加权的平均超额误差；若进入后从未出界，则为0\n")
        f.write("5) 区间外时长(OutOfRangeTime)：首次进入后处于区间外（超额误差>0）的累计持续时间（秒）；若从未出界，则为0\n")
        f.write("6) 最终达标率(FinalInRangeRate)：在该条件下，FinalInRange=True 的 slider 样本比例（反映任务结束时是否仍在区间内）\n\n")

        f.write("二、描述性统计（slider样本层面）\n")
        f.write("-" * 60 + "\n")
        # 只看进入后的指标：HasFirstValid==True
        df_valid = df_detailed[df_detailed['HasFirstValid'] == True].copy()
        _write_desc_stats(f, "重新进入次数", "ReentryCount", df_valid)
        _write_desc_stats(f, "区间外时长(秒)", "OutOfRangeTime", df_valid)

        # 偏差：只在 OutOfRangeCount>0 的样本才非0，但这里依然展示全部（未出界会是0或NaN）
        _write_desc_stats(f, "最大超额偏差", "MaxDeviation", df_valid)
        _write_desc_stats(f, "平均超额偏差(TW)", "MeanDeviationTW", df_valid)
        _write_desc_stats(f, "平均超额偏差(采样点)", "MeanDeviationSample", df_valid)

        f.write("\n三、显著性分析（participant-level，被试内 C1/C2/C3）\n")
        f.write("-" * 60 + "\n")
        f.write("主效应：Friedman；事后：配对 Wilcoxon + Bonferroni（alpha=0.05/3=0.0167）\n\n")

        # 逐指标分析
        metric_labels = {
            'FinalInRangeRate': "最终达标率(FinalInRangeRate, 最后一条在区间内)",
            'ReentryCount': "重新进入次数(ReentryCount)",
            'OutOfRangeTime': "区间外时长(OutOfRangeTime)",
            'MaxDeviation': "最大超额偏差(MaxDeviation)",
            'MeanDeviationTW': "平均超额偏差(TW, MeanDeviationTW)",
        }

        for key, label in metric_labels.items():
            if key not in metrics:
                continue
            data = metrics[key]['data']
            n = len(metrics[key]['participants'])
            f.write("=" * 60 + "\n")
            f.write(f"{label}\n")
            f.write(f"配对样本量 N={n}（仅包含三条件均有该participant-level值的被试）\n")
            for c in ['C1','C2','C3']:
                arr = np.array(data[c], dtype=float)
                f.write(f"  {c}: mean={arr.mean():.6f}, std={arr.std(ddof=1) if len(arr)>1 else 0:.6f}, median={np.median(arr):.6f}\n")
            f.write("\n")
            # 统计检验（Friedman/ANOVA + 事后检验，输出中文报告）
            f.write(_paired_nonparametric_report(data, f"{label} (C1/C2/C3)", alpha=0.05, conditions=['C1','C2','C3']))
            f.write("\n\n")

        # 附：slider层面的覆盖/达标情况（便于解释 FinalInRangeRate / HasFirstValid）
        f.write("\n四、补充：slider层面覆盖与最终达标情况\n")
        f.write("-" * 60 + "\n")
        for c in ['C1','C2','C3']:
            sub = df_detailed[df_detailed['Condition'] == c]
            total = len(sub)
            has_first = int(sub['HasFirstValid'].sum())
            final_in = int(sub['FinalInRange'].sum())
            f.write(f"{c}: slider总数={total}, HasFirstValid=True={has_first}, FinalInRange=True={final_in}\n")

    print("\nGenerating visualization chart...")
    plot_out_of_range_time(metrics, output_dir, timestamp)
    plot_max_deviation(metrics, output_dir, timestamp)

    print(f"  Detailed CSV saved to: {detailed_csv_path}")
    print(f"  Summary CSV saved to: {summary_csv_path}")
    print(f"  Statistical results saved to: {txt_path}")


def main():
    timestamp = AnalysisConfig.get_timestamp()
    path_manager = PathManager("reentry_count")
    output_dir = path_manager.create_output_dir()
    print(f"Analysis timestamp: {timestamp}")

    if not PathManager.check_data_root():
        return

    df_detailed, metrics, succ_table = load_data()
    if df_detailed is None:
        print("Error: No data found")
        return

    save_results(df_detailed, metrics, succ_table, output_dir, timestamp)
    print("\nAnalysis completed!")


if __name__ == "__main__":
    main()