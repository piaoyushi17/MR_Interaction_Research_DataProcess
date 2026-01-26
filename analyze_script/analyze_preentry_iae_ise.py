#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
在“首次进入有效区间（FirstValidEntry）”附近，统计误差积分指标：

Phase=Pre-entry（进入前窗口）：
- IAE_pre(W) = ∫_{t=max(t0, entry-W)}^{entry} |e(t)| dt
- ISE_pre(W) = ∫_{t=max(t0, entry-W)}^{entry} e(t)^2 dt

Phase=Post-entry（进入后窗口）：
- IAE_post(W) = ∫_{t=entry}^{min(t_end, entry+W)} |e(t)| dt
- ISE_post(W) = ∫_{t=entry}^{min(t_end, entry+W)} e(t)^2 dt

其中 e(t)=SliderValue-OptimalValue。积分用相邻日志点 PanelDuration 的 dt，梯形法近似。

目的：
- 避免“全程积分/峰值”被不同起点（如 C3 从 0 开始）主导；
- 用进入点附近的固定窗口刻画“接近目标前的收敛代价”和“进入后短时稳定代价”。

输出：
- detailed.csv：每个 CSV×SliderType×Phase×Window 的 IAE/ISE 等
- summary.csv：Participant×Condition×Phase×Window 聚合（IAE/ISE 求和）
- statistics.txt：对每个 Phase×Window×Metric 做 Friedman + Wilcoxon(Bonferroni)

注意：
- 若某 SliderType 从未进入区间（HasFirstValid=False），Pre/Post 指标记为 NaN；
- 若窗口内有效点数 < 2，则 IAE/ISE 记为 0（WindowEffectiveSec=0），并在 n_points 中可见。

运行：
- 放在你的 analyze_script 目录，与 analyze_utils.py 同级，直接运行即可。
"""

import os
import numpy as np
import pandas as pd
import sys

# 让脚本可以 import analyze_utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from analyze_utils import AnalysisConfig, PathManager, DataLoader, CSVExporter
from scipy.stats import friedmanchisquare, wilcoxon

WINDOWS_SEC = [2.0, 1.0, 0.5]  # 你要的三个窗口
PHASES = ["Pre", "Post"]       # 进入前/进入后

# --------------------- 统计检验工具（非参数 + 常数保护） ---------------------
def _is_constant(x, eps=1e-12):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return True
    return float(np.nanmax(x) - np.nanmin(x)) <= eps

def _paired_lists_from_wide(wide_df, conditions=('C1','C2','C3')):
    have_all = wide_df[list(conditions)].dropna()
    out = {c: have_all[c].astype(float).tolist() for c in conditions}
    return have_all.index.tolist(), out

def _paired_nonparametric_report(data_by_cond, label, alpha=0.05, conditions=('C1','C2','C3')):
    c1, c2, c3 = [np.asarray(data_by_cond[c], dtype=float) for c in conditions]
    n = len(c1)
    if n < 6:
        return (f"【统计检验】{label}\n"
                f"  complete-case N={n}（过少），不做显著性检验，仅报告描述统计。\n")
    if (_is_constant(c1) and _is_constant(c2) and _is_constant(c3)
            and np.allclose(c1, c2, equal_nan=True) and np.allclose(c2, c3, equal_nan=True)):
        return (f"【统计检验】{label}\n"
                f"  该指标在 C1/C2/C3 中均为常数（无方差且相同），不适用显著性检验。仅报告描述统计。\n")
    out = [f"【统计检验】{label}"]
    try:
        stat, p = friedmanchisquare(c1, c2, c3)
        out.append(f"  Friedman: chi2={stat:.6f}, p={p:.6g}")
    except Exception as e:
        out.append(f"  Friedman: failed ({e})")
    out.append("  事后检验：Wilcoxon Signed-Rank（配对）+ Bonferroni 校正")
    pairs = [(conditions[0], conditions[1]), (conditions[0], conditions[2]), (conditions[1], conditions[2])]
    alpha_corr = alpha / len(pairs)
    for a, b in pairs:
        xa = np.asarray(data_by_cond[a], dtype=float)
        xb = np.asarray(data_by_cond[b], dtype=float)
        try:
            wstat, wp = wilcoxon(xa, xb, zero_method='wilcox', correction=False,
                                 alternative='two-sided', mode='auto')
            sig = "YES" if wp < alpha_corr else "NO"
            out.append(f"    {a} vs {b}: W={wstat:.6f}, p={wp:.6g}, alpha_corr={alpha_corr:.6g}, significant={sig}")
        except Exception as e:
            out.append(f"    {a} vs {b}: failed ({e})")
    return "\n".join(out) + "\n"

# --------------------- IAE/ISE 核心计算（窗口版） ---------------------
def _trapezoid_integral(t, y):
    if len(t) < 2:
        return 0.0
    dt = np.diff(t)
    y_mid = (y[:-1] + y[1:]) / 2.0
    return float(np.sum(y_mid * dt))

def _compute_window_metrics(d, entry_idx, window_sec, phase):
    """
    d: df_slider 按 PanelDuration 排好序
    entry_idx: 首次进入 in-range 的索引
    phase: "Pre" or "Post"
    """
    t = pd.to_numeric(d['PanelDuration'], errors='coerce').to_numpy()
    v = pd.to_numeric(d['SliderValue'], errors='coerce').to_numpy()
    opt = pd.to_numeric(d['OptimalValue'], errors='coerce').to_numpy()

    entry_time = float(t[entry_idx])
    if phase == "Pre":
        start_time = max(float(t[0]), entry_time - float(window_sec))
        end_time = entry_time
        mask = (t >= start_time) & (t <= end_time)
    else:  # Post
        start_time = entry_time
        end_time = min(float(t[-1]), entry_time + float(window_sec))
        mask = (t >= start_time) & (t <= end_time)

    t_win = t[mask]
    v_win = v[mask]
    opt_win = opt[mask]

    e = v_win - opt_win
    iae = _trapezoid_integral(t_win, np.abs(e))
    ise = _trapezoid_integral(t_win, e**2)
    eff = float(t_win[-1] - t_win[0]) if len(t_win) >= 2 else 0.0
    return entry_time, eff, int(len(t_win)), iae, ise

def analyze_single_csv(file_path, windows_sec=WINDOWS_SEC):
    try:
        df = pd.read_csv(file_path)
    except Exception:
        return []

    needed = {'SliderType','PanelDuration','SliderValue','OptimalValue','IsInRange'}
    if not needed.issubset(set(df.columns)):
        return []

    out = []
    for slider_type, dsl in df.groupby('SliderType'):
        dsl = dsl.sort_values('PanelDuration').reset_index(drop=True)
        inr = dsl['IsInRange'].astype(bool).to_numpy()
        idxs = np.where(inr)[0]
        if len(idxs) == 0:
            # never entered
            for phase in PHASES:
                for w in windows_sec:
                    out.append({
                        'slider_type': str(slider_type),
                        'phase': phase,
                        'window_sec': float(w),
                        'HasFirstValid': False,
                        'EntryTime': np.nan,
                        'WindowEffectiveSec': np.nan,
                        'WindowNPoints': 0,
                        'IAE': np.nan,
                        'ISE': np.nan,
                    })
            continue

        entry_idx = int(idxs[0])
        for phase in PHASES:
            for w in windows_sec:
                entry_time, eff, npts, iae, ise = _compute_window_metrics(dsl, entry_idx, w, phase)
                out.append({
                    'slider_type': str(slider_type),
                    'phase': phase,
                    'window_sec': float(w),
                    'HasFirstValid': True,
                    'EntryTime': entry_time,
                    'WindowEffectiveSec': eff,
                    'WindowNPoints': npts,
                    'IAE': iae,
                    'ISE': ise,
                })
    return out

# --------------------- 全量加载与 participant-level 聚合 ---------------------
def load_data_all():
    data_root = AnalysisConfig.DATA_ROOT
    participant_folders = DataLoader.get_participant_folders()
    if not participant_folders:
        print("Error: No participant folders (P01, P02, etc.) found in data directory")
        return None, None

    detailed_rows = []
    for participant in participant_folders:
        participant_path = os.path.join(data_root, participant)
        try:
            csv_files = [f for f in os.listdir(participant_path) if f.endswith('.csv')]
        except Exception:
            continue

        for csv_file in csv_files:
            condition, task, handler_index = DataLoader.extract_condition_task_and_handler_from_filename(csv_file)
            if condition is None or task is None or handler_index is None:
                continue
            file_path = os.path.join(participant_path, csv_file)
            rows = analyze_single_csv(file_path)
            for r in rows:
                detailed_rows.append({
                    'Participant': participant,
                    'Condition': condition,
                    'Task': task,
                    'HandlerIndex': handler_index,
                    'SliderType': r['slider_type'],
                    'Phase': r['phase'],
                    'WindowSec': r['window_sec'],
                    'HasFirstValid': r['HasFirstValid'],
                    'EntryTime': r['EntryTime'],
                    'WindowEffectiveSec': r['WindowEffectiveSec'],
                    'WindowNPoints': r['WindowNPoints'],
                    'IAE': r['IAE'],
                    'ISE': r['ISE'],
                    'File': csv_file,
                })

    if not detailed_rows:
        return None, None

    df = pd.DataFrame(detailed_rows)

    # participant×condition×phase×window：汇总（IAE/ISE 求和）
    agg = df.groupby(['Participant','Condition','Phase','WindowSec'], as_index=False).agg(
        TotalSliders=('SliderType','count'),
        EnteredSliders=('HasFirstValid', 'sum'),
        IAE_Sum=('IAE', 'sum'),
        ISE_Sum=('ISE', 'sum'),
        WindowEffSec_Mean=('WindowEffectiveSec','mean'),
        WindowNPoints_Mean=('WindowNPoints','mean'),
    )
    # 有效计数（便于审计 NaN）
    valid_counts = df.groupby(['Participant','Condition','Phase','WindowSec']).agg(
        IAE_Valid=('IAE', lambda x: int(x.notna().sum())),
        ISE_Valid=('ISE', lambda x: int(x.notna().sum())),
    ).reset_index()
    agg = agg.merge(valid_counts, on=['Participant','Condition','Phase','WindowSec'], how='left')
    return df, agg

# --------------------- 报告与保存 ---------------------
def _write_desc_by_cond(f, agg, metric_key, phase, window_sec):
    f.write(f"\n【描述统计】{metric_key} @ Phase={phase}, window={window_sec:.3f}s\n")
    f.write("-" * 78 + "\n")
    sub = agg[(agg['Phase'] == phase) & (agg['WindowSec'] == window_sec)]
    for c in ['C1','C2','C3']:
        vals = pd.to_numeric(sub[sub['Condition']==c][metric_key], errors='coerce').dropna()
        if len(vals)==0:
            f.write(f"{c}: N=0\n")
        else:
            f.write(f"{c}: N={len(vals)}, mean={vals.mean():.6f}, std={vals.std(ddof=1) if len(vals)>1 else 0:.6f}, "
                    f"median={vals.median():.6f}, min={vals.min():.6f}, max={vals.max():.6f}\n")

def save_outputs(df_detailed, agg, output_dir, timestamp):
    detailed_path = os.path.join(output_dir, f"entry_iae_ise_{timestamp}_detailed.csv")
    summary_path  = os.path.join(output_dir, f"entry_iae_ise_{timestamp}_summary.csv")
    CSVExporter.save_dataframe(df_detailed, detailed_path)
    CSVExporter.save_dataframe(agg, summary_path)

    stats_path = os.path.join(output_dir, f"entry_iae_ise_{timestamp}_statistics.txt")
    with open(stats_path, "w", encoding="utf-8") as f:
        f.write("Entry-adjacent IAE/ISE（进入前/进入后固定窗口）统计报告\n")
        f.write("=" * 88 + "\n")
        f.write("窗口 W：2.0s / 1.0s / 0.5s\n")
        f.write("Phase=Pre: [max(t0, entry-W), entry]\n")
        f.write("Phase=Post: [entry, min(t_end, entry+W)]\n")
        f.write("误差 e(t)=SliderValue-OptimalValue；IAE=∫|e|dt；ISE=∫e^2 dt（梯形法）\n")
        f.write("participant-level 汇总口径：对同一 Participant×Condition×Phase×Window，跨所有 slider 做 IAE/ISE 求和（Sum）\n\n")

        # 覆盖统计
        f.write("【覆盖统计】EnteredSliders / TotalSliders（按 Phase×Condition×Window）\n")
        f.write("-" * 88 + "\n")
        cov = agg.groupby(['Phase','Condition','WindowSec'], as_index=False).agg(
            Total=('TotalSliders','sum'),
            Entered=('EnteredSliders','sum')
        )
        for phase in PHASES:
            f.write(f"\nPhase={phase}\n")
            for w in sorted(agg['WindowSec'].unique()):
                f.write(f"  window={w:.3f}s\n")
                for c in ['C1','C2','C3']:
                    row = cov[(cov['Phase']==phase) & (cov['WindowSec']==w) & (cov['Condition']==c)]
                    if len(row)==0:
                        continue
                    total=int(row['Total'].iloc[0]); ent=int(row['Entered'].iloc[0])
                    rate = (ent/total) if total>0 else np.nan
                    f.write(f"    {c}: Entered={ent}/{total} ({rate:.4f})\n")

        # 显著性：每个 Phase×Window 各做 IAE/ISE
        for phase in PHASES:
            for w in sorted(agg['WindowSec'].unique()):
                _write_desc_by_cond(f, agg, "IAE_Sum", phase, w)
                wide = agg[(agg['Phase']==phase) & (agg['WindowSec']==w)].pivot(index='Participant', columns='Condition', values='IAE_Sum')
                _, paired = _paired_lists_from_wide(wide)
                f.write(_paired_nonparametric_report(paired, f"IAE_Sum（Phase={phase}, 窗口{w:.3f}s）") + "\n")

                _write_desc_by_cond(f, agg, "ISE_Sum", phase, w)
                wide = agg[(agg['Phase']==phase) & (agg['WindowSec']==w)].pivot(index='Participant', columns='Condition', values='ISE_Sum')
                _, paired = _paired_lists_from_wide(wide)
                f.write(_paired_nonparametric_report(paired, f"ISE_Sum（Phase={phase}, 窗口{w:.3f}s）") + "\n")

        f.write("\n注：若某窗口内 complete-case N 过少或指标为常数，将自动跳过显著性检验。\n")

    print(f"  Detailed CSV saved to: {detailed_path}")
    print(f"  Summary  CSV saved to: {summary_path}")
    print(f"  Statistics saved to: {stats_path}")

def main():
    pm = PathManager("entry_iae_ise")
    out_dir = pm.create_output_dir()
    timestamp = AnalysisConfig.get_timestamp()

    df_detailed, agg = load_data_all()
    if df_detailed is None:
        print("No data loaded. Please check AnalysisConfig.DATA_ROOT and your CSV filenames.")
        return

    save_outputs(df_detailed, agg, out_dir, timestamp)
    print("\nAnalysis completed!")

if __name__ == "__main__":
    main()
