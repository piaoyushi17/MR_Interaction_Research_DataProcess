#!/usr/bin/env python3
"""
分析脚本的共同工具模块
提供配置管理、路径管理、数据加载、可视化工具和CSV导出功能
"""

import os
import pandas as pd
import re
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
from scipy.stats import shapiro, f_oneway, friedmanchisquare, wilcoxon, ttest_rel, kruskal, mannwhitneyu, ttest_ind


class AnalysisConfig:
    """分析配置管理"""
    DATA_ROOT = r"E:\ExperimentData\DataLogger"
    EXPERIMENT_DATA_ROOT = r"E:\ExperimentData"
    OUTPUT_ROOT = r"E:\DataProcess\output"

    # 是否显示matplotlib交互式窗口（弹出图片）
    # True: 运行后会弹出图片窗口，可以交互式查看、缩放、保存
    # False: 只保存图片到文件，不显示窗口
    SHOW_PLOTS = False

    @staticmethod
    def get_timestamp():
        """生成时间戳"""
        return datetime.now().strftime("%Y%m%d_%H%M%S")


class PathManager:
    """路径管理"""
    def __init__(self, output_subdir):
        """
        初始化路径管理器

        Args:
            output_subdir: 输出子文件夹名称（如 'panel_duration'）
        """
        self.output_dir = os.path.join(AnalysisConfig.OUTPUT_ROOT, output_subdir)

    def create_output_dir(self):
        """创建输出文件夹"""
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir, exist_ok=True)
            print(f"Created output directory: {self.output_dir}")
        return self.output_dir

    def get_csv_path(self, prefix, timestamp, suffix="detailed"):
        """
        生成CSV文件路径

        Args:
            prefix: 文件名前缀
            timestamp: 时间戳
            suffix: 文件名后缀（如 'detailed' 或 'summary'）

        Returns:
            完整的CSV文件路径
        """
        filename = f"{prefix}_{timestamp}_{suffix}.csv"
        return os.path.join(self.output_dir, filename)

    def get_png_path(self, prefix, timestamp, suffix=""):
        """
        生成PNG文件路径

        Args:
            prefix: 文件名前缀
            timestamp: 时间戳
            suffix: 可选的后缀（如 '_no_outliers'）

        Returns:
            完整的PNG文件路径
        """
        filename = f"{prefix}_{timestamp}{suffix}.png"
        return os.path.join(self.output_dir, filename)

    @staticmethod
    def check_data_root():
        """
        检查数据根目录是否存在

        Returns:
            True if exists, False otherwise
        """
        if not os.path.exists(AnalysisConfig.DATA_ROOT):
            print(f"Error: Data folder not found: {AnalysisConfig.DATA_ROOT}")
            return False
        return True


class DataLoader:
    """数据加载工具"""

    @staticmethod
    def get_participant_folders():
        """
        检测所有P开头的参与者文件夹（只匹配P##格式，不包含副本等）

        Returns:
            排序后的参与者文件夹列表
        """
        data_root = AnalysisConfig.DATA_ROOT
        all_folders = os.listdir(data_root)
        participant_folders = sorted([f for f in all_folders
                                     if os.path.isdir(os.path.join(data_root, f))
                                     and re.match(r'^P\d+$', f)])
        return participant_folders

    @staticmethod
    def get_latest_file_by_pattern(directory, pattern):
        """
        根据文件名模式查找最新的文件（基于文件名中的时间戳）

        Args:
            directory: 文件所在目录
            pattern: 文件名模式（正则表达式）

        Returns:
            最新文件的完整路径，如果没有找到则返回 None
        """
        if not os.path.exists(directory):
            print(f"Error: Directory not found: {directory}")
            return None

        # 获取所有匹配的文件
        all_files = os.listdir(directory)
        matched_files = [f for f in all_files if re.match(pattern, f)]

        if not matched_files:
            print(f"Error: No files matching pattern '{pattern}' in {directory}")
            return None

        # 按文件名排序（因为时间戳在文件名中，直接字符串排序即可）
        matched_files.sort(reverse=True)
        latest_file = matched_files[0]

        return os.path.join(directory, latest_file)

    @staticmethod
    def load_latest_subjective_scale():
        """
        加载最新的主观量表cleaned数据

        Returns:
            pandas DataFrame 或 None（如果加载失败）
        """
        pattern = r'主观量表_cleaned_\d{8}_\d{6}\.xlsx'
        latest_file = DataLoader.get_latest_file_by_pattern(
            AnalysisConfig.EXPERIMENT_DATA_ROOT,
            pattern
        )

        if latest_file is None:
            return None

        print(f"Loading: {latest_file}")
        try:
            df = pd.read_excel(latest_file)
            print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
            return df
        except Exception as e:
            print(f"Error loading file: {e}")
            return None

    @staticmethod
    def extract_condition_from_filename(filename):
        """
        从文件名中提取C条件
        例如: 10_19_175258_C3_T1_0.csv -> C3

        Args:
            filename: CSV文件名

        Returns:
            条件字符串（如 'C3'）或 None
        """
        c_match = re.search(r'_C(\d+)_', filename)
        return f"C{c_match.group(1)}" if c_match else None

    @staticmethod
    def extract_condition_and_handler_from_filename(filename):
        """
        从文件名中提取C条件和HandlerIndex
        例如: 10_19_175258_C3_T1_0.csv -> (C3, H0)

        Args:
            filename: CSV文件名

        Returns:
            (condition, handler_index) 元组
        """
        c_match = re.search(r'_C(\d+)_', filename)
        h_match = re.search(r'_(\d+)\.csv$', filename)

        condition = f"C{c_match.group(1)}" if c_match else None
        handler_index = f"H{h_match.group(1)}" if h_match else None

        return condition, handler_index

    @staticmethod
    def extract_condition_task_and_handler_from_filename(filename):
        """
        从文件名中提取C条件、Task和HandlerIndex
        例如: 10_19_175258_C3_T1_0.csv -> (C3, T1, H0)

        Args:
            filename: CSV文件名

        Returns:
            (condition, task, handler_index) 元组
        """
        c_match = re.search(r'_C(\d+)_', filename)
        t_match = re.search(r'_T(\d+)_', filename)
        h_match = re.search(r'_(\d+)\.csv$', filename)

        condition = f"C{c_match.group(1)}" if c_match else None
        task = f"T{t_match.group(1)}" if t_match else None
        handler_index = f"H{h_match.group(1)}" if h_match else None

        return condition, task, handler_index


class Visualizer:
    """可视化工具"""

    @staticmethod
    def setup_matplotlib():
        """配置matplotlib支持中文"""
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False

    @staticmethod
    def adjust_color_brightness(hex_color, factor):
        """
        调整颜色的亮度

        Args:
            hex_color: 十六进制颜色代码（如 '#FF5733'）
            factor: 亮度调整因子（> 1.0 变亮，< 1.0 变暗）

        Returns:
            调整后的十六进制颜色代码
        """
        hex_color = hex_color.lstrip('#')
        r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)

        if factor > 1.0:
            # 变亮：向255靠近
            r = int(r + (255 - r) * (factor - 1.0))
            g = int(g + (255 - g) * (factor - 1.0))
            b = int(b + (255 - b) * (factor - 1.0))
        else:
            # 变暗：直接乘以因子
            r = int(r * factor)
            g = int(g * factor)
            b = int(b * factor)

        r, g, b = max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))
        return f'#{r:02x}{g:02x}{b:02x}'

    @staticmethod
    def save_figure(output_path, dpi=300, show=None):
        """
        保存当前matplotlib图表

        Args:
            output_path: 输出文件路径
            dpi: 图像分辨率
            show: 是否显示图表（None则使用AnalysisConfig.SHOW_PLOTS配置）
        """
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white')
        print(f"PNG saved to: {output_path}")

        # 如果没有指定show参数，使用配置文件的设置
        if show is None:
            show = AnalysisConfig.SHOW_PLOTS

        if show:
            plt.show()


class CSVExporter:
    """CSV导出工具"""

    @staticmethod
    def save_dataframe(df, output_path, sort_columns=None):
        """
        保存DataFrame到CSV文件

        Args:
            df: 要保存的DataFrame
            output_path: 输出文件路径
            sort_columns: 可选的排序列（列表或字符串）
        """
        if sort_columns:
            df = df.sort_values(sort_columns)
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"CSV saved to: {output_path}")


class StatisticalAnalyzer:
    """
    统计分析工具类

    提供描述性统计、正态性检验、主效应检验、事后检验等功能。
    所有方法都返回计算结果和格式化的文本输出。
    """

    DEFAULT_CONDITIONS = ['C1', 'C2', 'C3']

    @staticmethod
    def compute_descriptive_stats(data_dict, conditions=None):
        """
        计算描述性统计

        Args:
            data_dict: {组名: [数据列表], ...}
            conditions: 可选，指定组名顺序，默认使用 ['C1', 'C2', 'C3']

        Returns:
            dict: {
                'results': {组名: {n, mean, std, median, min, max}, ...},
                'text': 格式化的文本输出
            }
        """
        if conditions is None:
            conditions = StatisticalAnalyzer.DEFAULT_CONDITIONS

        results = {}
        text_lines = []

        for group_name in conditions:
            if group_name not in data_dict:
                continue

            data = data_dict[group_name]
            if len(data) == 0:
                continue

            stats = {
                'n': len(data),
                'mean': np.mean(data),
                'std': np.std(data, ddof=1),
                'median': np.median(data),
                'min': np.min(data),
                'max': np.max(data)
            }
            results[group_name] = stats

            text_lines.append(f"\n{group_name}:")
            text_lines.append(f"  样本量: {stats['n']}")
            text_lines.append(f"  平均值: {stats['mean']:.4f}")
            text_lines.append(f"  标准差: {stats['std']:.4f}")
            text_lines.append(f"  中位数: {stats['median']:.4f}")
            text_lines.append(f"  范围: [{stats['min']:.4f}, {stats['max']:.4f}]")

        return {
            'results': results,
            'text': '\n'.join(text_lines)
        }

    @staticmethod
    def test_normality(data_dict, alpha=0.05, conditions=None):
        """
        Shapiro-Wilk 正态性检验

        Args:
            data_dict: {组名: [数据列表], ...}
            alpha: 显著性水平，默认0.05
            conditions: 可选，指定组名顺序

        Returns:
            dict: {
                'results': {组名: {statistic, p_value, is_normal}, ...},
                'all_normal': bool,
                'text': 格式化的文本输出
            }
        """
        if conditions is None:
            conditions = StatisticalAnalyzer.DEFAULT_CONDITIONS

        results = {}
        all_normal = True
        text_lines = []

        for group_name in conditions:
            if group_name not in data_dict:
                continue

            data = data_dict[group_name]
            if len(data) < 3:
                results[group_name] = {
                    'statistic': None,
                    'p_value': None,
                    'is_normal': False
                }
                all_normal = False
                text_lines.append(f"\n{group_name}: 样本量不足，无法进行正态性检验")
                continue

            stat, p_value = shapiro(data)
            is_normal = p_value > alpha

            if not is_normal:
                all_normal = False

            results[group_name] = {
                'statistic': stat,
                'p_value': p_value,
                'is_normal': is_normal
            }

            normal_text = "通过正态性检验 (p > 0.05)" if is_normal else "不满足正态性 (p ≤ 0.05)"
            text_lines.append(f"\n{group_name}:")
            text_lines.append(f"  W统计量 = {stat:.4f}")
            text_lines.append(f"  p值 = {p_value:.4f}")
            text_lines.append(f"  结论: {normal_text}")

        return {
            'results': results,
            'all_normal': all_normal,
            'text': '\n'.join(text_lines)
        }

    @staticmethod
    def perform_main_effect_test(data_dict, use_parametric=True, conditions=None):
        """
        主效应检验（ANOVA / Kruskal-Wallis 或 Friedman）

        Args:
            data_dict: {组名: [数据列表], ...}
            use_parametric: True使用ANOVA，False使用Friedman/Kruskal-Wallis
            conditions: 可选，指定组名顺序

        Returns:
            dict: {
                'method': 'ANOVA' | 'Friedman' | 'Kruskal-Wallis',
                'statistic': float,
                'p_value': float,
                'significant': bool,
                'text': 格式化的文本输出
            }
        """
        if conditions is None:
            conditions = StatisticalAnalyzer.DEFAULT_CONDITIONS

        # 提取数据数组
        data_arrays = [data_dict[c] for c in conditions if c in data_dict]

        # 检查各组数据长度是否相同（用于判断是否可以使用配对检验）
        lengths = [len(arr) for arr in data_arrays]
        equal_lengths = len(set(lengths)) == 1

        text_lines = []

        if use_parametric:
            # 使用ANOVA（独立样本，不要求等长）
            f_stat, p_value = f_oneway(*data_arrays)
            method = 'ANOVA'
            stat_name = 'F统计量'
            result = {
                'method': method,
                'statistic': f_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            }
            text_lines.append(f"\n{stat_name} = {f_stat:.4f}")
        else:
            # 非参数检验：根据数据长度选择 Friedman 或 Kruskal-Wallis
            if equal_lengths:
                # 数据等长，使用Friedman检验（配对）
                chi2_stat, p_value = friedmanchisquare(*data_arrays)
                method = 'Friedman'
                stat_name = 'χ²统计量'
            else:
                # 数据不等长，使用Kruskal-Wallis检验（独立样本）
                chi2_stat, p_value = kruskal(*data_arrays)
                method = 'Kruskal-Wallis'
                stat_name = 'H统计量'
            result = {
                'method': method,
                'statistic': chi2_stat,
                'p_value': p_value,
                'significant': p_value < 0.05
            }
            text_lines.append(f"\n{stat_name} = {chi2_stat:.4f}")

        text_lines.append(f"p值 = {p_value:.6f}")
        sig_text = "模式间存在显著差异 (p < 0.05)" if p_value < 0.05 else "模式间无显著差异 (p ≥ 0.05)"
        text_lines.append(f"结论: {sig_text}")

        result['text'] = '\n'.join(text_lines)
        return result

    @staticmethod
    def perform_pairwise_posthoc(data_dict, use_parametric=True, alpha=0.05, conditions=None):
        """
        Bonferroni 校正的事后两两比较

        Args:
            data_dict: {组名: [数据列表], ...}
            use_parametric: True使用t检验，False使用Wilcoxon/Mann-Whitney
            alpha: 基础显著性水平，默认0.05
            conditions: 可选，指定组名顺序

        Returns:
            dict: {
                'method': 'Paired t-test' | 'Independent t-test' | 'Wilcoxon' | 'Mann-Whitney U',
                'alpha_corrected': float,
                'comparisons': [{comparison, statistic, p_value, significant}, ...],
                'text': 格式化的文本输出
            }
        """
        if conditions is None:
            conditions = StatisticalAnalyzer.DEFAULT_CONDITIONS

        # 生成两两比较组合
        valid_conditions = [c for c in conditions if c in data_dict]
        comparisons_pairs = []
        for i in range(len(valid_conditions)):
            for j in range(i + 1, len(valid_conditions)):
                comparisons_pairs.append((valid_conditions[i], valid_conditions[j]))

        # Bonferroni校正
        alpha_corrected = alpha / len(comparisons_pairs) if comparisons_pairs else alpha

        # 检查各组数据长度是否相同（用于判断是否可以使用配对检验）
        lengths = [len(data_dict[c]) for c in valid_conditions]
        equal_lengths = len(set(lengths)) == 1

        # 根据数据情况选择检验方法
        if use_parametric:
            if equal_lengths:
                method = 'Paired t-test'
            else:
                method = 'Independent t-test'
        else:
            if equal_lengths:
                method = 'Wilcoxon'
            else:
                method = 'Mann-Whitney U'

        comparisons = []
        text_lines = []

        text_lines.append(f"\nBonferroni校正后的显著性水平: α = {alpha:.2f} / {len(comparisons_pairs)} = {alpha_corrected:.4f}")

        for cond1, cond2 in comparisons_pairs:
            data1 = data_dict[cond1]
            data2 = data_dict[cond2]

            if use_parametric:
                if equal_lengths:
                    stat, p_value = ttest_rel(data1, data2)
                else:
                    stat, p_value = ttest_ind(data1, data2)
            else:
                if equal_lengths:
                    stat, p_value = wilcoxon(data1, data2)
                else:
                    stat, p_value = mannwhitneyu(data1, data2, alternative='two-sided')

            is_significant = p_value < alpha_corrected

            comparisons.append({
                'comparison': f'{cond1} vs {cond2}',
                'statistic': stat,
                'p_value': p_value,
                'significant': is_significant
            })

            sig_text = f"显著差异 (p < {alpha_corrected:.4f})" if is_significant else f"无显著差异 (p ≥ {alpha_corrected:.4f})"
            text_lines.append(f"\n{cond1} vs {cond2}:")
            text_lines.append(f"  统计量 = {stat:.4f}")
            text_lines.append(f"  p值 = {p_value:.6f}")
            text_lines.append(f"  结论: {sig_text}")

        return {
            'method': method,
            'alpha_corrected': alpha_corrected,
            'comparisons': comparisons,
            'text': '\n'.join(text_lines)
        }

    @staticmethod
    def full_analysis(data_dict, metric_name, alpha=0.05, conditions=None):
        """
        执行完整的统计分析流程

        包含：描述性统计 → 正态性检验 → 主效应检验 → 事后检验

        Args:
            data_dict: {组名: [数据列表], ...}
            metric_name: 指标名称，用于报告标题
            alpha: 显著性水平，默认0.05
            conditions: 可选，指定组名顺序

        Returns:
            dict: {
                'descriptive': {...},
                'normality': {...},
                'main_effect': {...},
                'posthoc': {...},
                'text': 完整的格式化文本报告
            }
        """
        if conditions is None:
            conditions = StatisticalAnalyzer.DEFAULT_CONDITIONS

        text_lines = []
        text_lines.append(f"\n{'='*60}")
        text_lines.append(f"{metric_name} 统计分析")
        text_lines.append(f"{'='*60}")

        # 1. 描述性统计
        text_lines.append(f"\n1. 描述性统计")
        descriptive = StatisticalAnalyzer.compute_descriptive_stats(data_dict, conditions)
        text_lines.append(descriptive['text'])

        # 2. 正态性检验
        text_lines.append(f"\n2. 正态性检验 (Shapiro-Wilk Test)")
        normality = StatisticalAnalyzer.test_normality(data_dict, alpha, conditions)
        text_lines.append(normality['text'])

        use_parametric = normality['all_normal']

        # 3. 主效应检验
        main_effect = StatisticalAnalyzer.perform_main_effect_test(
            data_dict, use_parametric, conditions
        )
        text_lines.append(f"\n3. 主效应检验: {main_effect['method']}")
        text_lines.append(main_effect['text'])

        # 4. 事后检验
        posthoc = StatisticalAnalyzer.perform_pairwise_posthoc(
            data_dict, use_parametric, alpha, conditions
        )
        text_lines.append(f"\n4. 事后检验: {posthoc['method']} (Bonferroni 校正)")
        text_lines.append(posthoc['text'])

        return {
            'descriptive': descriptive,
            'normality': normality,
            'main_effect': main_effect,
            'posthoc': posthoc,
            'text': '\n'.join(text_lines)
        }
