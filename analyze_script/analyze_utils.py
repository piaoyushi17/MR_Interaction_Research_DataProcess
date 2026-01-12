#!/usr/bin/env python3
"""
分析脚本的共同工具模块
提供配置管理、路径管理、数据加载、可视化工具和CSV导出功能
"""

import os
import pandas as pd
import re
from datetime import datetime
import matplotlib.pyplot as plt


class AnalysisConfig:
    """分析配置管理"""
    DATA_ROOT = r"E:\ExperimentData\DataLogger"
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
