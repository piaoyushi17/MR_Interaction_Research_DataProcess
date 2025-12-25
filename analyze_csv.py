#!/usr/bin/env python3
"""
CSV数据分析示例脚本

使用方法:
    python analyze_csv.py <csv_file_path>

示例:
    python analyze_csv.py data.csv
"""

import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_csv(file_path):
    """加载CSV文件"""
    try:
        df = pd.read_csv(file_path)
        print(f"成功加载文件: {file_path}")
        print(f"数据维度: {df.shape[0]} 行 x {df.shape[1]} 列")
        return df
    except FileNotFoundError:
        print(f"错误: 找不到文件 {file_path}")
        sys.exit(1)
    except Exception as e:
        print(f"错误: {e}")
        sys.exit(1)


def basic_info(df):
    """显示基本信息"""
    print("\n" + "=" * 50)
    print("数据基本信息")
    print("=" * 50)
    print(df.info())

    print("\n" + "=" * 50)
    print("前5行数据")
    print("=" * 50)
    print(df.head())

    print("\n" + "=" * 50)
    print("数据统计摘要")
    print("=" * 50)
    print(df.describe())


def check_missing_values(df):
    """检查缺失值"""
    print("\n" + "=" * 50)
    print("缺失值统计")
    print("=" * 50)
    missing = df.isnull().sum()
    missing_percent = 100 * missing / len(df)
    missing_table = pd.DataFrame({
        '缺失数量': missing,
        '缺失百分比': missing_percent
    })
    print(missing_table[missing_table['缺失数量'] > 0])

    if missing.sum() == 0:
        print("没有发现缺失值")


def analyze_numeric_columns(df):
    """分析数值型列"""
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns

    if len(numeric_cols) == 0:
        print("\n没有发现数值型列")
        return

    print(f"\n" + "=" * 50)
    print(f"数值型列分析 (共 {len(numeric_cols)} 列)")
    print("=" * 50)
    print(numeric_cols.tolist())


def main():
    """主函数"""
    if len(sys.argv) < 2:
        print("使用方法: python analyze_csv.py <csv_file_path>")
        sys.exit(1)

    file_path = sys.argv[1]

    # 加载数据
    df = load_csv(file_path)

    # 执行分析
    basic_info(df)
    check_missing_values(df)
    analyze_numeric_columns(df)

    print("\n" + "=" * 50)
    print("分析完成!")
    print("=" * 50)


if __name__ == "__main__":
    main()
