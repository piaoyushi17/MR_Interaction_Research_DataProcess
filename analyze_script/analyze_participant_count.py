#!/usr/bin/env python3
"""
统计被试者数量和CSV数据行数
"""

import os
import glob
from analyze_utils import AnalysisConfig, PathManager, DataLoader

def analyze_counts():
    print("=" * 70)
    print("开始统计被试者和数据量...")
    print("=" * 70)

    # 1. 获取所有被试者文件夹
    participant_folders = DataLoader.get_participant_folders()
    participant_count = len(participant_folders)
    
    print(f"找到 {participant_count} 个被试者文件夹")

    total_csv_files = 0
    total_lines = 0
    total_data_rows = 0  # 除去标题行
    
    participant_details = []

    # 2. 遍历每个被试者
    for p_folder in participant_folders:
        p_path = os.path.join(AnalysisConfig.DATA_ROOT, p_folder)
        
        # 递归查找该被试下的所有CSV文件
        # pattern: DATA_ROOT/P##/**/*.csv
        # 使用glob递归查找
        csv_files = glob.glob(os.path.join(p_path, "**", "*.csv"), recursive=True)
        
        p_csv_count = len(csv_files)
        p_total_lines = 0
        p_data_rows = 0
        
        for csv_file in csv_files:
            try:
                with open(csv_file, 'r', encoding='utf-8', errors='ignore') as f:
                    lines = f.readlines()
                    file_line_count = len(lines)
                    p_total_lines += file_line_count
                    # 假设第一行是标题，如果文件非空
                    if file_line_count > 0:
                        p_data_rows += (file_line_count - 1)
            except Exception as e:
                print(f"Error reading {csv_file}: {e}")
        
        participant_details.append({
            'participant': p_folder,
            'csv_count': p_csv_count,
            'total_lines': p_total_lines,
            'data_rows': p_data_rows
        })
        
        total_csv_files += p_csv_count
        total_lines += p_total_lines
        total_data_rows += p_data_rows
        
        print(f"  - {p_folder}: {p_csv_count} CSVs, {p_total_lines} lines")

    # 3. 生成报告
    path_manager = PathManager('participant_count')
    path_manager.create_output_dir()
    timestamp = AnalysisConfig.get_timestamp()
    
    output_lines = []
    output_lines.append("=" * 70)
    output_lines.append("数据量统计报告")
    output_lines.append("=" * 70)
    output_lines.append(f"统计时间: {timestamp}")
    output_lines.append(f"数据根目录: {AnalysisConfig.DATA_ROOT}")
    output_lines.append("-" * 70)
    output_lines.append(f"总被试数: {participant_count}")
    output_lines.append(f"总CSV文件数: {total_csv_files}")
    output_lines.append(f"总行数 (包含标题): {total_lines}")
    output_lines.append(f"总数据行数 (除去标题): {total_data_rows}")
    output_lines.append("-" * 70)
    output_lines.append("各被试详情:")
    output_lines.append(f"{'被试ID':<10} | {'CSV数':<10} | {'总行数':<15} | {'数据行数':<15}")
    output_lines.append("-" * 60)
    
    for detail in participant_details:
        output_lines.append(f"{detail['participant']:<10} | {detail['csv_count']:<10} | {detail['total_lines']:<15} | {detail['data_rows']:<15}")
    
    output_content = "\n".join(output_lines)
    
    # 保存到txt
    output_file = os.path.join(path_manager.output_dir, f"count_report_{timestamp}.txt")
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(output_content)
        
    print("\n" + "=" * 70)
    print(f"统计完成！报告已保存至: {output_file}")
    print("=" * 70)

if __name__ == "__main__":
    analyze_counts()
