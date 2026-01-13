import pandas as pd
from datetime import datetime
import os

# 读取原始数据
input_file = r"E:\ExperimentData\主观量表.xlsx"
output_dir = r"E:\ExperimentData"

# 读取Excel文件
df = pd.read_excel(input_file)

print(f"数据形状: {df.shape}")
print(f"总共有 {len(df.columns)} 列")

# 定义需要清洗的问题编号
questions_to_clean = list(range(22, 30)) + list(range(43, 51)) + list(range(64, 72))
print(f"\n需要清洗的问题编号: {questions_to_clean}")

# 找到这些问题对应的列
target_columns = []
for col in df.columns:
    col_str = str(col)
    # 尝试提取列名中的数字
    for q in questions_to_clean:
        if col_str.startswith(f"{q}") or f"{q}." in col_str:
            target_columns.append(col)
            print(f"找到问题 {q} 对应的列: {col}")
            break

print(f"\n共找到 {len(target_columns)} 个需要清洗的列")

# 创建数据副本
df_cleaned = df.copy()

# 转换数据：从1-7转换到-3到3
# 转换公式：新值 = 原值 - 4
print("\n开始数据转换（1-7 -> -3到3）...")
for col in target_columns:
    print(f"转换列: {col}")
    print(f"  转换前范围: [{df[col].min()}, {df[col].max()}]")
    df_cleaned[col] = df[col] - 4
    print(f"  转换后范围: [{df_cleaned[col].min()}, {df_cleaned[col].max()}]")

# 生成带时间戳的文件名
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_file = os.path.join(output_dir, f"主观量表_cleaned_{timestamp}.xlsx")

# 保存清洗后的数据
print(f"\n保存清洗后的数据到: {output_file}")
df_cleaned.to_excel(output_file, index=False)

print("\n数据清洗完成！")
print(f"原始文件: {input_file}")
print(f"清洗后文件: {output_file}")
print(f"共转换了 {len(target_columns)} 个问题列")
