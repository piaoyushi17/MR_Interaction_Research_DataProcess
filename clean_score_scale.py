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

# 定义需要清洗的问题编号（1-22映射到1-20）
questions_to_clean = list(range(10, 16)) + list(range(31, 37)) + list(range(52, 58))
print(f"\n需要清洗的问题编号: {questions_to_clean}")

# 找到这些问题对应的列
target_columns = []
for col in df.columns:
    col_str = str(col)
    for q in questions_to_clean:
        if col_str.startswith(f"{q}") or f"{q}." in col_str:
            target_columns.append(col)
            print(f"找到问题 {q} 对应的列: {col}")
            break

print(f"\n共找到 {len(target_columns)} 个需要清洗的列")

# 创建数据副本
df_cleaned = df.copy()

# 线性映射：从1-22映射到1-20
# 公式：新值 = (原值 - 1) * (20 - 1) / (22 - 1) + 1
#     = (原值 - 1) * 19 / 21 + 1
print("\n开始数据转换（1-22 -> 1-20 线性映射）...")
print("映射公式: 新值 = (原值 - 1) × 19/21 + 1")

for col in target_columns:
    print(f"\n转换列: {col}")
    print(f"  转换前: min={df[col].min():.2f}, max={df[col].max():.2f}")

    # 应用线性映射公式
    df_cleaned[col] = (df[col] - 1) * 19 / 21 + 1

    print(f"  转换后: min={df_cleaned[col].min():.2f}, max={df_cleaned[col].max():.2f}")

    # 显示一些示例转换
    sample_orig = df[col].head(5).values
    sample_new = df_cleaned[col].head(5).values
    print(f"  前5个样本: {sample_orig} -> {[f'{x:.2f}' for x in sample_new]}")

# 生成带时间戳的文件名
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_file = os.path.join(output_dir, f"主观量表_cleaned_scores_{timestamp}.xlsx")

# 保存清洗后的数据
print(f"\n保存清洗后的数据到: {output_file}")
df_cleaned.to_excel(output_file, index=False)

print("\n数据清洗完成！")
print(f"原始文件: {input_file}")
print(f"清洗后文件: {output_file}")
print(f"共转换了 {len(target_columns)} 个问题列")
print(f"\n映射说明:")
print(f"  原始值 1  -> 新值 1.00")
print(f"  原始值 22 -> 新值 20.00")
print(f"  原始值 x  -> 新值 {1 + (10-1)*19/21:.2f} (示例: x=10)")
