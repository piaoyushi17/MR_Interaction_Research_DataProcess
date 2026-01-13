import pandas as pd
from datetime import datetime
import os

print("=" * 80)
print("主观量表数据清洗脚本")
print("=" * 80)

# 读取原始数据
input_file = r"E:\ExperimentData\主观量表.xlsx"
output_dir = r"E:\ExperimentData"

print(f"\n读取原始数据: {input_file}")
df = pd.read_excel(input_file)
print(f"数据形状: {df.shape[0]} 行 × {df.shape[1]} 列")

# 创建数据副本
df_cleaned = df.copy()

# ============================================================================
# 第一部分：清洗 NASA-TLX 工作负荷量表 (1-22 -> 1-20)
# ============================================================================
print("\n" + "=" * 80)
print("第一部分：NASA-TLX 工作负荷量表清洗")
print("=" * 80)
print("问题范围: 10-15, 31-36, 52-57")
print("转换方法: 线性映射 (1-22 -> 1-20)")
print("转换公式: 新值 = (原值 - 1) × 19/21 + 1")

nasa_questions = list(range(10, 16)) + list(range(31, 37)) + list(range(52, 58))
nasa_columns = []

# 找到NASA-TLX对应的列
for col in df.columns:
    col_str = str(col)
    for q in nasa_questions:
        if col_str.startswith(f"{q}") or f"{q}." in col_str:
            nasa_columns.append(col)
            break

print(f"\n找到 {len(nasa_columns)} 个NASA-TLX问题列")

# 转换数据
nasa_converted = 0
for col in nasa_columns:
    orig_min = df[col].min()
    orig_max = df[col].max()

    # 应用线性映射公式
    df_cleaned[col] = (df[col] - 1) * 19 / 21 + 1

    new_min = df_cleaned[col].min()
    new_max = df_cleaned[col].max()

    # 提取问题编号
    q_num = str(col).split('、')[0] if '、' in str(col) else str(col).split('.')[0]
    print(f"  问题{q_num}: [{orig_min:.0f}, {orig_max:.0f}] -> [{new_min:.2f}, {new_max:.2f}]")
    nasa_converted += 1

print(f"\n[OK] NASA-TLX量表清洗完成，共转换 {nasa_converted} 个问题列")

# ============================================================================
# 第二部分：清洗 UEQ-S 李克特7点量表 (1-7 -> -3到3)
# ============================================================================
print("\n" + "=" * 80)
print("第二部分：UEQ-S 李克特7点量表清洗")
print("=" * 80)
print("问题范围: 22-29, 43-50, 64-71")
print("转换方法: 中心化 (1-7 -> -3到3)")
print("转换公式: 新值 = 原值 - 4")

ueq_questions = list(range(22, 30)) + list(range(43, 51)) + list(range(64, 72))
ueq_columns = []

# 找到UEQ-S对应的列
for col in df.columns:
    col_str = str(col)
    for q in ueq_questions:
        if col_str.startswith(f"{q}") or f"{q}." in col_str:
            ueq_columns.append(col)
            break

print(f"\n找到 {len(ueq_columns)} 个UEQ-S问题列")

# 转换数据
ueq_converted = 0
for col in ueq_columns:
    orig_min = df[col].min()
    orig_max = df[col].max()

    # 应用中心化公式
    df_cleaned[col] = df[col] - 4

    new_min = df_cleaned[col].min()
    new_max = df_cleaned[col].max()

    # 提取问题编号
    q_num = str(col).split('、')[0] if '、' in str(col) else str(col).split('.')[0]
    print(f"  问题{q_num}: [{orig_min:.0f}, {orig_max:.0f}] -> [{new_min:.0f}, {new_max:.0f}]")
    ueq_converted += 1

print(f"\n[OK] UEQ-S量表清洗完成，共转换 {ueq_converted} 个问题列")

# ============================================================================
# 保存清洗后的数据
# ============================================================================
print("\n" + "=" * 80)
print("保存清洗后的数据")
print("=" * 80)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_file = os.path.join(output_dir, f"主观量表_cleaned_{timestamp}.xlsx")

print(f"\n正在保存到: {output_file}")
df_cleaned.to_excel(output_file, index=False)

print(f"\n[OK] 数据保存成功！")

# ============================================================================
# 数据验证
# ============================================================================
print("\n" + "=" * 80)
print("数据验证")
print("=" * 80)

all_valid = True

# 验证NASA-TLX数据
print("\n验证 NASA-TLX 数据范围 (应在 1-20 之间):")
for col in nasa_columns:
    min_val = df_cleaned[col].min()
    max_val = df_cleaned[col].max()
    is_valid = min_val >= 1.0 and max_val <= 20.0
    if not is_valid:
        all_valid = False
        print(f"  [FAIL] {col}: [{min_val:.2f}, {max_val:.2f}] - 超出范围！")

if all([df_cleaned[col].min() >= 1.0 and df_cleaned[col].max() <= 20.0 for col in nasa_columns]):
    print(f"  [OK] 所有 {len(nasa_columns)} 个NASA-TLX问题列验证通过")

# 验证UEQ-S数据
print("\n验证 UEQ-S 数据范围 (应在 -3到3 之间):")
for col in ueq_columns:
    min_val = df_cleaned[col].min()
    max_val = df_cleaned[col].max()
    is_valid = min_val >= -3 and max_val <= 3
    if not is_valid:
        all_valid = False
        print(f"  [FAIL] {col}: [{min_val}, {max_val}] - 超出范围！")

if all([df_cleaned[col].min() >= -3 and df_cleaned[col].max() <= 3 for col in ueq_columns]):
    print(f"  [OK] 所有 {len(ueq_columns)} 个UEQ-S问题列验证通过")

# 总结
print("\n" + "=" * 80)
print("清洗完成总结")
print("=" * 80)
print(f"\n原始文件: {input_file}")
print(f"清洗后文件: {output_file}")
print(f"\n清洗统计:")
print(f"  - NASA-TLX量表: {nasa_converted} 个问题列 (1-22 -> 1-20)")
print(f"  - UEQ-S量表: {ueq_converted} 个问题列 (1-7 -> -3到3)")
print(f"  - 总计: {nasa_converted + ueq_converted} 个问题列")

if all_valid:
    print(f"\n[OK][OK][OK] 所有数据验证通过！数据清洗成功完成！")
else:
    print(f"\n[FAIL][FAIL][FAIL] 警告：部分数据验证失败，请检查！")

print("\n" + "=" * 80)
