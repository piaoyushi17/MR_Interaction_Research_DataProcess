# DataProcess - CSV数据分析工具

这个项目用于分析实验数据CSV文件。

## 快速开始（最简单的方法）

**分析PanelDuration数据：**

1. 双击运行 `运行分析.bat` 文件（或在IDE中直接运行 `analyze_panel_duration.py`）
2. 等待分析完成，会自动弹出可视化图表窗口
3. 在 `output/` 文件夹中查看生成的结果：
   - `panel_duration_results.csv` - 数据表格（包含平均值和标准差）
   - `panel_duration_analysis.png` - 可视化图表

就这么简单！脚本会自动分析 `E:\ExperimentData\DataLogger` 中的所有数据，所有输出文件都保存在 `output/` 文件夹中。

## 环境设置（可选）

如果批处理文件无法运行，可能需要手动安装Python环境：

### 1. 安装Python

访问 https://www.python.org/downloads/ 下载并安装Python

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 方法1: 一键运行（推荐）

双击 `运行分析.bat` 文件即可自动分析数据

### 方法2: 命令行运行

```bash
python analyze_panel_duration.py
```

### 方法3: 通用CSV分析

```bash
python analyze_csv.py <你的csv文件路径>
```

## 功能特性

### PanelDuration分析（analyze_panel_duration.py）
- 自动读取P01、P02、P03文件夹中的所有CSV文件
- 提取每个文件的C条件（C1, C2, C3等）
- 计算相同C条件下的PanelDuration平均值和标准差
- 生成汇总结果CSV文件（英文列名）
- **生成精美的可视化图表（全英文标签）**，包括：
  - 左图：各条件PanelDuration平均值对比柱状图
  - 右图：箱线图显示各条件数据分布（中位数、四分位数、异常值）
  - 自动保存为高清PNG图片（300 DPI）
- 所有输出文件统一保存在 `output/` 文件夹中

### 通用CSV分析（analyze_csv.py）
- 显示数据基本信息（行数、列数、数据类型）
- 数据统计摘要
- 缺失值检测
- 数值型列分析

## 项目结构

```
DataProcess/
├── analyze_panel_duration.py  # PanelDuration分析脚本（主要使用）
├── 运行分析.bat               # 一键运行批处理文件
├── analyze_csv.py             # 通用CSV分析脚本
├── requirements.txt           # Python依赖包
├── .gitignore                # Git忽略文件配置
├── README.md                 # 项目说明文档
└── output/                   # 输出文件夹（自动创建）
    ├── panel_duration_results.csv      # 分析结果表格
    └── panel_duration_analysis.png     # 可视化图表
```

## 输出结果

运行分析后会在 `output/` 文件夹中生成：

**1. panel_duration_results.csv**
- 列名：Condition, File_Count, Avg_PanelDuration, Std_Dev
- 包含每个条件的统计信息（平均值、标准差、文件数量）

**2. panel_duration_analysis.png**
- 左图：柱状图显示各条件平均PanelDuration
- 右图：箱线图显示数据分布和离散程度
- 高清300 DPI，适合用于论文或报告

## 许可证

MIT
