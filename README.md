# DataProcess - CSV数据分析工具

这个项目用于分析实验数据CSV文件。

## 快速开始（最简单的方法）

**分析PanelDuration数据：**

1. 双击运行 `运行分析.bat` 文件（或在IDE中直接运行 `analyze_panel_duration.py`）
2. 等待分析完成，会自动弹出可视化图表窗口
3. 在 `output/` 文件夹中查看生成的结果（文件名带时间戳）：
   - `panel_duration_results_YYYYMMDD_HHMMSS.csv` - 数据表格
   - `panel_duration_analysis_YYYYMMDD_HHMMSS.png` - 可视化图表

就这么简单！脚本会自动分析 `E:\ExperimentData\DataLogger` 中的所有数据，每次运行都会生成新的带时间戳的文件，保存在 `output/` 文件夹中。

**重要提示**：脚本会自动检测所有P开头的参与者文件夹（P01、P02、P03、P04...），无需修改代码即可添加新的参与者数据。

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

**分析PanelDuration：**
```bash
python analyze_panel_duration.py
```

**分析Slider调节精度：**
```bash
python analyze_slider_accuracy.py
```

### 方法3: 通用CSV分析

```bash
python analyze_csv.py <你的csv文件路径>
```

## 功能特性

### PanelDuration分析（analyze_panel_duration.py）
- **自动检测并读取所有P开头的参与者文件夹**（P01、P02、P03、P04...）
- 提取每个文件的C条件（C1, C2, C3等）
- 计算相同C条件下的PanelDuration平均值和标准差
- 生成汇总结果CSV文件（英文列名）
- **生成精美的可视化图表（全英文标签）**，包括：
  - 左图：各条件PanelDuration平均值对比柱状图
  - 右图：箱线图显示各条件数据分布（中位数、四分位数、异常值）
  - 自动保存为高清PNG图片（300 DPI）
- 所有输出文件统一保存在 `output/` 文件夹中，带时间戳命名

### Slider调节精度分析（analyze_slider_accuracy.py）
- **分析每个被试者在不同SliderType下的调节精度**
- 提取每种SliderType最后一次调节时的值
- 计算与OptimalValue的绝对误差
- 按 条件(C1/C2/C3) × 参与者 × SliderType 三维统计
- **生成热力图可视化**：
  - 每个条件一个子图
  - 行=参与者，列=SliderType，颜色=误差大小
  - 直观展示不同被试者在各类型滑块上的调节准确度
- 生成详细的CSV数据表格和统计摘要
- 所有输出文件保存在 `output/` 文件夹中，带时间戳命名

### 通用CSV分析（analyze_csv.py）
- 显示数据基本信息（行数、列数、数据类型）
- 数据统计摘要
- 缺失值检测
- 数值型列分析

## 项目结构

```
DataProcess/
├── analyze_panel_duration.py   # PanelDuration分析脚本
├── analyze_slider_accuracy.py  # Slider调节精度分析脚本
├── analyze_csv.py              # 通用CSV分析脚本
├── 运行分析.bat                # 一键运行批处理文件
├── requirements.txt            # Python依赖包
├── .gitignore                 # Git忽略文件配置
├── README.md                  # 项目说明文档
└── output/                    # 输出文件夹（自动创建）
    ├── panel_duration_results_YYYYMMDD_HHMMSS.csv       # PanelDuration结果表格
    ├── panel_duration_analysis_YYYYMMDD_HHMMSS.png      # PanelDuration可视化图表
    ├── slider_accuracy_YYYYMMDD_HHMMSS.csv              # Slider精度结果表格
    └── slider_accuracy_heatmap_YYYYMMDD_HHMMSS.png      # Slider精度热力图
```

## 输出结果

运行分析后会在 `output/` 文件夹中生成带时间戳的文件：

### PanelDuration分析输出

**1. panel_duration_results_YYYYMMDD_HHMMSS.csv**
- 文件名格式示例：`panel_duration_results_20251225_170641.csv`
- 列名：Condition, File_Count, Avg_PanelDuration, Std_Dev
- 包含每个条件的统计信息（平均值、标准差、文件数量）

**2. panel_duration_analysis_YYYYMMDD_HHMMSS.png**
- 文件名格式示例：`panel_duration_analysis_20251225_170641.png`
- 左图：柱状图显示各条件平均PanelDuration
- 右图：箱线图显示数据分布和离散程度
- 高清300 DPI，适合用于论文或报告

### Slider调节精度分析输出

**3. slider_accuracy_YYYYMMDD_HHMMSS.csv**
- 文件名格式示例：`slider_accuracy_20251225_173103.csv`
- 列名：Participant, Condition, SliderType, SliderValue_Last, OptimalValue, Absolute_Error
- 包含每个参与者在每个条件下，每种SliderType的最后调节值和误差
- 自动识别所有SliderType（如：Intensity, InnerAngle, OutterAngle, ShadowStrength等）

**4. slider_accuracy_heatmap_YYYYMMDD_HHMMSS.png**
- 文件名格式示例：`slider_accuracy_heatmap_20251225_173103.png`
- 热力图展示：每个条件一个子图
- 行=参与者(P01, P02...)，列=SliderType
- 颜色=误差大小（黄色=小误差，红色=大误差）
- 数值标注具体误差值，便于精确分析
- 高清300 DPI

### 时间戳说明
- 每次运行都会生成新文件，不会覆盖之前的结果
- 时间戳格式：年月日_时分秒（例如：20251225_170641 表示 2025年12月25日 17:06:41）
- 方便追溯和对比不同时间的分析结果

## 许可证

MIT
