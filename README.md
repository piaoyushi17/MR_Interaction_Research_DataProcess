# DataProcess - CSV数据分析工具

这个项目用于分析CSV格式的数据文件。

## 环境设置

### 1. 创建虚拟环境（推荐）

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 基本用法

```bash
python analyze_csv.py <你的csv文件路径>
```

### 示例

```bash
python analyze_csv.py data.csv
```

## 功能特性

- 显示数据基本信息（行数、列数、数据类型）
- 数据统计摘要
- 缺失值检测
- 数值型列分析

## 项目结构

```
DataProcess/
├── analyze_csv.py      # CSV分析脚本
├── requirements.txt    # Python依赖包
├── .gitignore         # Git忽略文件配置
└── README.md          # 项目说明文档
```

## 开发计划

- [ ] 添加数据可视化功能
- [ ] 支持多种数据格式（Excel, JSON等）
- [ ] 添加数据清洗功能
- [ ] 生成分析报告

## 许可证

MIT
