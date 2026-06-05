# 水质监测数据智能分析平台

基于自然语言的水质数据查询和可视化工具。可以回答 COD、氨氮、总磷的统计问题，并自动生成趋势图。

## 功能
- 查询水质指标的平均值、最高值、最低值
- 生成指定参数的趋势图（PNG base64 嵌入对话）
- 使用 Agent 自动调用工具

## 技术栈
- Python, Pandas, Matplotlib
- LangChain Agent
- DeepSeek API
- Gradio 界面

## 快速开始
1. 安装依赖：`pip install -r requirements.txt`
2. 配置 `agent.env`（DeepSeek API Key）
3. 运行 `python water_analyzer.py`