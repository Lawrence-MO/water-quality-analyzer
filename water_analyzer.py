import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import StructuredTool
import gradio as gr

# 设置中文字体（避免 matplotlib 显示方块）
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

load_dotenv(dotenv_path="agent.env")
api_key = os.getenv("API_KEY")
base_url = os.getenv("API_URL")
model_name = os.getenv("MODEL")

# 生成模拟水质数据
def generate_sample_data():
    if os.path.exists("water_data.csv"):
        return
    dates = pd.date_range("2025-01-01", periods=90, freq="D")
    cod = np.random.normal(20, 5, 90).clip(5, 50)
    nh3n = np.random.normal(1.5, 0.5, 90).clip(0.2, 4)
    tp = np.random.normal(0.3, 0.1, 90).clip(0.05, 1)
    df = pd.DataFrame({"日期": dates, "COD": cod, "氨氮": nh3n, "总磷": tp})
    df.to_csv("water_data.csv", index=False)
    print("模拟数据已生成")

generate_sample_data()
df = pd.read_csv("water_data.csv")
df["日期"] = pd.to_datetime(df["日期"])

# ---------- 工具函数 ----------
def query_data_func(question: str) -> str:
    """回答统计问题"""
    try:
        q = question.lower()
        if "平均值" in q:
            if "cod" in q:
                return f"COD平均值: {df['COD'].mean():.2f} mg/L"
            elif "氨氮" in q:
                return f"氨氮平均值: {df['氨氮'].mean():.2f} mg/L"
            elif "总磷" in q:
                return f"总磷平均值: {df['总磷'].mean():.2f} mg/L"
        elif "最高值" in q or "最大值" in q:
            if "cod" in q:
                row = df.loc[df['COD'].idxmax()]
                return f"COD最高值 {row['COD']:.2f} mg/L 出现在 {row['日期'].date()}"
            elif "氨氮" in q:
                row = df.loc[df['氨氮'].idxmax()]
                return f"氨氮最高值 {row['氨氮']:.2f} mg/L 出现在 {row['日期'].date()}"
            elif "总磷" in q:
                row = df.loc[df['总磷'].idxmax()]
                return f"总磷最高值 {row['总磷']:.2f} mg/L 出现在 {row['日期'].date()}"
        elif "最低值" in q or "最小值" in q:
            if "cod" in q:
                row = df.loc[df['COD'].idxmin()]
                return f"COD最低值 {row['COD']:.2f} mg/L 出现在 {row['日期'].date()}"
            elif "氨氮" in q:
                row = df.loc[df['氨氮'].idxmin()]
                return f"氨氮最低值 {row['氨氮']:.2f} mg/L 出现在 {row['日期'].date()}"
            elif "总磷" in q:
                row = df.loc[df['总磷'].idxmin()]
                return f"总磷最低值 {row['总磷']:.2f} mg/L 出现在 {row['日期'].date()}"
        else:
            return "请更具体地提问，如 'COD平均值'、'氨氮最高值日期'"
        return "无法解析问题，请重试"
    except Exception as e:
        return f"错误: {e}"

def plot_trend_func(param: str) -> str:
    """生成趋势图，返回 Markdown 格式的图片（base64）"""
    param_map = {"COD": "COD", "氨氮": "氨氮", "总磷": "总磷"}
    found = None
    for key in param_map:
        if key in param:
            found = key
            break
    if not found:
        return "请指定要生成趋势图的参数（COD、氨氮或总磷）。"
    col = param_map[found]
    plt.figure(figsize=(10, 4))
    plt.plot(df["日期"], df[col], marker='o', linestyle='-')
    plt.title(f"{found} 趋势图 (过去90天)")
    plt.xlabel("日期")
    plt.ylabel(f"{found} (mg/L)")
    plt.grid(True)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close()
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode()
    # 返回 Markdown 图片语法，Gradio 会自动渲染
    return f"![{found}趋势图](data:image/png;base64,{img_base64})"

# 包装为 LangChain 工具
query_tool = StructuredTool.from_function(
    func=query_data_func,
    name="query_data",
    description="回答关于水质数据的问题"
)

llm = ChatOpenAI(
    model=model_name,
    openai_api_key=api_key,
    openai_api_base=base_url,
    temperature=0
)

agent = create_agent(
    model=llm,
    tools=[query_tool],
    system_prompt="你是水质数据分析助手。"
)

# 聊天函数：判断意图并返回结果
def chat(message, history):
    msg_lower = message.lower()
    if "趋势图" in msg_lower or "生成" in msg_lower:
        param = None
        if "cod" in msg_lower:
            param = "COD"
        elif "氨氮" in msg_lower:
            param = "氨氮"
        elif "总磷" in msg_lower:
            param = "总磷"
        if param:
            return plot_trend_func(param)
        else:
            return "请指定要生成趋势图的参数（COD、氨氮或总磷）。"
    else:
        response = agent.invoke({"messages": [("user", message)]})
        return response["messages"][-1].content

# 启动界面
gr.ChatInterface(
    fn=chat,
    title="水质监测数据智能分析平台",
    description="支持自然语言查询和图表生成。例如：'COD平均值'、'生成氨氮趋势图'"
).launch(share=True)