# BYOA 智能体：天气 + PDF 摘要（DeepSeek 版）

## 简介
基于 OpenAI Function Calling 的命令行智能体，使用 DeepSeek API 作为大模型，支持：
- 实时天气查询（OpenWeatherMap）
- PDF 内容总结（pypdf + DeepSeek 摘要）

## 环境准备
1. 安装 Python 3.10+  
2. 安装依赖：`pip install -r requirements.txt`  
3. 复制 `.env.example` 为 `.env`，填入你的 DeepSeek API Key 和 OpenWeatherMap API Key  

## 运行
```bash
python agent.py