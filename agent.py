"""
BYOA 智能体：天气查询 + PDF摘要
使用 OpenAI Function Calling + DeepSeek API
"""
import os
import sys
import json
import urllib.parse

import requests
from pypdf import PdfReader
from dotenv import load_dotenv
from openai import OpenAI

# 加载 .env 环境变量
load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

# ---------- 适配 DeepSeek：初始化客户端 ----------
# DeepSeek 兼容 OpenAI SDK，只需指定 base_url 和 api_key
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),      # .env 里填 DeepSeek 的 key
    base_url="https://api.deepseek.com"       # DeepSeek 的 API 地址
)
if not client.api_key:
    print("错误：请设置环境变量 OPENAI_API_KEY（填入 DeepSeek 的 API Key）")
    sys.exit(1)

# 模型名称（DeepSeek 支持 function calling）
MODEL_NAME = "deepseek-chat"


# ============================================================
# 工具函数定义（不变）
# ============================================================

def get_current_weather(city: str) -> str:
    """
    查询指定城市的当前天气。
    使用 OpenWeatherMap 免费 API。
    """
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return "错误：未设置 OPENWEATHER_API_KEY 环境变量，无法查询天气。"

    # 注意：这里存在边界情况（城市名含空格会导致请求失败），留待反思部分修复
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric&lang=zh_cn"
    
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        weather_desc = data["weather"][0]["description"]
        temp = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        city_name = data["name"]

        return (
            f"城市：{city_name}\n"
            f"天气：{weather_desc}\n"
            f"当前温度：{temp}°C（体感 {feels_like}°C）\n"
            f"湿度：{humidity}%"
        )
    except requests.exceptions.HTTPError as e:
        if resp.status_code == 401:
            return "错误：OpenWeatherMap API Key 无效，请检查环境变量。"
        elif resp.status_code == 404:
            return f"错误：未找到城市 '{city}'，请检查城市名称。"
        else:
            return f"天气查询失败：{e}"
    except Exception as e:
        return f"天气查询失败：{str(e)}"


def read_pdf_summary(file_path: str) -> str:
    """
    读取本地 PDF 文件的前 3 页内容，并使用 DeepSeek 总结为 3~5 个要点（中文）。
    """
    if not os.path.exists(file_path):
        return f"错误：文件 '{file_path}' 不存在，请提供正确的路径。"

    try:
        reader = PdfReader(file_path)
        total_pages = len(reader.pages)
        pages_to_read = min(3, total_pages)

        extracted_text = ""
        for i in range(pages_to_read):
            page = reader.pages[i]
            text = page.extract_text()
            if text:
                extracted_text += text + "\n"

        if not extracted_text.strip():
            return "错误：PDF 文件中未提取到任何文本内容（可能是扫描件或图片）。"

        # 限制长度以避免 token 超限
        max_chars = 3000
        if len(extracted_text) > max_chars:
            extracted_text = extracted_text[:max_chars] + "\n...(内容已截断)"

        # 调用 DeepSeek 进行总结
        summary_response = client.chat.completions.create(
            model=MODEL_NAME,   # 用 deepseek-chat
            messages=[
                {
                    "role": "system",
                    "content": "你是一个专业的内容摘要助手。请将以下文本总结为3~5个要点，用中文输出，每条要点以数字序号开头。"
                },
                {
                    "role": "user",
                    "content": f"请总结以下文本内容为3~5个要点：\n\n{extracted_text}"
                }
            ],
            temperature=0.3,
            max_tokens=500
        )
        return summary_response.choices[0].message.content

    except Exception as e:
        return f"PDF 读取或摘要生成失败：{str(e)}"


# ============================================================
# Function Calling 工具定义（不变）
# ============================================================

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "查询指定城市的当前天气，返回温度、天气状况等信息。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，例如 'Beijing' 或 'Tokyo'"
                    }
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_pdf_summary",
            "description": "读取本地 PDF 文件的前 3 页内容，并返回 3~5 个中文要点摘要。",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "PDF 文件的本地路径，例如 '/Users/xxx/Desktop/report.pdf'"
                    }
                },
                "required": ["file_path"]
            }
        }
    }
]

TOOL_MAP = {
    "get_current_weather": get_current_weather,
    "read_pdf_summary": read_pdf_summary
}


# ============================================================
# 智能体主循环（模型名统一用 MODEL_NAME）
# ============================================================

def main():
    print("=" * 50)
    print("BYOA 智能体：天气查询 + PDF 摘要（由 DeepSeek 驱动）")
    print("输入 'exit' 或 'quit' 退出程序")
    print("=" * 50)

    messages = [
        {
            "role": "system",
            "content": (
                "你是一个实用助手，可以帮助用户查询天气和总结 PDF 文件。"
                "根据用户问题，决定是否需要调用工具。若需要，请严格按照函数定义调用。"
            )
        }
    ]

    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if user_input.lower() in ("exit", "quit"):
            print("再见！")
            break

        if not user_input:
            continue

        messages.append({"role": "user", "content": user_input})

        # 第一次调用（可能返回工具调用）
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.7
        )

        assistant_message = response.choices[0].message

        if assistant_message.tool_calls:
            messages.append(assistant_message)

            for tool_call in assistant_message.tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)

                print(f"  [调用工具] {func_name}")
                tool_func = TOOL_MAP.get(func_name)
                if tool_func:
                    result = tool_func(**func_args)
                else:
                    result = f"错误：未找到工具 {func_name}"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result
                })

            # 第二次调用（整合工具结果，生成最终回复）
            final_response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                tools=TOOLS,
                tool_choice="none",
                temperature=0.7
            )
            final_message = final_response.choices[0].message.content
            print(f"\n{final_message}")
            messages.append({"role": "assistant", "content": final_message})
        else:
            print(f"\n{assistant_message.content}")
            messages.append(assistant_message)


if __name__ == "__main__":
    main()