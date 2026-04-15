# 我的第一个AI医疗问答原型
import os
import requests
#requests库是Python中一个常用的HTTP请求库，它比urllib库更简洁，能够方便地向网站发送HTTP请求并获取响应结果。
# 配置 DeepSeek API Key（去官网免费获取）
API_KEY = os.getenv("DEEPSEEK_API_KEY")  # 替换成你的真实Key
API_URL = "https://api.deepseek.com/v1/chat/completions"


def medical_chat():
    print("🩺 医疗问答助手（原型）已启动...")
    history = []

    while True:
        user_input = input("\n👤 你: ")
        if user_input.lower() in ['退出', 'exit']:
            break

        # 构建请求（模拟医学问答场景）
        messages = [
            {"role": "system",
             "content": "你是一名专业的医疗信息助手，回答要简洁、准确，并提醒用户'本内容仅供参考，请以医生诊断为准'。"},
            *history,
            {"role": "user", "content": user_input}
        ]

        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }
        data = {
            "model": "deepseek-chat",
            "messages": messages,
            "stream": False
        }

        # 发送请求
        try:
            response = requests.post(API_URL, json=data, headers=headers)
            result = response.json()
            # 在 result = response.json() 后添加：
            # print(f"API 返回: {result}")  # 调试用

            answer = result["choices"][0]["message"]["content"]
            print(f"🤖 助手: {answer}")

            # 记录历史（为后续RAG做准备）
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": answer})

        except Exception as e:
            print(f"❌ 出错: {e}")


if __name__ == "__main__":
    medical_chat()