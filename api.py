#1. 导入模块
from fastapi import FastAPI,HTTPException
from pydantic import BaseModel
import requests
import os
from dotenv import load_dotenv

#2. 加载环境变量
load_dotenv()

#3. 创建FastAPI应用示例
app = FastAPI(
    title="医疗问答助手API",
    description="基于DeepSeek API的医疗问答服务",
    version="1.0.0"
)

#4. 定义请求数据模型
class ChatRequest(BaseModel):
    """聊天请求数据模型"""
    message: str
    max_tokens: int = 500


#5. 配置API参数
API_KEY = os.getenv("DEEPSEEK_API_KEY")
API_URL = "https://api.deepseek.com/v1/chat/completions"

#6. 根路由
@app.get("/")
async def root():
    """欢迎页面"""
    return {
        "message":"医疗问答助手API已就绪",
        "docs":"/docs",
        "chat_endpoint":"POST /chat"
    }

#7. 核心聊天接口
@app.post("/chat")
async def chat(request:ChatRequest):

    """
    医疗问答接口
    - **message**: 用户的问题
    - **max_tokens**: 最大返回token数（默认500）
    """
    #构造消息
    messages = [
        {
            "role":"system",
            "content": "你是一名专业的医疗信息助手，回答要简洁、准确，并提醒用户'本内容仅供参考，请以医生诊断为准'。"
        },
        {"role": "user", "content": request.message}
    ]
    #请求头
    headers= {
        "Authorization":f"Bearer {API_KEY}",
        "Content-Type":"application/json"
    }
    #请求数据
    data = {
        "model":"deepseek-chat",
        "messages":messages,
        "max_tokens": request.max_tokens,
        "stream":False
    }
    try:
        #调用DeepSeek API
        response=requests.post(API_URL,json=data,headers=headers)
        result = response.json()

        #错误处理
        if "error" in result:
            raise HTTPException(
                status_code=400,
                detail=f"API调用失败：{result['error']['message']}"
            )
        #提取回答
        answer = result["choices"][0]["message"]["content"]

        return {
            "response":answer,
            "tokens_used":result["usage"]["total_tokens"]
        }
    except Exception as e:
        raise HTTPException(status_code=500,detail=str(e))
#8. 健康检查接口
@app.get("/health")
async def health_check():
        """健康检查端点"""
        return {"status":"healthy","service":"medical_chatbot"}
