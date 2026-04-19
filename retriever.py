"""
医疗问答检索器 - 实现RAG核心功能
将 FAISS 向量检索与DeepSeek API结合
"""
import os
from typing import List,Dict,Any,Optional
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
import requests
from dotenv import load_dotenv
import json

#加载环境变量
load_dotenv()

class MedicalRetriever:
    """
    医疗问答检索器

    功能流程：
    1. 从FAISS向量库检索相关文档
    2. 构建增强的上下文提示
    3. 调用大模型生成专业的医疗问答
    4. 返回构建化结果
    """

    def __init__(self,vector_store:FAISS):
        """
        初始化检索器
        Args:
        vector_store: 已加载的FAISS向量存储对象
        """
        self.vector_store = vector_store
        self.api_key = os.getenv("DEEPSEEK_API_KEY")
        self.api_url = "https://api.deepseek.com/v1/chat/completions"

        if not self.api_key:
            print("⚠️ 警告: 未找到 DEEPSEEK_API_KEY 环境变量")
            print("   请检查 .env 文件中是否有: DEEPSEEK_API_KEY=你的密钥")
    def retrieve(self,query: str,k:int =3) ->List[Document]:
        """
        从向量库检索相关的文档
        :param query:用户查询问题
        :param k: 返回最相关的 k 个文档
        :return: List[Document]:相关文档列表
        """
        try:
            return self.vector_store.similarity_search(query,k=k)
        except Exception as e:
            print(f"检索失败：{e}")
            return []
    def format_context(self,docs:List[Document])->str:
        """

        格式化检索到的文档为上下文提示

        格式示例：
        [文档1 - 来源文件名]
        文档内容...

        [文档2 - 来源文件名 第X页]
        文档内容...
        """
        if not docs:
            return "没有找到相关的医疗文档信息。"
        context_parts = []
        for i,doc in enumerate(docs,1):
            content = doc.page_content.strip()
            source = doc.metadata.get('source','未知来源')
            page = doc.metadata.get('page','')
            #构建来源信息
            source_info = source
            if page:
                source_info+=f" 第{page}页"

            context_parts.append(f"[文档{i} - {source_info}]\n{content}")
        return "\n\n".join(context_parts)

    def generate_answer(self,query:str,context:str,max_tokens:int=800)->str:
        """
        调用DeepSeek API 生成专业医疗回答
        :param query:用户问题
        :param context:检索到的文档上下文
        :param max_token:最大返回 token 数
        :return:
            str:模型生成的回答
        """
        if not self.api_key:
            return "错误: 未配置 API 密钥，无法调用 DeepSeek API。"
        # 构建专业的医疗提示
        prompt = f"""你是一名专业的医疗信息助手。请基于以下医疗文档内容，准确回答用户的问题。
相关医疗文档:
{context}

用户问题:{query}

请根据提供的文档内容，给出专业、准确的医疗建议。
注意：
1. 如果文档中没有相关信息，请明确说明"根据现有文档，未找到相关信息"
2. 不要编造文档中没有的信息
3. 始终提醒用户"本内容仅供参考，具体诊断请咨询专业医生"
4. 用中文回答，保持清晰、专业

请开始回答:"""
        headers = {
            "Authorization":f"Bearer {self.api_key}",
            "Content-Type":"application/json"
        }

        data = {
            "model":"deepseek-chat",
            "messages":[
                {

                    "role":"system",
                    "content": "你是专业的医疗信息助手，基于提供的医疗文档内容回答问题。"
                },
                {
                    "role":"user",
                    "content":prompt
                }
            ],
            "max_tokens":max_tokens,
            "temperature":0.3, #较低温度，回答更确定性
            "stream":False
        }

        try:
            response = requests.post(
                self.api_url,
                json=data,
                headers=headers,
                timeout=30
            )
            response.raise_for_status() #检查 HTTP 错误

            result = response.json()

            if "error" in result:
                error_msg = result["error"].get("message","未知错误")
                return f"API 调用错误: {error_msg}"
            return result["choices"][0]["message"]["content"]
        except requests.exceptions.RequestException as e:
            return f"网络请求失败: {e}"
        except(KeyError,IndexError) as e:
            return f"解析 API 响应失败: {e}"
        except Exception as e:
            return f"生成回答时出错: {e}"
    def qa(self,query:str,k:int=3,max_tokens:int =800)->Dict[str,Any]:
        """
        完整的回答流程
        :param query: 用户问题
        :param k: 检索文档数量
        :param max_tokens: 最大返回 token数
        :return: 包含完整回答信息的字典
        """
        print(f"\n{'=' * 60}")
        print(f"❓ 用户问题: {query}")
        print(f"{'=' * 60}")

        # 1. 检索相关文档
        print("正在检索相关医疗文档...")
        docs=self.retrieve(query,k)
        print(f"  找到{len(docs)}个相关文档块")

        #显示检索到的文档
        for i,doc in enumerate(docs,1):
            source = doc.metadata.get('source','未知')
            preview = doc.page_content[:80].replace('\n',' ')
            if len(preview)<len(doc.page_content):
                preview +="..."
            print(f"   {i}. {preview}")
            print(f"      来源: {source}")

        # 2. 构建上下文
        context = self.format_context(docs)

        # 3. 生成答案
        print("正在生成专业医疗回答...")
        answer = self.generate_answer(query,context,max_tokens)
        print(f"{'=' * 60}")
        print(f" 回答生成完成！")
        print(f"{'=' * 60}")

        return {
            "query": query,
            "retrieved_docs": docs,
            "doc_count": len(docs),
            "context_preview": context[:500] + "..." if len(context) > 500 else context,
            "answer": answer
        }

    def interactive_mode(self):
        """交互式问答模式"""
        print("医疗文档问答系统 - 交互模式")
        print("=" * 60)
        print("输入 '退出' 或 'exit' 结束对话")
        print("=" * 60)

        from document_processor import MedicalDocumentProcessor

        #加载向量索引
        try:
            processor = MedicalDocumentProcessor(use_real_embeddings=False)
            vector_store = processor.load_existing_index("medical_index")
            self.vector_store = vector_store
            print(" 医疗知识库加载成功")
        except Exception as e:
            print(f"加载知识库失败: {e}")
            return

        while True:
            print("\n" + "-" * 40)
            user_input=input("\n请输入医疗问题：").strip()
            if user_input.lower() in ['退出', 'exit', 'quit', 'q']:
                print("👋 感谢使用，再见！")
                break
            if not user_input:
                print("⚠️ 请输入有效的问题")
                continue
            #执行回答
            result = self.qa(user_input,k=3)
            print(f"\n💡 回答:")
            print("-" * 40)
            print(result["answer"])
            print("-" * 40)


# 测试函数
def test_medical_retriever():
    """测试医疗检索问答系统"""
    print("🧪 医疗问答检索器测试")
    print("=" * 60)
    # 检查 API 密钥
    if not os.getenv("DEEPSEEK_API_KEY"):
        print("❌ 错误: 未设置 DEEPSEEK_API_KEY 环境变量")
        print("   请在 .env 文件中添加: DEEPSEEK_API_KEY=你的密钥")
        print("   或者运行: set DEEPSEEK_API_KEY=你的密钥")
        return None
    try:
        # 加载文档处理器
        from document_processor import MedicalDocumentProcessor

        print("📂 加载医疗文档索引...")
        processor = MedicalDocumentProcessor(use_real_embeddings=False)

        # 检查索引是否存在
        if not os.path.exists("medical_index/index.faiss"):
            print("❌ 未找到向量索引，请先运行 document_processor.py")
            print("   运行: python document_processor.py")
            return None

        # 加载向量存储
        vector_store = processor.load_existing_index("medical_index")
        print("✅ 医疗知识库加载成功")

        # 创建检索器
        retriever = MedicalRetriever(vector_store)
        # 测试问题
        test_queries = [
            "感冒有什么症状？",
            "如何预防高血压？",
            "糖尿病应该注意什么？"
        ]
        print(f"\n📋 可测试的问题:")
        for i, query in enumerate(test_queries, 1):
            print(f"  {i}. {query}")

        print("\n选择测试模式:")
        print("  1. 自动测试所有问题")
        print("  2. 交互式问答")
        print("  3. 测试单个问题")
        choice = input("\n请选择 (1/2/3): ").strip()

        if choice == "1":
            # 自动测试所有问题
            for query in test_queries:
                print(f"\n{'🚀' * 20}")
                print(f"测试问题: {query}")
                print(f"{'🚀' * 20}")

                result = retriever.qa(query, k=2)

                print(f"\n📄 检索到的文档数: {result['doc_count']}")
                print(f"\n💬 生成的回答:")
                print("-" * 50)
                print(result['answer'])
                print("-" * 50)

                # 询问是否继续
                if query != test_queries[-1]:
                    input("\n按 Enter 继续下一个测试...")

        elif choice == "2":
            # 交互式模式
            retriever.interactive_mode()

        elif choice == "3":
            # 测试单个问题
            print("\n可测试的问题:")
            for i, query in enumerate(test_queries, 1):
                print(f"  {i}. {query}")
            try:
                query_num = int(input("\n请输入问题编号 (1-3): "))
                if 1 <= query_num <= len(test_queries):
                    query = test_queries[query_num - 1]
                    print(f"\n{'🚀' * 20}")
                    print(f"测试问题: {query}")
                    print(f"{'🚀' * 20}")

                    result = retriever.qa(query, k=2)

                    print(f"\n📄 检索到的文档数: {result['doc_count']}")
                    print(f"\n💬 生成的回答:")
                    print("-" * 50)
                    print(result['answer'])
                    print("-" * 50)

                else:
                    print("❌ 编号无效")
            except ValueError:
                print("❌ 请输入有效的数字")
        else:
            print("❌ 无效选择")

        print(f"\n{'=' * 60}")
        print("✅ 检索问答测试完成！")
        print("=" * 60)

        return retriever

    except ImportError as e:
        print(f"❌ 导入模块失败: {e}")
        print("   请确保 document_processor.py 在同一目录下")
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    """
    直接运行此文件进行测试

    前提条件：
    1. 已运行 document_processor.py 生成索引
    2. .env 文件中设置了 DEEPSEEK_API_KEY
    3. 安装了所需依赖
    """
    print("医疗问答检索系统测试")
    print("=" * 60)

    # 运行测试
    retriever = test_medical_retriever()

    if retriever:
        print("\n🎉 系统准备就绪！")
    else:
        print("\n⚠️ 系统测试失败，请检查以上错误")