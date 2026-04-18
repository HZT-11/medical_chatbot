"""医疗文档处理器 —— 支持虚拟嵌入和真实嵌入两种模式"""
import os
from typing import List,Optional
from langchain_community.document_loaders import PyPDFLoader,Docx2txtLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
"""
RecursiveCharacterTextSplitter: 递归字符文本分割器
作用：将长文本智能地分割成小块，保持语义完整性
原理：先按大分隔符（如\n\n）分割，再按小分隔符（如\n、。、，）分割
这是RAG系统的关键，避免文本过长超出模型限制
"""
from langchain.schema import  Document
from langchain_community.vectorstores import FAISS

class MedicalDocumentProcessor:
    """医疗文档处理器（支持双模式）"""
    def __init__(self,chunk_size=500,chunk_overlap=50,use_real_embeddings=False):
        """
        初始化处理器
        chunk_size:文本块大小
        chunk_overlap:块间重叠字符数
        use_real_embeddings:是否使用真实嵌入模型（默认False）
        """
        self.text_splitter=RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n","\n","。","！","？","；","，"," ",""]
        )
        self.use_real_embeddings = use_real_embeddings
        self.embeddings = self._get_embeddings()
    def _get_embeddings(self):
        """获取嵌入模型（模拟或真实）"""
        if self.use_real_embeddings:
            try:
                #尝试加载真实模型
                from langchain_community.embeddings import HuggingFaceEmbeddings
                print("正在加载真实嵌入模型...")
                return HuggingFaceEmbeddings(
                    model_name="moka-ai/m3e-base",
                    model_kwargs={'device':'cpu'}
                )
            except Exception as e:
                print(f"真实模型加载失败，回退到虚拟嵌入：{e}")
                #回退到虚拟嵌入
                #from langchain.embeddings import FakeEmbeddings
                from langchain_community.embeddings import FakeEmbeddings
                return FakeEmbeddings(size=384)
        else:
            #使用虚拟嵌入
           # from langchain.embeddings import FakeEmbeddings
            from langchain_community.embeddings import FakeEmbeddings
            return FakeEmbeddings(size=384)
    def load_pdf(self,file_path: str) -> List[Document]:
        """加载PDF文档"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在：{file_path}")
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        #添加医疗文档的元数据
        for i ,doc in enumerate(documents):
            doc.metadata.update({
                "source": os.path.basename(file_path),
                "page":i+1,
                "type":"pdf",
                "total_pages":len(documents)
            })
        return documents

    def load_docx(self,file_path: str) -> List[Document]:
        """加载Word文档"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在：{file_path}")
        loader =Docx2txtLoader(file_path)
        documents = loader.load()

        for doc in documents:
            doc.metadata.update({
                "source":os.path.basename(file_path),
                "type":"docx"
            })
        return  documents
    def load_document(self,file_path: str) -> List[Document]:
        """根据文件扩展名自动选择加载器"""
        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.pdf':
            return self.load_pdf(file_path)
        elif ext in ['.docx','.doc']:
            return self.load_docx(file_path)
        else:
            #尝试作为文本文件加载
            with open(file_path,'r',encoding='utf-8') as f:
                text = f.read()
            return [Document(page_content=text,metadata={"source": file_path,"type":"txt"})]
    def split_documents(self,documents: List[Document]) ->List[Document]:
        """将文档分割成为小块"""
        return self.text_splitter.split_documents(documents)
    def create_vector_store(self,documents:List[Document],save_path:Optional[str] = None) ->FAISS:
        """从文档创建FAISS向量存储
        Args:
            documents:文档列表
            save_path:保存路径(如不保存则为None)

        Returns:
            FAISS向量存储对象
        """
        print(f"正在创建向量索引,共{len(documents)}个文档块...")

        #创建FAISS索引
        vector_store = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        if save_path:
            # 方法2：更简单的处理 - 使用当前目录
            # 修复：如果save_path是简单名称（如"medical_index"），没有目录部分
            save_dir = os.path.dirname(save_path)
            if save_dir:  # 如果save_path包含目录（如"data/medical_index"）
                os.makedirs(save_dir, exist_ok=True)
            # 如果save_path没有目录部分（如"medical_index"），os.path.dirname()返回空字符串
            # 这时不需要创建目录
            vector_store.save_local(save_path)
            print(f"向量索引已保存到：{save_path}")

        return vector_store

    def process_file(self,file_path:str,save_path:Optional[str]="medical_vector_store") ->FAISS:
        """
        完整处理流程：加载 ->分割 ->创建索引
        Args:
            file_path:输入文件路径
            save_path:向量索引保存路径
        Return:
            FAISS向量存储对象
        """
        print("="*50)
        print(f"开始处理文档:{os.path.basename(file_path)}")
        print("="*50)

        # 1.加载文档
        print("加载文档...")
        raw_docs = self.load_document(file_path)
        print(f"  加载完成：{len(raw_docs)} 页/节")

        # 2.分割文档
        print("分割文档...")
        chunks = self.split_documents(raw_docs)
        print(f"   分割完成：{len(chunks)}个文本块")

        # 3.创建向量索引
        print("创建向量索引...")
        vector_store = self.create_vector_store(chunks,save_path)
        print("=" * 50)
        print(f"文档处理完成！")
        print(f"   输入文件: {os.path.basename(file_path)}")
        print(f"   文本块数: {len(chunks)}")
        if save_path:
            print(f"   索引位置: {save_path}")
        print("=" * 50)
        return vector_store

    def load_existing_index(self,index_path:str) -> FAISS:
        """加载已有的向量索引"""
        if not os.path.exists(f"{index_path}/index.faiss"):
            raise FileNotFoundError(f"向量索引不存在: {index_path}")
        vector_store = FAISS.load_local(
            index_path,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        print(f"已加载现有向量索引：{index_path}")
        return vector_store
    def get_mode_info(self):
        """获取当前模式信息"""
        mode="真实嵌入" if self.use_real_embeddings else "虚拟嵌入"
        embedding_type = type(self.embeddings).__name__
        return f"模式: {mode} | 嵌入类型: {embedding_type}"

#测试部分
if __name__ == "__main__":
    print("=" * 60)
    print("医疗文档处理器测试")
    print("=" * 60)

    # 默认用虚拟嵌入
    processor = MedicalDocumentProcessor(use_real_embeddings=False)
    print(f"📊 {processor.get_mode_info()}")

    # 创建测试文档
    test_content = """医疗知识测试文档

一、常见疾病症状
1. 感冒：流鼻涕、打喷嚏、喉咙痛、咳嗽
2. 高血压：头晕、头痛、心悸
3. 糖尿病：多饮、多尿、体重下降

二、预防建议
1. 规律作息，充足睡眠
2. 均衡饮食，少盐少糖
3. 适量运动，保持健康体重"""

    with open("temp_test.txt", "w", encoding="utf-8") as f:
        f.write(test_content)

    # 处理文档
    vector_store = processor.process_file("temp_test.txt", "medical_index")

    # 测试检索
    print("\n 测试检索（虚拟嵌入模式下结果不准确，但流程完整）:")
    query = "感冒有什么症状？"
    results = vector_store.similarity_search(query, k=1)

    print(f"查询: {query}")
    print(f"返回: {results[0].page_content[:100]}...")

    # 清理
    os.remove("temp_test.txt")

    print("\n" + "=" * 60)
    print("✅ 测试完成！")
    print(" 提示: 当前使用虚拟嵌入，检索结果不准确")
    print("       但所有RAG流程已验证通过")
    print("       解决SSL问题后，设置 use_real_embeddings=True 即可")
    print("=" * 60)