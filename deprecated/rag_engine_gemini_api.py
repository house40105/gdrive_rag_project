__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import chromadb
from typing import List
from llama_index.core import (
    VectorStoreIndex, 
    StorageContext, 
    Document,
    Settings
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.gemini import GeminiEmbedding
import config

class RAGEngine:
    def __init__(self):
        # 1. 初始化 全局模型與切塊策略 (Global Settings)
        Settings.llm = Gemini(model_name=config.LLM_MODEL_NAME, api_key=config.GEMINI_API_KEY)
        Settings.embed_model = GeminiEmbedding(model_name=config.EMBED_MODEL_NAME, api_key=config.GEMINI_API_KEY)
        Settings.node_parser = SentenceSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)

        # 2. 初始化 ChromaDB 本地持久化資料庫
        self.db_client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
        self.chroma_collection = self.db_client.get_or_create_collection(config.COLLECTION_NAME)
        
        # 3. 建立 LlamaIndex 與 ChromaDB 的橋樑
        self.vector_store = ChromaVectorStore(chroma_collection=self.chroma_collection)
        self.storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
        
        self.index = None

    def build_or_load_index(self, documents: List[Document] = None) -> None:
        """
        若有傳入 documents 則更新索引；否則載入既有索引
        """
        if documents:
            # 將 Documents 切成 Nodes，算出 Embedding，寫入 ChromaDB
            self.index = VectorStoreIndex.from_documents(
                documents,
                storage_context=self.storage_context,
                show_progress=True
            )
        else:
            # 直接從現有的 ChromaVectorStore 載入
            self.index = VectorStoreIndex.from_vector_store(
                self.vector_store
            )

    def query(self, user_query: str) -> str:
        """
        執行 RAG 問答
        """
        if not self.index:
            self.build_or_load_index()

        # 配置 Query Engine
        query_engine = self.index.as_query_engine(
            similarity_top_k=config.TOP_K,
            response_mode="compact" # 將 Top-K context 緊湊組裝，降低 Prompt Token
        )
        
        response = query_engine.query(user_query)
        return str(response)