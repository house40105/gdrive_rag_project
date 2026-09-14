__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import os
from typing import List

# 2. 匯入 LlamaIndex 相關模組
from llama_index.core import (
    VectorStoreIndex, 
    StorageContext, 
    Document,
    Settings
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.ingestion import IngestionPipeline, IngestionCache
from llama_index.core.storage.kvstore import SimpleKVStore
from llama_index.core import PromptTemplate, Settings
# ChromaDB
import chromadb
import config

class RAGEngine:
    def __init__(self):
        # 設定 LLM 模型 (Gemini 2.0 Flash)
        Settings.llm = Gemini(
            model_name=config.LLM_MODEL_NAME, 
            api_key=config.GEMINI_API_KEY
        )
        
        # 設定 本地端中文 Embedding 模型 (完全免 API Key、免去網路連線錯誤)
        Settings.embed_model = HuggingFaceEmbedding(
            model_name=config.EMBED_MODEL_NAME
        )
        
        # 設定 文字切塊策略
        Settings.node_parser = SentenceSplitter(
            chunk_size=config.CHUNK_SIZE, 
            chunk_overlap=config.CHUNK_OVERLAP
        )

        # 初始化 ChromaDB 本地持久化資料庫
        self.db_client = chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)
        self.chroma_collection = self.db_client.get_or_create_collection(config.COLLECTION_NAME)
        self.vector_store = ChromaVectorStore(chroma_collection=self.chroma_collection)
        self.storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
        self.index = None
    
    def sync_documents(self, documents: List[Document]) -> int:
        """增量同步：比對文件 Hash，僅處理變更或新增的文件"""
        cache_dir = "./pipeline_cache"
        os.makedirs(cache_dir, exist_ok=True)
        kvstore_path = os.path.join(cache_dir, "kvstore.json")

        # 修正處 1：使用 from_persist_path 代替 from_persist_dir
        if os.path.exists(kvstore_path):
            kvstore = SimpleKVStore.from_persist_path(kvstore_path)
        else:
            kvstore = SimpleKVStore()

        cache = IngestionCache(cache=kvstore)

        # 建立流水線
        pipeline = IngestionPipeline(
            transformations=[
                Settings.node_parser,
                Settings.embed_model,
            ],
            vector_store=self.vector_store,
            cache=cache
        )

        # 執行管道 (會自動比對，已存在的舊檔不重複切塊與 Embedding)
        nodes = pipeline.run(documents=documents)
        
        # 修正處 2：直接針對 kvstore 進行持久化儲存
        kvstore.persist(kvstore_path)

        # 重新載入最新向量索引
        self.index = VectorStoreIndex.from_vector_store(self.vector_store)
        
        # 回傳本次處理的 Node 數量
        return len(nodes)

    def build_or_load_index(self, documents: List[Document] = None) -> None:
        """建立或載入向量索引"""
        if documents:
            self.index = VectorStoreIndex.from_documents(
                documents,
                storage_context=self.storage_context,
                show_progress=True
            )
        else:
            self.index = VectorStoreIndex.from_vector_store(
                self.vector_store
            )

    # def query(self, user_query: str) -> str:
    #     """執行問答檢索"""
    #     if not self.index:
    #         self.build_or_load_index()

    #     query_engine = self.index.as_query_engine(
    #         similarity_top_k=config.TOP_K,
    #         response_mode="compact"
    #     )
        
    #     response = query_engine.query(user_query)
    #     return str(response)
    def query_obj(self, user_query: str):
        """混合式檢索：有相關文件走 RAG，無相關文件自動回歸一般 LLM 對話"""
        if not self.index:
            self.build_or_load_index()
        
        # 1. 取得初步檢索結果
        retriever = self.index.as_retriever(similarity_top_k=config.TOP_K)
        nodes = retriever.retrieve(user_query)

        # 2. 進行相似度門檻過濾
        processor = SimilarityPostprocessor(similarity_cutoff=config.SIMILARITY_CUTOFF)
        filtered_nodes = processor.postprocess_nodes(nodes)

        qa_template = PromptTemplate(config.HYBRID_SYSTEM_PROMPT_TEXT)

        # 3. 判斷是否有通過門檻的文件
        if not filtered_nodes:
            # 情況 A：完全沒有相關文件 (一般問答/寫程式)
            # 直接使用 LLM 進行回答，不帶任何 Context 限制
            prompt = qa_template.format(
                query_str=user_query, 
                context_str="無相關知識庫文檔資訊。"
            )
            llm_response = Settings.llm.complete(prompt)
            
            # 模擬出與 RAG 相同的 Response 物件結構，保持 app.py 相容
            class StandaloneResponse:
                def __init__(self, text):
                    self.response = text
                    self.source_nodes = []
                def __str__(self):
                    return self.response
                def get_response(self):
                    return self.response
                def get_source_nodes(self):
                    return self.source_nodes
            
            return StandaloneResponse(str(llm_response))

        else:
            # 情況 B：有通過門檻的知識庫文件 (RAG 問答)
            
            query_engine = self.index.as_query_engine(
                similarity_top_k=config.TOP_K,
                node_postprocessors=[processor],
                text_qa_template=qa_template
            )
            return query_engine.query(user_query)


