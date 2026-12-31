import os
import psycopg2
from typing import List, Dict, Any

# 匯入 LlamaIndex 相關模組
from llama_index.core import Settings, PromptTemplate
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.core.node_parser import SentenceSplitter
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Reranker & Postprocessor
from llama_index.postprocessor.flag_embedding_reranker import FlagEmbeddingReranker
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.response_synthesizers import get_response_synthesizer

import config
import logging

class RAGEngine:
    def __init__(self):
        # 1. 設定 LLM 與 Embedding
        self._init_llm()
        Settings.embed_model = HuggingFaceEmbedding(
            model_name=config.EMBED_MODEL_NAME
        )
        Settings.node_parser = SentenceSplitter(
            chunk_size=config.CHUNK_SIZE, 
            chunk_overlap=config.CHUNK_OVERLAP
        )

        # 2. 建立原生 psycopg2 連線池
        # self.conn = psycopg2.connect(
        #     host=config.POSTGRES_HOST,
        #     port=config.POSTGRES_PORT,
        #     dbname=config.POSTGRES_DB,
        #     user=config.POSTGRES_USER,
        #     password=config.POSTGRES_PASSWORD
        # )
        self.conn = None
        self._connect_db()  # 嘗試連線，但允許失敗
        self.llm_init_error = None # 記錄 LLM 初始化時的錯誤

        # 3. 載入 BGE Reranker 模型
        self.reranker = FlagEmbeddingReranker(
            top_n=config.RERANK_TOP_K, 
            model=config.RERANKER_MODEL_NAME
        )

    def _connect_db(self):
        """嘗試建立 PostgreSQL 資料庫連線"""
        try:
            self.conn = psycopg2.connect(
                host=config.POSTGRES_HOST,
                port=config.POSTGRES_PORT,
                dbname=config.POSTGRES_DB,
                user=config.POSTGRES_USER,
                password=config.POSTGRES_PASSWORD
            )
            logging.info("Successfully connected to PostgreSQL.")
        except Exception as e:
            logging.warning(f"Failed to connect to PostgreSQL: {e}")
            self.conn = None
    
    def _init_llm(self):
        """嘗試初始化 Gemini LLM"""
        try:
            # 初始化 Gemini，若 Key 錯會在此處丟出 Exception
            Settings.llm = Gemini(
                model_name=config.LLM_MODEL_NAME,
                api_key=config.GEMINI_API_KEY
            )
            
            self.llm_init_error = None
        except Exception as e:
            logging.warning(f"Failed to initialize Gemini LLM: {e}")
            Settings.llm = None
            self.llm_init_error = e  # 保存 Exception 供健康檢查使用
    
    def is_db_connected(self) -> bool:
        """輕量檢查 PostgreSQL 連線狀態，斷線時自動嘗試重新連線"""
        try:
            # 若當前無連線或連線已關閉，嘗試重新連線
            if self.conn is None or self.conn.closed != 0:
                self._connect_db()

            if self.conn is None:
                return False

            # 測試執行 SELECT 1
            with self.conn.cursor() as cur:
                cur.execute("SELECT 1;")
                return True
        except Exception as e:
            logging.warning(f"DB ping check failed: {e}")
            self.conn = None
            return False
    
    def get_db_stats(self) -> dict:
        """取得資料庫目前的統計資訊"""
        stats = {
            "total_documents": 0,
            "total_chunks": 0,
            "last_synced_at": "無資料"
        }
        if not self.is_db_connected():
            return stats

        try:
            with self.conn.cursor() as cur:
                # 1. 統計文件總數與最新同步時間
                cur.execute("""
                    SELECT 
                        COUNT(*), 
                        TO_CHAR(MAX(synced_at), 'YYYY-MM-DD HH24:MI')
                    FROM documents;
                """)
                row = cur.fetchone()
                if row:
                    stats["total_documents"] = row[0] or 0
                    stats["last_synced_at"] = row[1] or "尚未同步"

                # 2. 統計向量區塊 (Chunks) 總數量
                cur.execute("SELECT COUNT(*) FROM document_chunks;")
                chunk_row = cur.fetchone()
                if chunk_row:
                    stats["total_chunks"] = chunk_row[0] or 0

        except Exception as e:
            logging.warning(f"取得 DB 統計數據失敗: {e}")

        return stats
    
    def ping_llm_api(self) -> tuple[bool, str]:
        """測試 Gemini API 連線與 API Key 狀態"""
        # 1. 檢查是否有 Key
        if not config.GEMINI_API_KEY:
            return False, "未設定 API KEY"

        # 2. 檢查初始化階段是否就已失敗
        if self.llm_init_error is not None or Settings.llm is None:
            err_str = str(self.llm_init_error)
            if "Unauthenticated" in err_str or "401" in err_str or "API_KEY_INVALID" in err_str:
                return False, "API Key 無效或驗證失敗 (401)"
            return False, f"初始化失敗: {err_str[:25]}..."

        # 3. 嘗試發送 Request 測試
        try:
            response = Settings.llm.complete("ping")
            if response and response.text:
                return True, "API 連線正常"
            return False, "API 未回應內容"
        except Exception as e:
            err_str = str(e)
            if "ResourceExhausted" in err_str or "429" in err_str:
                return False, "API 配額超出上限 (429)"
            elif "Unauthenticated" in err_str or "401" in err_str:
                return False, "API Key 無效 (401)"
            else:
                return False, f"連線失敗: {err_str[:25]}..."

    def _retrieve_pgvector(self, query_str: str, top_k: int = 15) -> List[NodeWithScore]:
        """⚡ 原生 pgvector 向量檢索：直接 JOIN documents 取得完整的檔名與路徑"""
        query_embedding = Settings.embed_model.get_query_embedding(query_str)
        
        # 使用 1 - (embedding <=> query_embedding) 計算 Cosine 相似度 (0 ~ 1)
        sql = """
            SELECT 
                c.content,
                c.metadata AS chunk_meta,
                d.file_name,
                d.folder_path,
                d.id AS document_id,
                1 - (c.embedding <=> %s::vector) AS similarity
            FROM document_chunks c
            JOIN documents d ON c.document_id = d.id
            ORDER BY c.embedding <=> %s::vector ASC
            LIMIT %s;
        """
        
        nodes_with_score = []
        with self.conn.cursor() as cur:
            cur.execute(sql, (query_embedding, query_embedding, top_k))
            rows = cur.fetchall()
            
            for row in rows:
                content, chunk_meta, file_name, folder_path, doc_id, similarity = row
                
                # 組合完備的 Metadata
                combined_meta = chunk_meta or {}
                combined_meta.update({
                    "file_name": file_name,
                    "file_path": f"{folder_path}/{file_name}" if folder_path != "Root" else file_name,
                    "file_id": doc_id
                })

                node = TextNode(
                    text=content,
                    metadata=combined_meta
                )
                
                nodes_with_score.append(NodeWithScore(node=node, score=float(similarity)))

        return nodes_with_score

    def build_or_load_index(self) -> None:
        """保持介面相容"""
        pass

    def query_obj(self, user_query: str):
        """混合式檢索：Native PGVector 向量粗篩 + Reranker 重排 + 門檻過濾"""
        debug_info = {
            "initial_nodes": [],
            "reranked_nodes": [],
            "passed_cutoff": False
        }
        
        # 1. Native PGVector 向量粗篩
        initial_nodes = self._retrieve_pgvector(user_query, top_k=config.INITIAL_TOP_K)

        debug_info["initial_nodes"] = [
            {
                "file_name": node.node.metadata.get("file_name") or "未知檔案",
                "score": round(node.score, 4) if node.score else 0.0,
                "text": node.node.get_content()[:100]
            }
            for node in initial_nodes
        ]

        # 2. Reranker 二次深度重排
        reranked_nodes = self.reranker.postprocess_nodes(
            initial_nodes, 
            query_str=user_query
        )

        debug_info["reranked_nodes"] = [
            {
                "file_name": node.node.metadata.get("file_name") or "未知檔案",
                "score": round(node.score, 4) if node.score else 0.0,
                "text": node.node.get_content()[:100]
            }
            for node in reranked_nodes
        ]

        # 3. 相似度門檻過濾
        processor = SimilarityPostprocessor(similarity_cutoff=config.SIMILARITY_CUTOFF)
        filtered_nodes = processor.postprocess_nodes(reranked_nodes)
        debug_info["passed_cutoff"] = len(filtered_nodes) > 0

        qa_template = PromptTemplate(config.HYBRID_SYSTEM_PROMPT_TEXT)

        # 4. 判斷是否有通過門檻的文件
        if not filtered_nodes:
            class StandaloneResponse:
                def __init__(self, text: str = "", debug: dict = None):
                    self.response = text
                    self.source_nodes = []
                    self.debug_info = debug or {}
                def __str__(self):
                    return self.response
                def get_response(self):
                    return self.response
                def get_source_nodes(self):
                    return self.source_nodes
            
            # prompt = qa_template.format(
            #     query_str=user_query, 
            #     context_str="No relevant context available from the knowledge base."
            # )
            # llm_response = Settings.llm.complete(prompt)
            # return StandaloneResponse(text=str(llm_response.text), debug=debug_info)

            fallback_msg = "No relevant context available from the knowledge base.。"
            return StandaloneResponse(text=fallback_msg, debug=debug_info)
            
            

        else:
            synthesizer = get_response_synthesizer(
                text_qa_template=qa_template,
                response_mode="compact"
            )
            
            res = synthesizer.synthesize(
                query=user_query,
                nodes=filtered_nodes
            )
            
            res.debug_info = debug_info
            return res