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

class RAGEngine:
    def __init__(self):
        # 1. 設定 LLM 與 Embedding
        Settings.llm = Gemini(
            model_name=config.LLM_MODEL_NAME, 
            api_key=config.GEMINI_API_KEY
        )
        Settings.embed_model = HuggingFaceEmbedding(
            model_name=config.EMBED_MODEL_NAME
        )
        Settings.node_parser = SentenceSplitter(
            chunk_size=config.CHUNK_SIZE, 
            chunk_overlap=config.CHUNK_OVERLAP
        )

        # 2. 建立原生 psycopg2 連線池 (對齊 PostgresSyncWorker)
        self.conn = psycopg2.connect(
            host=config.POSTGRES_HOST,
            port=config.POSTGRES_PORT,
            dbname=config.POSTGRES_DB,
            user=config.POSTGRES_USER,
            password=config.POSTGRES_PASSWORD
        )

        # 3. 載入 BGE Reranker 模型
        self.reranker = FlagEmbeddingReranker(
            top_n=config.RERANK_TOP_K, 
            model=config.RERANKER_MODEL_NAME
        )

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
            prompt = qa_template.format(
                query_str=user_query, 
                context_str="No relevant context available from the knowledge base."
            )
            llm_response = Settings.llm.complete(prompt)
            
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
            
            return StandaloneResponse(text=str(llm_response.text), debug=debug_info)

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