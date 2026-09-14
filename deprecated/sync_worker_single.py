import argparse
import logging
import sys
from datetime import datetime, timezone
from dateutil import parser as dateutil_parser
from typing import Dict, List

import psycopg2
from psycopg2.extras import execute_values, Json
from pgvector.psycopg2 import register_vector

from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

import config
from drive_loader import DriveService

import hashlib
import os

# 設定 Log 格式 (方便 CLI 與未來的 Systemd 觀察輸出)
logging.basicConfig(
    # level=logging.INFO,
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

class PostgresSyncWorker:
    def __init__(self):
        logging.info("初始化 DB 連線與 Embedding 模型...")
        self.conn = psycopg2.connect(
            host=config.POSTGRES_HOST,
            port=config.POSTGRES_PORT,
            dbname=config.POSTGRES_DB,
            user=config.POSTGRES_USER,
            password=config.POSTGRES_PASSWORD
        )
        self.conn.autocommit = True
        register_vector(self.conn) # 註冊 pgvector 型態支援

        # 初始化向量與切割器 (與 rag_engine 保持一致)
        self.embed_model = HuggingFaceEmbedding(model_name=config.EMBED_MODEL_NAME)
        self.node_parser = SentenceSplitter(
            chunk_size=config.CHUNK_SIZE, 
            chunk_overlap=config.CHUNK_OVERLAP
        )
        self.drive_service = DriveService()

    @staticmethod
    def parse_to_utc_datetime(time_input) -> str | None:
        """將任意格式的字串或 datetime 物件，統一轉為 UTC ISO 字串 (精確到秒)"""
        if not time_input:
            return None
        try:
            if isinstance(time_input, str):
                dt = dateutil_parser.parse(time_input)
            elif isinstance(time_input, datetime):
                dt = time_input
            else:
                return None

            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            
            dt_utc = dt.astimezone(timezone.utc).replace(microsecond=0)
            return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception as e:
            logging.error(f"時間解析失敗 ({time_input}): {str(e)}")
            return None

    def get_existing_files_map(self, folder_id: str) -> Dict[str, datetime]:
        """⚡ 一次性拉出 DB 中該 folder_id 所有檔案的 ID 與 modified_at"""
        with self.conn.cursor() as cur:
            cur.execute("SELECT id, modified_at FROM documents WHERE folder_id = %s;", (folder_id,))
            rows = cur.fetchall()
            return {row[0]: row[1] for row in rows}

    def sync_folder(self, folder_input: str):
        """核心同步邏輯：增量比對與批次寫入"""
        logging.info(f"開始讀取 Google Drive 資料夾: {folder_input}")

        # 紀錄本次同步開始的時間戳記 (以 UTC 為準)
        current_sync_time = datetime.now(timezone.utc)
        
        # 從 Google Drive 載入過濾後的有效文件
        documents = self.drive_service.load_documents_from_folder(folder_input)
        logging.info(f"掃描到 {len(documents)} 個有效檔案，開始進行增量比對...")

        # 預載入所有 DB 時間戳記到 Memory 字典中
        existing_files_map = self.get_existing_files_map(folder_input)

        updated_files_count = 0
        total_chunks_count = 0
        skipped_file_ids = []
        DEFAULT_FALLBACK_TEXT = "N/A"

        for doc in documents:
            file_id = (
                doc.doc_id or 
                doc.metadata.get("file id") or 
                doc.metadata.get("file_id") or 
                doc.metadata.get("id")
            )
            # 若完全抓不到有效 ID，拋出警告並直接跳過該檔案
            if not file_id or str(file_id).strip() in ["", "N/A", "None"]:
                logging.error(f"跳過異常檔案：無法擷取有效的 Google Drive file_id！Metadata: {doc.metadata}")
                continue
            
            # 取得檔案完整路徑
            full_path = (
                doc.metadata.get("file path") or 
                doc.metadata.get("file_path") or 
                doc.metadata.get("file name") or 
                doc.metadata.get("file_name") or 
                DEFAULT_FALLBACK_TEXT
            )
            # 拆分檔名 (file_name) 與 資料夾路徑 (folder_path)
            if full_path != "N/A" and "/" in full_path:
                folder_path = os.path.dirname(full_path)
                file_name = os.path.basename(full_path)
            else:
                folder_path = "Root"
                file_name = full_path
            
            # LOG 紀錄(Metadata information)
            logging.debug(f"[檔案 Metadata 檢查 - {file_name}]")
            for k, v in doc.metadata.items():
                logging.debug(f"   ├─ {k}: {v}")
            
            # 修改時間
            modified_at = (
                doc.metadata.get("modified at") or 
                doc.metadata.get("modified_at") or 
                doc.metadata.get("modified date") or 
                doc.metadata.get("modified_date")
            )
            # 如果以上全都抓不到，印出所有的 key 供排查，並備援為當前時間
            if not modified_at:
                logging.warning(f"檔案 `{file_name}` 未找到修改時間，目前 metadata keys: {list(doc.metadata.keys())}")
                modified_at = datetime.now(timezone.utc).isoformat()
            
            # 增量比對：統一轉為標準 UTC ISO 字串 (精確至秒) 比對
            raw_db_time = existing_files_map.get(file_id)
            existing_dt_str = self.parse_to_utc_datetime(raw_db_time)
            drive_dt_str = self.parse_to_utc_datetime(modified_at)

            
            logging.debug(
                f"\n[比對細節 - {file_name}]\n"
                f"  ├─ DB modified_at 原始值      : {raw_db_time} (型態: {type(raw_db_time).__name__})\n"
                f"  ├─ Google modified_at 原始值  : {modified_at} (型態: {type(modified_at).__name__})\n"
                f"  ├─ DB modified_at 解析後      : {existing_dt_str}\n"
                f"  ├─ Google modified_at 解析後  : {drive_dt_str}\n"
                f"  └─ 比對結果 (==)  : {existing_dt_str == drive_dt_str if existing_dt_str and drive_dt_str else False}"
            )
            
            # 比對成功，加入跳過清單
            if existing_dt_str and drive_dt_str and existing_dt_str == drive_dt_str:
                logging.info(f"跳過未變更檔案: `{file_name}` ({file_id})")
                skipped_file_ids.append(file_id)
                continue
            

            logging.info(f"處理變更/新檔案: `{file_name}` ({file_id})...")
            
            # 計算檔案內文 SHA256 哈希值
            content_bytes = doc.get_content().encode("utf-8")
            file_hash = hashlib.sha256(content_bytes).hexdigest()
            
            # 檔案其他欄位資訊
            mime_type = doc.metadata.get("mime type") or doc.metadata.get("mime_type") or "text/plain"
            author = doc.metadata.get("author") or DEFAULT_FALLBACK_TEXT
            created_at = doc.metadata.get("created at") or doc.metadata.get("created_at")

            logging.debug(
                f"\n[檔案完整解析資訊]\n"
                f"  ├─ File ID           : {file_id}\n"
                f"  ├─ File Name         : {file_name}\n"
                f"  ├─ MIME Type         : {mime_type}\n"
                f"  ├─ Folder ID         : {folder_input}\n"
                f"  ├─ Folder Path       : {folder_path}\n"
                f"  ├─ Full Path (Raw)   : {full_path}\n"
                f"  ├─ Author            : {author}\n"
                f"  ├─ Shared Permissions: {doc.metadata.get('permissions', [])}\n"
                f"  ├─ Created At        : {created_at}\n"
                f"  ├─ Modified At       : {modified_at}\n"
                f"  ├─ File Hash (SHA256): {file_hash}\n"
                f"  └─ Content Length    : {len(content_bytes)} bytes"
            )

            # 切割文字塊 (Chunking)
            nodes = self.node_parser.get_nodes_from_documents([doc])
            if not nodes:
                logging.warning(f"檔案 `{file_name}` 無有效文字內容，跳過處理。")
                continue
            
            # 批次計算向量 (Embedding)
            node_texts = [node.get_content() for node in nodes]
            embeddings = self.embed_model.get_text_embedding_batch(node_texts)

            # 寫入資料庫 (Transactional)
            with self.conn.cursor() as cur:
                # A. 更新或插入文件主表 (documents)
                cur.execute("""
                    INSERT INTO documents (
                        id, file_name, folder_path, mime_type, folder_id, author, 
                        shared_permissions, created_at, modified_at, file_hash, synced_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        file_name = EXCLUDED.file_name,
                        folder_path = EXCLUDED.folder_path,
                        mime_type = EXCLUDED.mime_type,
                        author = EXCLUDED.author,
                        created_at = EXCLUDED.created_at,
                        modified_at = EXCLUDED.modified_at,
                        file_hash = EXCLUDED.file_hash,
                        synced_at = EXCLUDED.synced_at;
                """, (
                    file_id, file_name, folder_path, mime_type, folder_input, author,
                    Json(doc.metadata.get("permissions", [])), created_at, modified_at, file_hash,
                    current_sync_time
                ))

                # B. 清除舊有 Chunks
                cur.execute("DELETE FROM document_chunks WHERE document_id = %s;", (file_id,))

                # C. 批次寫入新 Chunks
                chunk_data = [
                    (file_id, idx, node.get_content(), embed, Json(node.metadata))
                    for idx, (node, embed) in enumerate(zip(nodes, embeddings))
                ]

                execute_values(
                    cur,
                    """
                    INSERT INTO document_chunks (document_id, chunk_index, content, embedding, metadata)
                    VALUES %s;
                    """,
                    chunk_data,
                    template="(%s, %s, %s, %s::vector, %s)"
                )

            updated_files_count += 1
            total_chunks_count += len(nodes)
            logging.info(f"檔案 `{file_name}` 同步完成 (產生 {len(nodes)} 個區塊)")

        # 批次刷新所有跳過檔案的 synced_at
        if skipped_file_ids:
            with self.conn.cursor() as cur:
                cur.execute(
                    "UPDATE documents SET synced_at = %s WHERE id = ANY(%s);",
                    (current_sync_time, skipped_file_ids)
                )

        
        # 防衛機制：如果掃描到 0 個檔案，但 DB 內原本有資料，極有可能是 Loader 報錯崩潰！
        # 為了避免誤刪整個資料庫，當 documents 為空時，強制跳過清理流程。
        if len(documents) == 0:
            logging.warning("本次同步的有效檔案數為 0，為防止 Loader 異常導致誤刪資料，跳過 Garbage Collection 清理步驟！")
            deleted_count = 0
        else:
            # 批次刪除已被移除的雲端檔案
            with self.conn.cursor() as cur:
                cur.execute("""
                    DELETE FROM documents 
                    WHERE folder_id = %s AND synced_at < %s;
                """, (folder_input, current_sync_time))
                deleted_count = cur.rowcount

        total_files_count = len(documents)
        skipped_files_count = len(skipped_file_ids)
        logging.info(
            f"同步任務結束！掃描總數: {total_files_count} 個檔案 | "
            f"跳過: {skipped_files_count} 個 | "
            f"更新: {updated_files_count} 個 | "
            f"清理: {deleted_count} 個 | "
            f"共處理 {total_chunks_count} 個文字塊。"
        )

    def close(self):
        if self.conn:
            self.conn.close()

# =====================================================================
# CLI 進入點 (支援手動帶參數與預設執行)
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Google Drive 知識庫獨立同步背景服務")
    parser.add_argument("--folder", type=str, help="指定要同步的 Google Drive Folder ID 或網址")
    args = parser.parse_args()

    target_folder = args.folder or config.DEFAULT_SYNC_FOLDER_ID

    if not target_folder:
        logging.error("錯誤：未提供 Folder ID，請帶入 --folder 參數或在 .env 設定 DEFAULT_SYNC_FOLDER_ID")
        sys.exit(1)

    worker = None
    try:
        worker = PostgresSyncWorker()
        worker.sync_folder(target_folder)
    except Exception as e:
        logging.error(f"同步過程中發生未預期例外: {str(e)}", exc_info=True)
        sys.exit(1)
    finally:
        if worker:
            worker.close()