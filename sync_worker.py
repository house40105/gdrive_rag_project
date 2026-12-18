import argparse
import logging
import sys
from datetime import datetime, timezone
from dateutil import parser as dateutil_parser
from typing import Dict, List
from collections import defaultdict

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
        """核心同步邏輯：以 file_id 為單位進行去重、增量比對與批次寫入"""
        logging.info(f"開始讀取 Google Drive 資料夾: {folder_input}")

        # 紀錄本次同步開始的時間戳記 (以 UTC 為準)
        current_sync_time = datetime.now(timezone.utc)
        
        # 從 Google Drive 載入過濾後的有效文件
        raw_documents = self.drive_service.load_documents_from_folder(folder_input)
        # logging.info(f"掃描到 {len(raw_documents)} 個有效檔案，開始進行增量比對...")

        # 依據 file_id 進行單檔 Grouping 去重
        grouped_documents = defaultdict(list)
        for doc in raw_documents:
            file_id = (
                doc.doc_id or 
                doc.metadata.get("file id") or 
                doc.metadata.get("file_id") or 
                doc.metadata.get("id")
            )
            if not file_id or str(file_id).strip() in ["", "N/A", "None"]:
                logging.error(f"跳過異常無 ID 檔案 Metadata: {doc.metadata}")
                continue
            grouped_documents[file_id].append(doc)
        total_physical_files = len(grouped_documents)
        logging.info(f"掃描到 {total_physical_files} 個實體檔案，開始進行增量比對...")

        # 預載入所有 DB 時間戳記到 Memory 字典中
        existing_files_map = self.get_existing_files_map(folder_input)

        updated_files_count = 0
        total_chunks_count = 0
        skipped_file_ids = []
        DEFAULT_FALLBACK_TEXT = "N/A"

        # 💡 關鍵 2：以「實體檔案 (file_id)」為單位迭代比對
        for file_id, doc_list in grouped_documents.items():
            # 取第一頁/第一個 Document 作為整體 Metadata 代表
            primary_doc = doc_list[0]
            
            full_path = (
                primary_doc.metadata.get("file path") or 
                primary_doc.metadata.get("file_path") or 
                primary_doc.metadata.get("file name") or 
                primary_doc.metadata.get("file_name") or 
                DEFAULT_FALLBACK_TEXT
            )
            
            if full_path != "N/A" and "/" in full_path:
                folder_path = os.path.dirname(full_path)
                file_name = os.path.basename(full_path)
            else:
                folder_path = "Root"
                file_name = full_path

            modified_at = (
                primary_doc.metadata.get("modified at") or 
                primary_doc.metadata.get("modified_at") or 
                primary_doc.metadata.get("modified date") or 
                primary_doc.metadata.get("modified_date")
            )
            if not modified_at:
                logging.warning(f"檔案 `{file_name}` 未找到修改時間，備援為當前時間。")
                modified_at = datetime.now(timezone.utc).isoformat()

            # 增量比對 (實體檔案只比對 1 次)
            raw_db_time = existing_files_map.get(file_id)
            existing_dt_str = self.parse_to_utc_datetime(raw_db_time)
            drive_dt_str = self.parse_to_utc_datetime(modified_at)

            logging.debug(
                f"\n[比對細節 - {file_name}]\n"
                f"  ├─ File ID           : {file_id}\n"
                f"  ├─ 包含 Page/Slide 數: {len(doc_list)}\n"
                f"  ├─ DB modified_at    : {existing_dt_str}\n"
                f"  ├─ Google modified_at: {drive_dt_str}\n"
                f"  └─ 比對結果 (==)     : {existing_dt_str == drive_dt_str if existing_dt_str and drive_dt_str else False}"
            )

            # 比對未變更：加入跳過清單
            if existing_dt_str and drive_dt_str and existing_dt_str == drive_dt_str:
                logging.info(f"跳過未變更檔案: `{file_name}` ({file_id})")
                skipped_file_ids.append(file_id)
                continue

            logging.info(f"處理變更/新檔案: `{file_name}` (ID: {file_id}, 共 {len(doc_list)} 頁)...")

            # 計算整份檔案的內容 SHA256 哈希值
            combined_content = "\n\n".join([d.get_content() for d in doc_list])
            content_bytes = combined_content.encode("utf-8")
            file_hash = hashlib.sha256(content_bytes).hexdigest()

            mime_type = primary_doc.metadata.get("mime type") or primary_doc.metadata.get("mime_type") or "text/plain"
            author = primary_doc.metadata.get("author") or DEFAULT_FALLBACK_TEXT
            created_at = primary_doc.metadata.get("created at") or primary_doc.metadata.get("created_at")
            permissions_data = (primary_doc.metadata.get("permissions") or primary_doc.metadata.get("shared_permissions") or [])

            # 💡 關鍵 3：將該 file_id 的所有 Slide/Page 通通傳給切塊器 (SentenceSplitter)
            nodes = self.node_parser.get_nodes_from_documents(doc_list)
            if not nodes:
                logging.warning(f"檔案 `{file_name}` 切割後無有效文字區塊，跳過處理。")
                continue

            # 批次計算向量 (Embedding)
            node_texts = [node.get_content() for node in nodes]
            embeddings = self.embed_model.get_text_embedding_batch(node_texts)

            # 寫入資料庫 (Single Transaction)
            with self.conn.cursor() as cur:
                # A. 寫入或更新文件主表 (documents)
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
                        shared_permissions = EXCLUDED.shared_permissions,
                        created_at = EXCLUDED.created_at,
                        modified_at = EXCLUDED.modified_at,
                        file_hash = EXCLUDED.file_hash,
                        synced_at = EXCLUDED.synced_at;
                """, (
                    file_id, file_name, folder_path, mime_type, folder_input, author,
                    Json(permissions_data), created_at, modified_at, file_hash,
                    current_sync_time
                ))

                # B. 清除此檔案過去舊有的所有 Chunks
                cur.execute("DELETE FROM document_chunks WHERE document_id = %s;", (file_id,))

                # C. 一次性批次寫入新 Chunks
                # chunk_data = [
                #     (file_id, idx, node.get_content(), embed, Json(node.metadata))
                #     for idx, (node, embed) in enumerate(zip(nodes, embeddings))
                # ]
                allowed_users = []
                allowed_domains = []
                for perm in permissions_data:
                    if perm.get("type") == "user" and perm.get("emailAddress"):
                        allowed_users.append(perm["emailAddress"].lower())
                    elif perm.get("type") == "domain" and perm.get("domain"):
                        allowed_domains.append(perm["domain"].lower())

                chunk_data = []
                for idx, (node, embed) in enumerate(zip(nodes, embeddings)):
                    slim_meta = {
                        "file_name": file_name,
                        "allowed_users": allowed_users,
                        "allowed_domains": allowed_domains
                    }
                    chunk_data.append((file_id, idx, node.get_content(), embed, Json(slim_meta)))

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
            logging.info(f"檔案 `{file_name}` 同步完成 (共 {len(doc_list)} 頁 ➔ 產生 {len(nodes)} 個文字區塊)")

        # 批次刷新所有跳過檔案的 synced_at
        if skipped_file_ids:
            with self.conn.cursor() as cur:
                cur.execute(
                    "UPDATE documents SET synced_at = %s WHERE id = ANY(%s);",
                    (current_sync_time, skipped_file_ids)
                )

        # 防衛機制：防止讀取極端異常導致誤刪資料
        if total_physical_files == 0:
            logging.warning("本次同步的有效檔案數為 0，為防止 Loader 異常導致誤刪資料，跳過 Garbage Collection 清理步驟！")
            deleted_count = 0
        else:
            # 刪除已不存在雲端的舊檔案 (Garbage Collection)
            with self.conn.cursor() as cur:
                cur.execute("""
                    DELETE FROM documents 
                    WHERE folder_id = %s AND synced_at < %s;
                """, (folder_input, current_sync_time))
                deleted_count = cur.rowcount

        skipped_files_count = len(skipped_file_ids)
        logging.info(
            f"同步任務結束！掃描實體檔案: {total_physical_files} 個 | "
            f"跳過: {skipped_files_count} 個 | "
            f"更新: {updated_files_count} 個 | "
            f"清理: {deleted_count} 個 | "
            f"共寫入 {total_chunks_count} 個文字區塊。"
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