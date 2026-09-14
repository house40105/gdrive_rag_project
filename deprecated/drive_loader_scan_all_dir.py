import logging
import os
import re
from typing import List
from llama_index.core import Document
from llama_index.readers.google import GoogleDriveReader

import logging

class DriveService:
    def __init__(self, credentials_path: str = "credentials.json", token_path: str = "token.json"):
        self.credentials_path = credentials_path
        self.token_path = token_path

    def _extract_folder_id(self, folder_input: str) -> str:
        """從整串網址或純字串中自動提取 Folder ID"""
        match = re.search(r"folders/([a-zA-Z0-9_-]+)", folder_input)
        if match:
            return match.group(1)
        return folder_input.strip()

    def load_documents_from_folder(self, folder_input: str) -> List[Document]:
        folder_id = self._extract_folder_id(folder_input)
        try:
            # 如果 token.json 不存在，強制使用主機 Console 提示，不要試圖自動打開本機瀏覽器
            if not os.path.exists(self.token_path):
                os.environ["BROWSER"] = "echo"

            # 確保只抓取未被移入垃圾桶的檔案 (trashed = false)
            query_str = f"trashed = false"
            reader = GoogleDriveReader(
                credentials_path=self.credentials_path,
                token_path=self.token_path
            )
            documents = reader.load_data(folder_id=folder_id, query_string=query_str)

            if documents is None:
                logging.warning("⚠️ GoogleDriveReader 回傳 None，轉換為空列表。")
                documents = []

            logging.debug(f"\n================ [DriveLoader 載入檔案總數: {len(documents)}] ================")
            for idx, doc in enumerate(documents, start=1):
                file_id = doc.doc_id or doc.metadata.get("file id") or doc.metadata.get("id") or "N/A"
                file_name = doc.metadata.get("file path") or doc.metadata.get("file name") or "N/A"
                
                logging.debug(f"\n[Drive File #{idx}] - {file_name} (ID: {file_id})")
                for k, v in doc.metadata.items():
                    logging.debug(f"   ├─ {k}: {v}")
            logging.debug("========================================================================\n")
            
            clean_docs = []
            for doc in documents:
                content = doc.get_content()
                metadata = doc.metadata
                
                # 1. 跳過垃圾桶內的檔案
                is_trashed = (
                    metadata.get("is_trashed") or 
                    metadata.get("trashed") or 
                    metadata.get("isTrashed") or 
                    False
                )
                
                # 2. 檢測二進位壞檔（防止極少數損壞的 Word/ZIP 被當成文字讀入）
                is_binary_junk = "[Content_Types].xml" in content and "PK\x03\x04" in content
                
                if not is_trashed and not is_binary_junk:
                    clean_docs.append(doc)

            return clean_docs
            
        except Exception as e:
            logging.error(f"讀取 Google Drive 過程發生例外: {str(e)}")
            raise RuntimeError(f"Google Drive 讀取失敗: {str(e)}")