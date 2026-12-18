import logging
import os
import re
from typing import List, Any, Dict

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build

from llama_index.core import Document
from llama_index.core.readers.base import BaseReader
from llama_index.readers.google import GoogleDriveReader

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

# 對靜態黑名單副檔名進行快速跳過
class DummySafeReader(BaseReader):
    def load_data(self, file: Any, extra_info: Any = None) -> List[Document]:
        file_path = str(file)
        logging.warning(f"自動跳過黑名單副檔名檔案: `{os.path.basename(file_path)}`")
        return []

class DriveService:
    def __init__(self, credentials_path: str = "credentials.json", token_path: str = "token.json"):
        self.credentials_path = credentials_path
        self.token_path = token_path

    def _get_google_service(self):
        """建立並取得標準原生 Google Drive API Client Service"""
        creds = None
        if os.path.exists(self.token_path):
            creds = Credentials.from_authorized_user_file(self.token_path, SCOPES)
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(self.credentials_path, SCOPES)
                creds = flow.run_local_server(port=0)
            with open(self.token_path, "w") as token:
                token.write(creds.to_json())
        return build("drive", "v3", credentials=creds)

    def _extract_folder_id(self, folder_input: str) -> str:
        """從整串網址或純字串中自動提取 Folder ID"""
        match = re.search(r"folders/([a-zA-Z0-9_-]+)", folder_input)
        if match:
            return match.group(1)
        return folder_input.strip()

    def _get_all_file_metas_recursive(self, service, folder_id: str, current_path: str = "") -> List[Dict[str, str]]:
        """遞迴走訪所有子資料夾，獲取所有檔案 Metadata"""
        file_metas = []
        page_token = None
        query = f"'{folder_id}' in parents and trashed = false"

        while True:
            response = service.files().list(
                q=query,
                spaces='drive',
                # fields='nextPageToken, files(id, name, mimeType)',
                fields='nextPageToken, files(id, name, mimeType, permissions, owners, createdTime, modifiedTime)',
                pageToken=page_token,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True
            ).execute()

            for f in response.get('files', []):
                mime_type = f.get('mimeType')
                f_id = f.get('id')
                f_name = f.get('name')
                relative_path = f"{current_path}/{f_name}" if current_path else f_name

                if mime_type == 'application/vnd.google-apps.folder':
                    # 遞迴走訪子資料夾
                    file_metas.extend(self._get_all_file_metas_recursive(service, f_id, relative_path))
                else:
                    file_metas.append({
                        'id': f_id,
                        'name': f_name,
                        'path': relative_path,
                        'permissions': f.get('permissions', []),
                        'owners': f.get('owners', []),
                        'createdTime': f.get('createdTime'),
                        'modifiedTime': f.get('modifiedTime')
                    })

            page_token = response.get('nextPageToken', None)
            if page_token is None:
                break

        return file_metas

    def load_documents_from_folder(self, folder_input: str) -> List[Document]:
        folder_id = self._extract_folder_id(folder_input)
        try:
            if not os.path.exists(self.token_path):
                os.environ["BROWSER"] = "echo"

            # 1. 初始化原生 Google Drive Service
            service = self._get_google_service()

            # 2. 準備 LlamaIndex GoogleDriveReader
            dummy_reader = DummySafeReader()
            default_ignored_exts = [
                ".exe", ".bin", ".zip", ".rar", ".7z", ".tar", ".gz", ".iso", ".ini", ".sys"
            ]
            file_extractor = {ext: dummy_reader for ext in default_ignored_exts}

            reader = GoogleDriveReader(
                credentials_path=self.credentials_path,
                token_path=self.token_path,
                file_extractor=file_extractor,
                raise_on_error=False
            )

            # 3. 遞迴拉出所有層級的檔案 Meta 清單
            drive_files = self._get_all_file_metas_recursive(service, folder_id)

            documents = []
            
            # 4. 單檔 Try-Except 獨立隔離載入
            for file_info in drive_files:
                f_id = file_info.get("id")
                f_name = file_info.get("name", "Unknown")
                f_path = file_info.get("path", f_name)

                try:
                    single_docs = reader.load_data(file_ids=[f_id])
                    if single_docs:
                        for doc in single_docs:
                            doc.metadata["file path"] = f_path
                            doc.metadata["file name"] = f_name
                            doc.metadata["permissions"] = file_info.get("permissions", [])
                            documents.append(doc)
                except Exception as file_err:
                    # 遭遇壞檔或欠缺第三方套件 (如 python-pptx) 時，僅印出警告並 continue 處理下一檔
                    logging.warning(f"檔案解析失敗已自動 Skip: `{f_path}` (ID: {f_id}) | 錯誤: {str(file_err)}")
                    continue

            logging.debug(f"================ [DriveLoader 成功載入檔案數: {len(documents)}] ================")
            for idx, doc in enumerate(documents, start=1):
                doc_id = doc.doc_id or doc.metadata.get("file id") or doc.metadata.get("id") or "N/A"
                doc_name = doc.metadata.get("file path") or doc.metadata.get("file name") or "N/A"
                
                logging.debug(f"[Drive File #{idx}] - {doc_name} (ID: {doc_id})")
                for k, v in doc.metadata.items():
                    logging.debug(f"   ├─ {k}: {v}")
            logging.debug("========================================================================\n")

            clean_docs = []
            for doc in documents:
                content = doc.get_content()
                is_binary_junk = "[Content_Types].xml" in content and "PK\x03\x04" in content
                if not is_binary_junk:
                    clean_docs.append(doc)

            return clean_docs

        except Exception as e:
            logging.error(f"讀取 Google Drive 過程發生未預期例外: {str(e)}")
            raise RuntimeError(f"Google Drive 讀取失敗: {str(e)}")