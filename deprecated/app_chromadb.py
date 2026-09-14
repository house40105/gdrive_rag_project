import os

# source venv/bin/activate
# streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.fileWatcherType none

os.environ["GRPC_DNS_RESOLVER"] = "native"
os.environ["GAI_STRERROR_BUFFER_SIZE"] = "1024"

import streamlit as st
import config
from drive_loader import DriveService
from rag_engine import RAGEngine

# 頁面配置
st.set_page_config(page_title="Google Drive 智庫助理", page_icon="📚", layout="wide")

# 初始化 Session State (確保跨渲染不遺失物件)
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = RAGEngine()
    # 嘗試載入本地既有索引
    st.session_state.rag_engine.build_or_load_index()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar：資料同步控制區
with st.sidebar:
    st.header("⚙️ 資料同步設定")
    folder_input = st.text_input("Google Drive 資料夾 ID 或網址")
    
    if st.button("🔄 開始同步並建立索引"):
        if not folder_input:
            st.error("請輸入資料夾 ID 或網址！")
        else:
            with st.spinner("正在比對 Google Drive 文件變更..."):
                try:
                    drive_service = DriveService()
                    documents = drive_service.load_documents_from_folder(folder_input)
                    
                    # 呼叫增量同步方法
                    updated_nodes_count = st.session_state.rag_engine.sync_documents(documents)
                    
                    st.success(f"同步完成！本次更新/處理了 {updated_nodes_count} 個文字塊。")
                except Exception as e:
                    st.error(f"同步失敗: {str(e)}")

# 主畫面：Chatbot 介面
st.title("知識庫問答")

# 渲染歷史對話紀錄
for message in st.session_state.messages:
    avatar = config.AVATAR_USER_ICON if message["role"] == "user" else config.AVATAR_BOT_ICON
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

        # 歷史紀錄的來源展頁
        if message.get("sources"):
            with st.expander("📚 查看參考來源文檔"):
                for i, node in enumerate(message["sources"], 1):
                    metadata = node.node.metadata
                    file_name = metadata.get("file_name") or metadata.get("file_path") or "未知檔案"
                    score = f"{node.score:.2f}" if node.score else "N/A"
                    st.markdown(f"**來源 {i}：`{file_name}` (相關度分數: {score})**")
                    st.caption(node.node.get_content().strip())
                    st.divider()

# 處理使用者提問
# if prompt := st.chat_input("請輸入關於資料夾文件的問題..."):
#     # 顯示使用者訊息
#     st.session_state.messages.append({"role": "user", "content": prompt})
#     with st.chat_message("user"):
#         st.markdown(prompt)

#     # 生成 AI 回答
#     with st.chat_message("assistant"):
#         with st.spinner("檢索檔案並思考中..."):
#             answer = st.session_state.rag_engine.query(prompt)
#             st.markdown(answer)
    
#     st.session_state.messages.append({"role": "assistant", "content": answer})


if prompt := st.chat_input("請輸入關於資料夾文件的問題..."):
    # 1. 顯示使用者問題
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=config.AVATAR_USER_ICON):
        st.markdown(prompt)

    # 2. 生成 AI 回答與來源
    with st.chat_message("assistant", avatar=config.AVATAR_BOT_ICON):
        with st.spinner("檢索檔案並思考中..."):
            try:
                # 取得 LlamaIndex 的 Response 物件 (包含答案與 source_nodes)
                response_obj = st.session_state.rag_engine.query_obj(prompt)
                answer_text = str(response_obj)
            
                # 印出主答案
                st.markdown(answer_text)
            
                # 顯示參考來源 (以 Expanders 呈現)
                if hasattr(response_obj, "source_nodes") and response_obj.source_nodes:
                    with st.expander("📚 查看參考來源文檔"):
                        for i, node in enumerate(response_obj.source_nodes, 1):
                            metadata = node.node.metadata
                            # 取得檔案名稱與頁數/檔名資訊
                            # 支援多種 GoogleDriveReader 常見的檔名 Key 格式
                            file_name = (
                                metadata.get("file_name") or 
                                metadata.get("file name") or 
                                metadata.get("file_path") or 
                                metadata.get("file path") or 
                                "未知檔案"
                            )
                            # st.write("Metadata 結構:", node.node.metadata)
                            score = f"{node.score:.2f}" if node.score else "N/A"
                            
                            st.markdown(f"**來源 {i}：`{file_name}` (相關度分數: {score})**")
                            # 顯示實際被採用的內文段落
                            st.caption(node.node.get_content().strip())
                            st.divider()
                
                # DEBUG 面板：透過 .env 讀取的開關控制是否顯示
                if config.ENABLE_DEBUG_PANEL and hasattr(response_obj, "debug_info"):
                    debug = response_obj.debug_info
                    with st.expander("🛠️ DEBUG：DB 檢索與 Reranker 比對過程"):
                        st.write(f"**門檻過濾結果：** {'✅ 通過 RAG 流程' if debug['passed_cutoff'] else '❌ 未通過門檻，退回一般 LLM 對話'}")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("1. ChromaDB 向量粗篩 (Top-10)")
                            for idx, item in enumerate(debug["initial_nodes"], 1):
                                st.caption(f"**[{idx}] `{item['file_name']}`** (Cosine: `{item['score']}`)")
                                st.text(f"{item['text']}...")
                                st.divider()

                        with col2:
                            st.subheader("2. Reranker 重排與打分")
                            for idx, item in enumerate(debug["reranked_nodes"], 1):
                                st.caption(f"**[{idx}] `{item['file_name']}`** (Rerank Score: `{item['score']}`)")
                                st.text(f"{item['text']}...")
                                st.divider()

                # 將帶有來源的回答加入紀錄
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": str(response_obj),
                    "sources": response_obj.source_nodes if hasattr(response_obj, "source_nodes") else []
                })
            except Exception as e:
                # 攔截 429 配額超出錯誤，提供友善提示
                if "ResourceExhausted" in str(e) or "429" in str(e):
                    error_msg = "⚠️ Gemini API 呼叫頻率已達上限，請等待約 1 分鐘後再試。"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": error_msg,
                        "sources": []
                    })
                else:
                    # 其它非 API 配額引發的未知錯誤直接拋出
                    raise e