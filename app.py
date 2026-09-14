import os
import subprocess
import sys

# source venv/bin/activate
# streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.fileWatcherType none

os.environ["GRPC_DNS_RESOLVER"] = "native"
os.environ["GAI_STRERROR_BUFFER_SIZE"] = "1024"

import streamlit as st
import config
from rag_engine import RAGEngine

# 頁面配置
st.set_page_config(page_title="Google Drive 搜尋助理", page_icon="📚", layout="wide")

# 初始化 Session State
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = RAGEngine()
    st.session_state.rag_engine.build_or_load_index()

if "messages" not in st.session_state:
    st.session_state.messages = []

# =====================================================================
# 側邊欄 (Sidebar) UI 模組
# =====================================================================
with st.sidebar:
    # 1. 公司 LOGO 與品牌標題
    # 動態檢查 Logo 檔案並渲染
    if os.path.exists(config.COMPANY_LOGO_PATH):
        st.image(config.COMPANY_LOGO_PATH, width=180)
    else:
        st.markdown("## 🏢")  # 備援標題 (當無 Logo 圖片時顯示)

    st.caption("企業搜尋助理")
    st.caption("Google Drive RAG Engine")
    st.markdown("🟢 **系統狀態**：運作中 (`v2.0`) ")
    st.divider()

    # 2. 常見功能按鈕：重置對話
    # if st.button("清除歷史對話", use_container_width=True):
    #     st.session_state.messages = []
    #     st.rerun()

    # 3. 常用提問快捷鍵範例
    # st.markdown("### 💡 快捷提問範例")
    # example_prompts = [
    #     "請簡述員工檔案介紹內容",
    #     "人事保證書的保障期限與上限是多少？",
    #     "公司規則有哪些主要規定？",
    #     "CIB的Search Platform的規格是什麼，例如CPU、Memory、HDD?"
    # ]
    # for prompt_text in example_prompts:
    #     if st.button(f"📌 {prompt_text}", key=f"btn_{prompt_text}", use_container_width=True):
    #         st.session_state.user_prompt_input = prompt_text
    # st.divider()

    # 4. 收納管理員專用：資料同步設定 (隱藏選單)
    # with st.expander("⚙️ 管理員專區：資料同步設定", expanded=False):
    #     st.caption("當 Google Drive 有檔案新增或異動時，請點擊下方按鈕觸發背景增量同步。")
    #     folder_input = st.text_input(
    #         "Google Drive 資料夾 ID 或網址", 
    #         value=config.DEFAULT_SYNC_FOLDER_ID or ""
    #     )
        
    #     if st.button("🔄 開始背景增量同步", use_container_width=True):
    #         if not folder_input:
    #             st.error("請輸入資料夾 ID 或網址！")
    #         else:
    #             with st.spinner("正在執行背景同步作業 (SyncWorker)..."):
    #                 try:
    #                     cmd = [sys.executable, "sync_worker.py", "--folder", folder_input]
    #                     result = subprocess.run(cmd, capture_output=True, text=True, check=True)
                        
    #                     st.session_state.rag_engine.build_or_load_index()
    #                     st.success("同步完成！已刷新 PostgreSQL 向量索引。")
    #                     with st.expander("檢視詳細同步 Log"):
    #                         st.code(result.stdout)
    #                 except subprocess.CalledProcessError as err:
    #                     st.error(f"同步失敗: {err.stderr}")


# =====================================================================
# 主畫面：Chatbot 介面
# =====================================================================
st.title("知識庫問答")

# 檢查是否有來自快捷鍵範例點擊的輸入
input_prompt_val = st.session_state.pop("user_prompt_input", None)

# 渲染歷史對話紀錄
for message in st.session_state.messages:
    avatar = config.AVATAR_USER_ICON if message["role"] == "user" else config.AVATAR_BOT_ICON
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("📚 查看參考來源文檔"):
                for i, node in enumerate(message["sources"], 1):
                    metadata = node.node.metadata
                    file_name = (
                        metadata.get("file_name") or 
                        metadata.get("file name") or 
                        metadata.get("file_path") or 
                        metadata.get("file path") or 
                        "未知檔案"
                    )
                    score = f"{node.score:.2f}" if node.score else "N/A"
                    file_id = metadata.get("file_id") or '#'
                    file_url = f"https://drive.google.com/file/d/{file_id}/view"

                    st.markdown(f"**來源 {i}：`{file_name}` (相關度分數: {score})**")
                    st.markdown(f"**🔗 [原始檔案]({file_url})**")
                    st.caption(node.node.get_content().strip())
                    st.divider()

# 處理使用者提問
prompt = st.chat_input("請輸入問題...") or input_prompt_val
if prompt :
    # 1. 顯示使用者問題
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=config.AVATAR_USER_ICON):
        st.markdown(prompt)

    # 2. 生成 AI 回答與來源
    with st.chat_message("assistant", avatar=config.AVATAR_BOT_ICON):
        with st.spinner("檢索 PostgreSQL 資料庫並思考中..."):
            try:
                response_obj = st.session_state.rag_engine.query_obj(prompt)
                answer_text = str(response_obj)
            
                st.markdown(answer_text)
            
                if hasattr(response_obj, "source_nodes") and response_obj.source_nodes:
                    with st.expander("📚 查看參考來源文檔"):
                        for i, node in enumerate(response_obj.source_nodes, 1):
                            metadata = node.node.metadata
                            file_name = (
                                metadata.get("file_name") or 
                                metadata.get("file name") or 
                                metadata.get("file_path") or 
                                metadata.get("file path") or 
                                "未知檔案"
                            )
                            score = f"{node.score:.2f}" if node.score else "N/A"
                            file_id = metadata.get("file_id") or '#'
                            file_url = f"https://drive.google.com/file/d/{file_id}/view"
                            
                            st.markdown(f"**來源 {i}：`{file_name}` (相關度分數: {score})**")
                            st.markdown(f"**🔗 [原始檔案]({file_url})**")
                            st.caption(node.node.get_content().strip())
                            st.divider()
                
                # DEBUG 面板
                if config.ENABLE_DEBUG_PANEL and hasattr(response_obj, "debug_info"):
                    debug = response_obj.debug_info
                    with st.expander("🛠️ DEBUG：PostgreSQL 檢索與 Reranker 比對過程"):
                        st.write(f"**門檻過濾結果：** {'✅ 通過 RAG 流程' if debug['passed_cutoff'] else '❌ 未通過門檻，退回一般 LLM 對話'}")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.subheader("1. PGVector 向量粗篩 (Top-10)")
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

                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": answer_text,
                    "sources": response_obj.source_nodes if hasattr(response_obj, "source_nodes") else []
                })
            except Exception as e:
                if "ResourceExhausted" in str(e) or "429" in str(e):
                    error_msg = "⚠️ Gemini API 呼叫頻率已達上限，請等待約 1 分鐘後再試。"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": error_msg,
                        "sources": []
                    })
                else:
                    raise e