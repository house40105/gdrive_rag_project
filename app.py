import os
import subprocess
import sys

# source venv/bin/activate
# streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.fileWatcherType none

os.environ["GRPC_DNS_RESOLVER"] = "native"
os.environ["GAI_STRERROR_BUFFER_SIZE"] = "1024"

from contextlib import contextmanager
import streamlit as st
import config


# 頁面配置
def get_page_icon(default_icon: str = "📚") -> str:
    """動態檢查圖示檔是否存在，若無則回傳預設 Emoji"""
    icon_path = getattr(config, "ICON_PATH", "")
    return icon_path if icon_path and os.path.exists(icon_path) else default_icon
st.set_page_config(page_title="acom 搜尋助理",page_icon=get_page_icon(),layout="wide")

# 載入全域 CSS 樣式表
def load_css(css_file_path: str = "static/style.css"):
    """讀取並注入獨立的 CSS 樣式檔案"""
    if os.path.exists(css_file_path):
        with open(css_file_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
load_css()

# 取得 DB 資訊，並設定 TTL = 60 秒快取
@st.cache_data(ttl=60)
def fetch_cached_db_stats():
    """向 RAGEngine 取得 DB 統計數據，並進行 60 秒快取"""
    if "rag_engine" in st.session_state:
        return st.session_state.rag_engine.get_db_stats()
    return {"total_documents": 0, "total_chunks": 0, "last_synced_at": "無資料"}

# 每 5 分鐘 (300 秒) 才會真正發送一次請求 Ping Gemini API
@st.cache_data(ttl=300, show_spinner="LLM 連線中...")
def fetch_cached_llm_status():
    """向 RAGEngine 查詢 LLM API 的連線與 API Key 健康狀態"""
    if "rag_engine" in st.session_state:
        return st.session_state.rag_engine.ping_llm_api()
    return False, "RAG 引擎未初始化"

@contextmanager
def scoped_centered_spinner(text: str = "啟動中，請稍候..."):
    """區域型中央卡片 Spinner (在 initialization 期間即時注入 CSS，結束後自動恢復)"""
    # 於初始化期間即時注入固定置中的卡片 CSS
    css_injection = st.markdown(
        """
        <style>
        [data-testid="stSpinner"] {
            position: fixed !important;
            top: 50% !important;
            left: 50% !important;
            transform: translate(-50%, -50%) !important;
            background-color: #ffffff !important;
            padding: 24px 40px !important;
            border-radius: 12px !important;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.15) !important;
            border: 1px solid #e2e8f0 !important;
            z-index: 999999 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            min-width: 280px !important;
        }
        [data-testid="stSpinner"] > div {
            font-size: 1.05rem !important;
            font-weight: 500 !important;
            color: #1e293b !important;
        }
        </style>
        """,
        unsafe_allow_html=True
    )
    
    try:
        with st.spinner(text):
            yield
    finally:
        # 初始化結束時，立刻清除這段中央置中 CSS，避免影響後續發問
        css_injection.empty()


# 初始化 Session State
if "rag_engine" not in st.session_state:
    with scoped_centered_spinner("啟動中，請稍候..."):
        from rag_engine import RAGEngine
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
        st.image(config.COMPANY_LOGO_PATH, width='stretch')
    else:
        st.markdown("## 🏢")  # 備援標題 (當無 Logo 圖片時顯示)

    st.caption("acom 搜尋助理 (`v1.0`)  \nGoogle Drive RAG Engine")
    st.divider()

    # 側邊欄 DB 狀態檢查
    if st.session_state.rag_engine.is_db_connected():
        st.markdown("🟢 **系統狀態**：DB 連線正常")

        # 呼叫帶有快取保護的函式取得看板數據
        stats = fetch_cached_db_stats()
        with st.expander("DB 資訊", expanded=False):
            col1, col2 = st.columns(2)
            with col1:
                with st.container(border=True):
                    st.metric(label="列管文件", value=f"{stats['total_documents']} 份")
            with col2:
                with st.container(border=True):
                    st.metric(label="向量區塊", value=f"{stats['total_chunks']} 個")
            st.caption(f"最後同步時間: {stats['last_synced_at']}")
    else:
        st.markdown("🔴 **系統狀態**：DB 連線異常")
    st.divider()

    # 側邊欄 模型狀態與演算法配置資訊
    llm_ok, llm_msg = fetch_cached_llm_status()
    if llm_ok:
        st.markdown("🟢 **LLM API**：連線正常")

        with st.expander("模型資訊", expanded=False):
            # 2. 模型與演算法配置
            st.caption(f"LLM：{config.LLM_MODEL_NAME}")
            st.caption(f"Embedding：{config.EMBED_MODEL_NAME}")
            st.caption(f"Reranker：{config.RERANKER_MODEL_NAME}")
            st.caption(f"Chunk Size：{config.CHUNK_SIZE} tokens")
            st.caption(f"Similarity Threshold：{config.SIMILARITY_CUTOFF}")
    else:
        st.markdown(f"🔴 **LLM API**：`{llm_msg}`")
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
    #                     st.cache_data.clear()
    #                     st.success("同步完成！已刷新 PostgreSQL 向量索引。")
    #                     with st.expander("檢視詳細同步 Log"):
    #                         st.code(result.stdout)
    #                 except subprocess.CalledProcessError as err:
    #                     st.error(f"同步失敗: {err.stderr}")


# =====================================================================
# 主畫面：Chatbot 介面
# =====================================================================
# st.title("知識庫問答")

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

# 頁尾動態警語渲染
st.markdown(
    '<div class="footer-disclaimer">⚠️ AI 可能會產生不準確的回應或出錯，請務必核對重要資訊。</div>',
    unsafe_allow_html=True
)

# 處理使用者提問
prompt = st.chat_input("請輸入問題...") or input_prompt_val
if prompt :
    # 1. 顯示使用者問題
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar=config.AVATAR_USER_ICON):
        st.markdown(prompt)

    # 2. 生成 AI 回答與來源
    with st.chat_message("assistant", avatar=config.AVATAR_BOT_ICON):
        # 先檢查 DB 是否連線
        if not st.session_state.rag_engine.is_db_connected():
            error_msg = "目前無法連線至資料庫，請稍後再試。"
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant","content": error_msg, "sources": []})
        elif not llm_ok:
            error_msg = f"AI 服務目前無法運作：`{llm_msg}`"
            st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg, "sources": []})
        else:
            with st.spinner("檢索資料庫並思考中..."):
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