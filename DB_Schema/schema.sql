-- 1. 啟用 pgvector 擴充功能
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. 建立文件主表
CREATE TABLE IF NOT EXISTS documents (
    id VARCHAR(128) PRIMARY KEY,
    file_name VARCHAR(255) NOT NULL,
    mime_type VARCHAR(100),
    folder_id VARCHAR(128),
    folder_path TEXT,
    author VARCHAR(255),
    shared_permissions JSONB DEFAULT '[]',
    created_at TIMESTAMPTZ,
    modified_at TIMESTAMPTZ,
    file_hash VARCHAR(64),
    is_trashed BOOLEAN DEFAULT FALSE,
    synced_at TIMESTAMPTZ DEFAULT NOW()
);

-- 3. 建立向量區塊表 (使用內建 gen_random_uuid())
CREATE TABLE IF NOT EXISTS document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id VARCHAR(128) REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    content TEXT NOT NULL,
    embedding vector(512),
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 4. 建立索引
CREATE INDEX IF NOT EXISTS idx_chunks_embedding ON document_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS idx_docs_folder_id ON documents(folder_id);