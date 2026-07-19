# 事前準備フェーズ
# モジュールのimport
from langchain_community.document_loaders import PDFMinerLoader
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from db import getDB, DB_PATH
import os


def normalize_text(text):
    pages = text.split("\x0c")
    normalized = []
    for page in pages:
        joined = re.sub(r"(?<!。)\n+", "", page)
        normalized.append(joined)
    return "\n\n".join(normalized)


# PDf読み込み
loader = PDFMinerLoader("sample_long_ja.pdf")
docs = loader.load()
cleaned_text = normalize_text(docs[0].page_content)

splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", "。", "、", ""],
    chunk_size=500,
    keep_separator="end",
    chunk_overlap=150,
)

# チャンク分け
chunks = splitter.split_text(cleaned_text)

db_exists = os.path.exists(DB_PATH)
vectorDB = getDB()

if not db_exists:
    vectorDB.add_texts(chunks)
    print("ベクトルDBに保存しました。")
else:
    print("既存のDBを使用します。")

result = vectorDB.get(include=["embeddings"])
print(f"件数: {len(result['embeddings'])}")
print(result["embeddings"][0])
