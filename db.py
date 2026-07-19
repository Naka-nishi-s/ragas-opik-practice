from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os

# Model設定
model_name = "cl-nagoya/ruri-v3-310m"
embeddings = HuggingFaceEmbeddings(model_name=model_name)

DB_PATH = "vectorDB"


def getDB():
    return Chroma(
        persist_directory=DB_PATH,
        embedding_function=embeddings,
    )
