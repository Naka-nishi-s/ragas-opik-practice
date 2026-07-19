# 検索UI
import streamlit as st
from db import getDB
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

st.title("デモ")


@st.cache_resource
def load_resources():
    vectorDB = getDB()
    llm = ChatOllama(model="qwen2.5", temperature=0)
    prompt = ChatPromptTemplate.from_template("""
                                          以下の文脈だけを参照とし、質問に回答してください。
                                          文脈に答えがない場合は、「わからない」と答えてください。
                                          
                                          文脈：{context}
                                          質問：{question}
                                          """)
    return vectorDB, llm, prompt


# リソースの読み込み
vectorDB, llm, prompt = load_resources()

query = st.text_input(
    "質問を入力してください。",
    "LangChainを用いた最小構成のRAGパイプラインについて教えて。",
)


if st.button("検索して回答") and query:
    with st.spinner("検索中..."):
        docs = vectorDB.similarity_search(query, k=5)
        context_text = "\n\n".join(doc.page_content for doc in docs)

        chain = prompt | llm
        answer = chain.invoke({"context": context_text, "question": query})

    st.subheader("=== Answer ===")
    st.write(answer.content)
