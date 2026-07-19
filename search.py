# 検索フェーズ
from db import getDB
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

vectorDB = getDB()

query = "LangChainを用いた最小構成のRAGパイプラインについて教えて。"
docs = vectorDB.similarity_search(query, k=5)

prompt = ChatPromptTemplate.from_template("""
                                          以下の文脈だけを参照とし、質問に回答してください。
                                          文脈に答えがない場合は、「わからない」と答えてください。
                                          
                                          文脈：{context}
                                          質問：{question}
                                          """)

context_text = "\n\n".join(doc.page_content for doc in docs)
llm = ChatOllama(model="qwen2.5", temperature=0)

chain = prompt | llm
answer = chain.invoke({"context": context_text, "question": query})

print("=== Answer ===")
print(answer.content)
print("=== Answer End ===")
