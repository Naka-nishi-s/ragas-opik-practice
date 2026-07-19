from dotenv import load_dotenv
from db import getDB, embeddings
from langchain_anthropic import ChatAnthropic
from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)
from app import load_resources
from ragas.dataset_schema import SingleTurnSample
from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

load_dotenv()

eval_set = [
    {
        "question": "RAGとは何ですか？",
        "ground_truth": "RAGとは、LLMが回答を生成する際に外部の知識ベースから関連情報を検索し、その情報を文脈として与えることで、より正確で最新の回答を生成させる手法です。",
    },
    {
        "question": "LangChainを用いた最小構成のRAGパイプラインについて教えて。",
        "ground_truth": "PDFMinerLoaderなどで文書を読み込み、RecursiveCharacterTextSplitterでチャンクに分割し、Chromaでベクトルストアを構築します。検索時はas_retrieverで関連チャンクを取得し、プロンプトに埋め込んでLLMに渡し回答を生成します。",
    },
    {
        "question": "RAGの評価に使われる指標は？",
        "ground_truth": "RAGASやTruLensといったフレームワークで、忠実性(Faithfulness)、関連性(Relevancy)、文脈の適合度(Context Precision/Recall)などの指標を使って評価します。",
    },
]

vectorDB, llm, prompt = load_resources()

chain = prompt | llm
samples = []
for item in eval_set:
    query = item["question"]
    docs = vectorDB.similarity_search(query, k=5)
    content_text = "\n\n".join(doc.page_content for doc in docs)
    answer = chain.invoke({"context": content_text, "question": query})
    samples.append(
        SingleTurnSample(
            user_input=query,
            retrieved_contexts=[doc.page_content for doc in docs],
            response=answer.content,
            reference=item["ground_truth"],
        )
    )

dataset = EvaluationDataset(samples=samples)

judge_llm = ChatAnthropic(model="claude-opus-4-8")
eval_llm = LangchainLLMWrapper(judge_llm, bypass_temperature=True)
eval_emb = LangchainEmbeddingsWrapper(embeddings)

metrics = [
    Faithfulness(),
    ResponseRelevancy(),
    LLMContextPrecisionWithReference(),
    LLMContextRecall(),
]

results = evaluate(dataset, llm=eval_llm, embeddings=eval_emb, metrics=metrics)
df = results.to_pandas()
df.to_csv("eval_result.csv", index=False, encoding="utf-8-sig")
