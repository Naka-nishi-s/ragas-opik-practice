from dotenv import load_dotenv
import opik
from opik.evaluation import evaluate as opik_evaluate
from opik.evaluation.metrics import RagasMetricWrapper

from db import getDB, embeddings
from app import load_resources
from langchain_anthropic import ChatAnthropic
from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)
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

# 1. Opik側にデータセットを作る(質問+正解のみ。回答や検索結果はここでは持たせない)
opik_client = opik.Opik()
dataset = opik_client.get_or_create_dataset(
    "opik_rag_eval",
    description="RAG評価用のデータセット(Opik用)",
    project_name="rag-eval-opik",
)

dataset_items = [
    {"question": item["question"], "reference": item["ground_truth"]}
    for item in eval_set
]
dataset.insert(dataset_items)
vectorDB, llm, prompt = load_resources()
chain = prompt | llm


# 2. 評価タスク: データセットの1件を受け取り、RAGパイプラインを実行して結果を返す
def evaluation_task(item):
    query = item["question"]
    docs = vectorDB.similarity_search(query, k=5)
    context_text = "\n\n".join(doc.page_content for doc in docs)
    answer = chain.invoke({"context": context_text, "question": query})
    return {
        "user_input": query,
        "response": answer.content,
        "retrieved_contexts": [doc.page_content for doc in docs],
        "reference": item["reference"],
    }


# 3. ragasの指標を用意し、RagasMetricWrapperでOpik用に変換
judge_llm = ChatAnthropic(model="claude-haiku-4-5-20251001")
eval_llm = LangchainLLMWrapper(judge_llm, bypass_temperature=True)
eval_emb = LangchainEmbeddingsWrapper(embeddings)

scoring_metrics = [
    RagasMetricWrapper(Faithfulness(llm=eval_llm), track=True),
    RagasMetricWrapper(
        ResponseRelevancy(llm=eval_llm, embeddings=eval_emb), track=True
    ),
    RagasMetricWrapper(LLMContextPrecisionWithReference(llm=eval_llm), track=True),
    RagasMetricWrapper(LLMContextRecall(llm=eval_llm), track=True),
]

# # 4. Opikのevaluate()を実行(ragasのevaluate()は使わない)
result = opik.evaluate(
    dataset=dataset,
    task=evaluation_task,
    scoring_metrics=scoring_metrics,
)
print(result)
