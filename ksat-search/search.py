from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
)

questions = [
    "시험 당일 몇 시까지 입실해야 해?",
    "시험장에 가져가면 안 되는 물건은?",
    "부정행위를 하면 어떻게 돼?",
    "수험표를 분실하면 어떻게 해야 해?",
    "답안지에 실수로 잘못 표기했을 때 어떻게 수정해?",
]

for question in questions:
    results = vectorstore.similarity_search_with_score(question, k=5)
    print("--------------------------------------------------")
    print(f"질문) {question}")
    for i, (doc, score) in enumerate(results):
        print(f"\n{i+1}번째 결과 (거리: {score:.4f})")
        print(f"{doc.page_content}\n")