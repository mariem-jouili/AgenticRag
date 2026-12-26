from src.rag_service import RAGService

rag = RAGService()

question = "What is overfitting in machine learning?"

result = rag.safe_rag_answer(question)

print("Question:", question)
print("Success:", result["success"])
print("\nAnswer:", result["answer"])

print("\nSources:")

for source in result["sources"]:
    print(
        f"- {source['source']} | "
        f"Page: {source['page']}"
    )