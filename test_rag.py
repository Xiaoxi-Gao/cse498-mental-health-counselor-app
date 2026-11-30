from rag_model import RAGRetriever, print_results

retriever = RAGRetriever()

query = (
    "A college student is overwhelmed, feels guilty about resting, "
    "and cannot sleep because she is afraid of falling behind."
)

print("Device:", retriever.device)
print("Chunks:", len(retriever.chunks))
print("Query:", query)
print()

results = retriever.retrieve(query, top_k=3)
print_results(results)

print("\n\n===== GEMINI CONTEXT PREVIEW =====")
print(retriever.build_context(query, top_k=3))
