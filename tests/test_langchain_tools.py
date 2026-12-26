from src.tools import AgentTools

agent_tools = AgentTools()

tools = {
    tool.name: tool
    for tool in agent_tools.get_langchain_tools()
}

print("Available tools:", list(tools.keys()))

# ==============================
# Test document tool
# ==============================

documents = tools["document_retrieval"].invoke({
    "query": "What is deep learning?"
})

print("\nDocument results:", len(documents))

assert documents


# ==============================
# Test SQL tool
# ==============================

sql_result = tools["sql_retrieval"].invoke({
    "query": "How many experiments are stored?"
})

print("\nGenerated SQL:", sql_result["query"])
print("SQL results:", sql_result["rows"])

assert sql_result["success"]
assert sql_result["rows"] == [[16]]
assert sql_result["sources"][0]["source_type"] == "sql"


# ==============================
# Test web tool
# ==============================

web = tools["web_search"].invoke({
    "query": "What is Agentic RAG?"
})

print("\nWeb results:", len(web))

assert web

print("\nAll LangChain tools tests passed!")