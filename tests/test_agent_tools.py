from src.tools import AgentTools

tools = AgentTools()

question = "What is overfitting in machine learning?"

# Test local search
print("\n=== LOCAL SEARCH ===")

local_results = tools.search_documents(question)

for result in local_results:
    print(result["source"], "| Page:", result["page"])

print("Local results:", len(local_results))

# Test web search
print("\n=== WEB SEARCH ===")

web_results = tools.search_web(question)

for result in web_results:
    print(result["source"])
    print(result["url"])

print("Web results:", len(web_results))

assert local_results, "Local search returned no results."
assert web_results, "Web search returned no results."

print("\nAgent tools test successful!")