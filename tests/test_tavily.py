from dotenv import load_dotenv
from langchain_tavily import TavilySearch

load_dotenv()

search = TavilySearch(max_results=3)

response = search.invoke({
    "query": "What is Agentic RAG?"
})

for result in response["results"]:
    print("Titre :", result["title"])
    print("URL :", result["url"])
    print("Contenu :", result["content"])
    print("-" * 60)

print("Test Tavily réussi !")