from src.tools import AgentTools
from src.agent_planner import AgentPlanner
from src.agent_state import create_initial_state


tools = AgentTools().get_langchain_tools()

planner = AgentPlanner(tools)

questions = [

    "What is Random Forest?",

    "How many experiments are stored in our database?",

    "What are the latest developments in generative AI?",

    "Using local PDF documents, explain F1-score "
    "and report the average F1-score of Random Forest "
    "in our simulated experiment database."

]

for question in questions:

    state = create_initial_state(question)

    result = planner.plan(state)

    print("\n" + "=" * 60)
    print("Question:", question)
    print("Selected tools:", result["selected_tools"])
    print("Tool requests:", result["tool_requests"])