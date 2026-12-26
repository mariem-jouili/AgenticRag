from src.agent_nodes import AgentNodes
from src.agent_state import create_initial_state
from src.config import MAX_QUERY_REWRITES

# Initialize agent
nodes = AgentNodes()

# Initialize state
state = create_initial_state(
    "What is overfitting in machine learning?"
)

# 1. Local retrieval
state.update(nodes.retrieve_local(state))

# 2. Evaluate local context
state.update(nodes.grade_local(state))

# 3. Rewrite if context is insufficient
while (
    not state["context_sufficient"]
    and state["rewrite_count"] < MAX_QUERY_REWRITES
):

    state.update(nodes.rewrite_query(state))
    state.update(nodes.retrieve_local(state))
    state.update(nodes.grade_local(state))

# 4. Web search if necessary
if not state["context_sufficient"]:

    state.update(nodes.search_web(state))
    state.update(nodes.grade_combined(state))

# 5. Generate final answer
if state["context_sufficient"]:

    state.update(nodes.generate_answer(state))

else:

    state.update(nodes.insufficient_context(state))

# 6. Display results
print("\n=== QUESTION ===")
print(state["question"])

print("\n=== EXECUTION TRACE ===")

for step in state["trace"]:
    print("-", step)

print("\n=== FINAL ANSWER ===")
print(state["answer"])

print("\n=== STATISTICS ===")
print("Success:", state["success"])
print("Local results:", len(state["local_results"]))
print("Web results:", len(state["web_results"]))
print("Rewrites:", state["rewrite_count"])
print("Error:", state["error"])