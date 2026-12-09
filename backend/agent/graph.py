
from langgraph.graph import StateGraph, START, END

from backend.agent.state import KnowledgeAssistantState
from backend.agent.nodes import (
    create_retrieve_node,
    relevance_node,
)


def create_rewrite_node(rewrite_fn):
    def rewrite_node(state):
        # Only one rewrite is allowed.
        if state.get("rewrite_count", 0) >= 1:
            return {}

        rewritten_question = rewrite_fn(state["question"])

        return {
            "rewritten_question": rewritten_question,
            "rewrite_count": state.get("rewrite_count", 0) + 1
        }

    return rewrite_node


def create_answer_node(answer_fn):
    def answer_node(state):
        # The answer function receives only retrieved evidence.
        result = answer_fn(
            question=state.get("rewritten_question") or state["question"],
            chunks=state.get("retrieved_chunks", [])
        )

        return {
            "answer": result["answer"],
            "citations": result.get("citations", [])
        }

    return answer_node


def refuse_node(state):
    return {
        "answer": "I don't know based on the available documents.",
        "citations": []
    }


def route_after_relevance(state):
    if state.get("is_relevant"):
        return "generate_answer"

    if state.get("rewrite_count", 0) < 1:
        return "rewrite_question"

    return "refuse"


def create_knowledge_graph(
    embedding_model,
    reranker,
    rewrite_fn,
    answer_fn
):
    graph = StateGraph(KnowledgeAssistantState)

    graph.add_node(
        "retrieve",
        create_retrieve_node(embedding_model, reranker)
    )

    graph.add_node("check_relevance", relevance_node)

    graph.add_node(
        "rewrite_question",
        create_rewrite_node(rewrite_fn)
    )

    graph.add_node(
        "generate_answer",
        create_answer_node(answer_fn)
    )

    graph.add_node("refuse", refuse_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "check_relevance")

    graph.add_conditional_edges(
        "check_relevance",
        route_after_relevance,
        {
            "generate_answer": "generate_answer",
            "rewrite_question": "rewrite_question",
            "refuse": "refuse"
        }
    )

    graph.add_edge("rewrite_question", "retrieve")
    graph.add_edge("generate_answer", END)
    graph.add_edge("refuse", END)

    return graph.compile()
