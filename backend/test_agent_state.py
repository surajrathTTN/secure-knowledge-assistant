
from backend.agent.state import KnowledgeAssistantState


def create_test_state() -> KnowledgeAssistantState:
    return {
        "question": "How many annual leaves can I take?",
        "team": "hr",
        "allowed_teams": ["hr", "all"],
        "retrieved_chunks": [],
        "rewritten_question": None,
        "rewrite_count": 0,
        "is_relevant": False,
        "answer": "",
        "citations": []
    }


def test_agent_state_initialization():
    state = create_test_state()

    assert state["question"] == "How many annual leaves can I take?"
    assert state["team"] == "hr"
    assert state["allowed_teams"] == ["hr", "all"]


def test_agent_state_initial_values():
    state = create_test_state()

    assert state["retrieved_chunks"] == []
    assert state["rewritten_question"] is None
    assert state["rewrite_count"] == 0
    assert state["is_relevant"] is False
    assert state["answer"] == ""
    assert state["citations"] == []


def test_agent_state_rewrite_count_can_be_updated():
    state = create_test_state()

    state["rewrite_count"] = 1
    state["rewritten_question"] = "How much annual leave is available?"

    assert state["rewrite_count"] == 1
    assert state["rewritten_question"] == "How much annual leave is available?"


def test_agent_state_can_store_retrieved_chunks():
    state = create_test_state()

    sample_chunk = {
        "content": "Employees receive 24 days of paid annual leave.",
        "metadata": {
            "title": "Leave Policy",
            "section": "Annual Leave",
            "team": "hr",
            "version": "2.0"
        }
    }

    state["retrieved_chunks"] = [sample_chunk]

    assert len(state["retrieved_chunks"]) == 1
    assert state["retrieved_chunks"][0]["metadata"]["team"] == "hr"
