
from backend.agent.graph import (
    create_rewrite_node,
    route_after_relevance,
    refuse_node
)


# Test 1: Relevant question should go directly to answer.
def test_relevant_question():
    state = {
        "is_relevant": True,
        "rewrite_count": 0
    }

    route = route_after_relevance(state)

    assert route == "generate_answer"
    print("PASS: Relevant question goes directly to answer")


# Test 2: Irrelevant question should be rewritten once.
def test_rewrite_once():
    rewrite_calls = []

    def mock_rewrite(question):
        rewrite_calls.append(question)
        return question + " policy details"

    rewrite_node = create_rewrite_node(mock_rewrite)

    state = {
        "question": "Tell me about leave",
        "rewrite_count": 0,
        "is_relevant": False
    }

    # First check: should rewrite.
    route = route_after_relevance(state)
    assert route == "rewrite_question"

    # Execute rewrite.
    updates = rewrite_node(state)
    state.update(updates)

    assert state["rewrite_count"] == 1
    assert state["rewritten_question"] == (
        "Tell me about leave policy details"
    )

    # Second check: still irrelevant, so must refuse.
    state["is_relevant"] = False
    route = route_after_relevance(state)

    assert route == "refuse"

    # Try calling rewrite again: it must not rewrite.
    updates = rewrite_node(state)
    assert updates == {}
    assert state["rewrite_count"] == 1
    assert len(rewrite_calls) == 1

    print("PASS: Question rewritten exactly once")


# Test 3: No relevant documents should return generic refusal.
def test_refusal():
    state = {
        "question": "What is the answer?",
        "retrieved_chunks": [],
        "citations": []
    }

    result = refuse_node(state)

    assert result["answer"] == (
        "I don't know based on the available documents."
    )
    assert result["citations"] == []

    print("PASS: No relevant answer returns I don't know")


if __name__ == "__main__":
    test_relevant_question()
    test_rewrite_once()
    test_refusal()

    print("\nALL AGENT PATH TESTS PASSED!")
