
from typing import TypedDict, List, Dict, Any, Optional


class KnowledgeAssistantState(TypedDict):

    # Original employee question
    question: str

    # Authenticated user's team
    team: str

    # Teams the authenticated user can access
    allowed_teams: List[str]

    # Retrieved document chunks
    retrieved_chunks: List[Dict[str, Any]]

    # Rewritten question, if required
    rewritten_question: Optional[str]

    # Number of times the question was rewritten
    rewrite_count: int

    # Whether retrieved content is relevant
    is_relevant: bool

    # Final generated answer
    answer: str

    # Document and section citations
    citations: List[Dict[str, Any]]
