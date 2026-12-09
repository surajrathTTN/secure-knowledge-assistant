
import os
import json
import logging

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from sentence_transformers import SentenceTransformer

from backend.auth.authentication import authenticate_api_key
from backend.retrieval.vector_store import search_chunks, get_collection
from backend.retrieval.reranker import DocumentReranker
from backend.services.audit_logger import log_audit_event


# --------------------------------------------------
# INITIALIZATION
# --------------------------------------------------

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("secure_knowledge_mcp")

mcp = FastMCP("Secure Knowledge Assistant")

NOT_FOUND_MESSAGE = "I don't know based on the available documents."

MCP_API_KEY = os.getenv("MCP_API_KEY", "")

# Initial relevance threshold.
# This must be validated against legitimate questions.
RELEVANCE_THRESHOLD = -1.5


# --------------------------------------------------
# AUTHENTICATION
# --------------------------------------------------

def get_mcp_user():

    if not MCP_API_KEY:
        return None

    return authenticate_api_key(MCP_API_KEY)


# --------------------------------------------------
# MODEL INITIALIZATION
# --------------------------------------------------

_embedding_model = None
_reranker = None


def get_retrieval_models():

    global _embedding_model, _reranker

    if _embedding_model is None:

        logger.info("Loading embedding model...")

        _embedding_model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    if _reranker is None:

        logger.info("Loading reranker...")

        _reranker = DocumentReranker()

    return _embedding_model, _reranker


# --------------------------------------------------
# AUDIT LOGGING
# --------------------------------------------------

def audit(team, tool, query, outcome):

    try:

        log_audit_event(
            team=team,
            tool=tool,
            query=query,
            outcome=outcome
        )

    except Exception as error:

        logger.error(
            "Audit logging failed: %s",
            type(error).__name__
        )


# --------------------------------------------------
# SEARCH RESULT FILTERING
# --------------------------------------------------

def filter_relevant_results(results):

    relevant_results = []

    for item in results:

        score = item.get("rerank_score", -999)

        content = item["content"].lower()

        # Reject weakly relevant results.
        if score < RELEVANCE_THRESHOLD:
            continue

        # Reject sections that only redirect employees
        # to specialist policies without providing details.
        is_policy_pointer = (
            "does not set out the details" in content
            and "specialist policies maintained" in content
        )

        if is_policy_pointer:
            continue

        relevant_results.append(item)

    return relevant_results


# --------------------------------------------------
# TOOL 1: SEARCH KNOWLEDGE
# --------------------------------------------------

@mcp.tool()
def search_knowledge(query: str) -> str:

    user = get_mcp_user()

    if user is None:

        audit(
            "unknown",
            "search_knowledge",
            query,
            "unauthorized"
        )

        return "Authentication required."

    team = user["team"].lower()

    allowed_teams = [
        value.lower()
        for value in user["allowed_teams"]
    ]

    outcome = "refused"

    try:

        embedding_model, reranker = get_retrieval_models()

        # Retrieve only documents accessible to this team.
        candidates = search_chunks(
            question=query,
            model=embedding_model,
            allowed_teams=allowed_teams,
            top_k=10
        )

        # Rerank retrieved documents.
        results = reranker.rerank(
            question=query,
            chunks=candidates,
            top_k=5
        )

        # Apply relevance and policy-pointer filters.
        relevant_results = filter_relevant_results(results)

        if not relevant_results:

            return NOT_FOUND_MESSAGE

        output = []

        for item in relevant_results:

            metadata = item["metadata"]

            output.append({
                "document": metadata.get("title"),
                "section": metadata.get("section"),
                "version": metadata.get("version"),
                "content": item["content"]
            })

        outcome = "answered"

        return json.dumps(
            output,
            indent=2,
            ensure_ascii=False
        )

    except Exception as error:

        logger.error(
            "Search failed: %s",
            type(error).__name__
        )

        outcome = "error"

        return "Unable to search knowledge documents right now."

    finally:

        audit(
            team,
            "search_knowledge",
            query,
            outcome
        )


# --------------------------------------------------
# TOOL 2: GET DOCUMENT SECTION
# --------------------------------------------------

@mcp.tool()
def get_document_section(doc_id: str, section: str) -> str:

    user = get_mcp_user()

    if user is None:

        audit(
            "unknown",
            "get_document_section",
            f"{doc_id} / {section}",
            "unauthorized"
        )

        return "Authentication required."

    team = user["team"].lower()

    allowed_teams = [
        value.lower()
        for value in user["allowed_teams"]
    ]

    query = f"{doc_id} / {section}"

    outcome = "refused"

    try:

        collection = get_collection()

        # Enforce access control inside the database query.
        results = collection.get(
            where={
                "$and": [
                    {"doc_id": doc_id},
                    {"team": {"$in": allowed_teams}},
                    {"status": "current"}
                ]
            },
            include=["documents", "metadatas"]
        )

        matching_sections = []

        for index, metadata in enumerate(results["metadatas"]):

            if (
                metadata.get("section", "").strip().lower()
                == section.strip().lower()
            ):

                matching_sections.append({
                    "document": metadata.get("title"),
                    "section": metadata.get("section"),
                    "version": metadata.get("version"),
                    "content": results["documents"][index]
                })

        if not matching_sections:

            return NOT_FOUND_MESSAGE

        outcome = "answered"

        return json.dumps(
            matching_sections,
            indent=2,
            ensure_ascii=False
        )

    except Exception as error:

        logger.error(
            "Document retrieval failed: %s",
            type(error).__name__
        )

        outcome = "error"

        return "Unable to retrieve this document section."

    finally:

        audit(
            team,
            "get_document_section",
            query,
            outcome
        )


# --------------------------------------------------
# TOOL 3: LIST SOURCES
# --------------------------------------------------

@mcp.tool()
def list_sources() -> str:

    user = get_mcp_user()

    if user is None:

        audit(
            "unknown",
            "list_sources",
            "list accessible sources",
            "unauthorized"
        )

        return "Authentication required."

    team = user["team"].lower()

    allowed_teams = [
        value.lower()
        for value in user["allowed_teams"]
    ]

    outcome = "refused"

    try:

        collection = get_collection()

        # List only documents accessible to this team.
        results = collection.get(
            where={
                "$and": [
                    {"team": {"$in": allowed_teams}},
                    {"status": "current"}
                ]
            },
            include=["metadatas"]
        )

        unique_sources = {}

        for metadata in results["metadatas"]:

            doc_id = metadata.get("doc_id")

            if not doc_id:
                continue

            unique_sources[doc_id] = {
                "doc_id": doc_id,
                "title": metadata.get("title"),
                "team": metadata.get("team"),
                "date": metadata.get("date"),
                "version": metadata.get("version")
            }

        sources = list(unique_sources.values())

        outcome = "answered" if sources else "refused"

        return json.dumps(
            sources,
            indent=2,
            ensure_ascii=False
        )

    except Exception as error:

        logger.error(
            "Source listing failed: %s",
            type(error).__name__
        )

        outcome = "error"

        return "Unable to list knowledge sources right now."

    finally:

        audit(
            team,
            "list_sources",
            "list accessible sources",
            outcome
        )


# --------------------------------------------------
# START MCP SERVER
# --------------------------------------------------

if __name__ == "__main__":

    logger.info(
        "Starting Secure Knowledge Assistant MCP server..."
    )

    mcp.run(transport="stdio")
