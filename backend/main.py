
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Depends, HTTPException
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field, field_validator
from sentence_transformers import SentenceTransformer

from backend.auth.authentication import authenticate_api_key
from backend.app.ingestion.loader import load_all_documents
from backend.app.ingestion.chunker import chunk_documents
from backend.retrieval.vector_store import index_chunks, get_collection
from backend.retrieval.reranker import DocumentReranker
from backend.agent.graph import create_knowledge_graph
from backend.agent.llm_client import rewrite_question, generate_answer
from backend.services.audit_logger import log_audit_event


BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"


# --------------------------------------------------
# Application startup and shutdown
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("\nLoading embedding model...")

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Embedding model loaded!")

    # ----------------------------------------------
    # Document ingestion and indexing
    # ----------------------------------------------

    print("\nChecking ChromaDB collection...")

    collection = get_collection()

    if collection.count() == 0:

        print("ChromaDB is empty. Starting document ingestion...")

        documents = load_all_documents(str(DOCUMENTS_DIR))

        print(f"Loaded {len(documents)} documents.")

        chunks = chunk_documents(
            documents,
            chunk_size=450,
            overlap=60
        )

        print(f"Generated {len(chunks)} chunks.")

        total_indexed = index_chunks(
            chunks,
            embedding_model
        )

        print(f"Successfully indexed {total_indexed} chunks.")

    else:

        print(
            f"ChromaDB already contains {collection.count()} chunks. "
            "Skipping ingestion."
        )

    # ----------------------------------------------
    # Load reranker
    # ----------------------------------------------

    print("\nLoading reranker...")

    reranker = DocumentReranker()

    print("Reranker loaded!")

    # ----------------------------------------------
    # Initialize LangGraph
    # ----------------------------------------------

    print("\nCreating LangGraph...")

    app.state.knowledge_graph = create_knowledge_graph(
        embedding_model=embedding_model,
        reranker=reranker,
        rewrite_fn=rewrite_question,
        answer_fn=generate_answer
    )

    print("LangGraph initialized successfully!")

    yield

    print("\nSecure Knowledge Assistant shutting down...")


# --------------------------------------------------
# FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Secure Knowledge Assistant",
    description="AI-powered secure document assistant",
    version="1.0.0",
    lifespan=lifespan
)

security = HTTPBearer(auto_error=False)


# --------------------------------------------------
# API key authentication
# --------------------------------------------------

def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
):

    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Missing API key"
        )

    user = authenticate_api_key(credentials.credentials)

    if user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    return user


# --------------------------------------------------
# Request model
# --------------------------------------------------

class AskRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=1000
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):

        if not value.strip():
            raise ValueError("Question cannot be empty")

        return value.strip()


# --------------------------------------------------
# Home endpoint
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Welcome to Secure Knowledge Assistant",
        "status": "Backend is running"
    }


# --------------------------------------------------
# Health endpoint
# --------------------------------------------------

@app.get("/health")
def health_check():

    return {
        "status": "healthy"
    }


# --------------------------------------------------
# User profile endpoint
# --------------------------------------------------

@app.get("/profile")
def get_profile(
    current_user: dict = Depends(get_current_user)
):

    return {
        "message": "Authentication successful",
        "team": current_user["team"],
        "allowed_teams": current_user["allowed_teams"]
    }


# --------------------------------------------------
# Ask endpoint with audit logging
# --------------------------------------------------

@app.post("/ask")
def ask_question(
    request: AskRequest,
    current_user: dict = Depends(get_current_user)
):

    team = current_user["team"].lower()

    allowed_teams = [
        value.lower()
        for value in current_user["allowed_teams"]
    ]

    initial_state = {
        "question": request.question,
        "team": team,
        "allowed_teams": allowed_teams,
        "retrieved_chunks": [],
        "rewritten_question": None,
        "rewrite_count": 0,
        "is_relevant": False,
        "answer": "",
        "citations": []
    }

    outcome = "error"

    try:

        result = app.state.knowledge_graph.invoke(
            initial_state
        )

        answer = result["answer"]

        citations = result.get("citations", [])

        outcome = "answered" if citations else "refused"

        return {
            "question": request.question,
            "answer": answer,
            "citations": citations
        }

    except Exception as error:

        print(
            "Knowledge assistant error:",
            type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Unable to process your question right now"
        )

    finally:

        try:

            log_audit_event(
                team=team,
                tool="POST /ask",
                query=request.question,
                outcome=outcome
            )

        except Exception as audit_error:

            print(
                "Audit logging error:",
                type(audit_error).__name__
            )
