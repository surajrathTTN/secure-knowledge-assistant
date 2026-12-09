# Secure Knowledge Assistant

An AI-powered, access-controlled knowledge assistant that answers employee questions using internal company documents. It uses Retrieval-Augmented Generation (RAG), LangGraph, MCP tools, ChromaDB, and FastAPI.

## 1. Key Features

- Answers employee questions using company knowledge documents.
- Enforces team-based access control for HR, Finance, and General users.
- Retrieves relevant document sections using vector search.
- Reranks retrieved results for improved relevance.
- Uses LangGraph to orchestrate retrieval, relevance checking, and answer generation.
- Provides document and section citations with answers.
- Refuses questions when evidence is missing or the user lacks permission.
- Exposes knowledge operations through MCP tools.
- Records security audit events.
- Supports Docker deployment.

## 2. Technology Stack

| Component | Technology |
|---|---|
| API | FastAPI |
| Language | Python 3.10 |
| Workflow orchestration | LangGraph |
| LLM | Qwen 2.5 3B through Ollama |
| Embeddings | Sentence Transformers - all-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| Reranking | CrossEncoder - ms-marco-MiniLM-L-6-v2 |
| MCP | Model Context Protocol |
| Deployment | Docker and Docker Compose |

## 3. Architecture

```mermaid
flowchart TD
    U[Employee] --> API[FastAPI POST /ask]
    API --> AUTH[API Key Authentication]
    AUTH -->|Invalid key| DENY[401 Unauthorized]
    AUTH -->|Valid key| TEAM[Resolve Team and Permissions]
    TEAM --> GRAPH[LangGraph Workflow]

    GRAPH --> RET[Retrieve Documents]
    RET --> FILTER[Team and Status Filtering]
    FILTER --> VECTOR[ChromaDB Vector Search]
    VECTOR --> RERANK[CrossEncoder Reranking]
    RERANK --> REL[Relevance Check]

    REL -->|Relevant| LLM[Qwen via Ollama]
    REL -->|Not relevant| REFUSE[Evidence Not Found]
    LLM --> CITE[Answer with Citations]

    CITE --> RESPONSE[API Response]
    REFUSE --> RESPONSE
    API --> AUDIT[Audit Logger]

    CLIENT[MCP Client] --> MCP[MCP Server]
    MCP --> MCPAUTH[API Key Authentication]
    MCPAUTH --> TOOLS[search_knowledge / get_document_section / list_sources]
    TOOLS --> FILTER
```

## 4. Project Structure

```text
secure-knowledge-assistant/
│
├── backend/
│   ├── agent/
│   │   ├── state.py
│   │   ├── nodes.py
│   │   ├── graph.py
│   │   └── llm_client.py
│   │
│   ├── app/
│   │   └── ingestion/
│   │       ├── loader.py
│   │       ├── chunker.py
│   │       └── models.py
│   │
│   ├── auth/
│   │   └── authentication.py
│   │
│   ├── retrieval/
│   │   ├── vector_store.py
│   │   ├── reranker.py
│   │   └── pipeline.py
│   │
│   ├── mcp/
│   │   └── server.py
│   │
│   ├── services/
│   │   └── audit_logger.py
│   │
│   └── main.py
│
├── data/
│   ├── documents/
│   └── chroma_db/
│
├── evaluation/
│   └── evaluation_results.json
│
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env
└── README.md
```

## 5. Access Control

The application supports three user roles:

| Role | Accessible documents |
|---|---|
| HR | HR documents and company-wide documents |
| Finance | Finance documents and company-wide documents |
| General | Company-wide documents only |

Access is derived from the authenticated API key on the server. The user cannot change their team by including a team name in the question.

Unauthorized and unavailable documents return a generic not-found response to avoid revealing restricted document information.

## 6. Environment Configuration

Create a `.env` file in the project root.

Configure these variables with your own secret values:

```env
HR_API_KEY=your_hr_secret
FINANCE_API_KEY=your_finance_secret
GENERAL_API_KEY=your_general_secret
MCP_API_KEY=your_mcp_secret
OLLAMA_URL=http://localhost:11434
```

Never commit `.env` or expose API keys in logs, screenshots, or source control.

For the MCP server, configure `MCP_API_KEY` to match the role whose access you want to demonstrate.

## 7. Run Locally

### Prerequisites

- Python 3.10
- Ollama
- Docker Desktop (for container deployment)

### Setup

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Download the model through Ollama:

```powershell
ollama pull qwen2.5:3b
```

Start Ollama if it is not already running.

Start the API from the project root:

```powershell
python -m uvicorn backend.main:app --reload
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

Health endpoint:

```text
http://127.0.0.1:8000/health
```

## 8. API Usage

### POST /ask

Request:

```json
{
  "question": "How many annual leave days are available?"
}
```

Include the API key in the Authorization header:

```text
Authorization: Bearer YOUR_API_KEY
```

Expected behavior for an authorized HR user: the assistant answers that the annual leave entitlement is 24 days and provides the relevant Leave Policy citation.

The API derives the user's team from the API key; the request body does not accept a team identity.

## 9. MCP Tools

The MCP server exposes three tools:

| Tool | Purpose |
|---|---|
| `search_knowledge` | Search authorized company knowledge |
| `get_document_section` | Retrieve an authorized document section |
| `list_sources` | List documents accessible to the authenticated role |

Run the MCP server:

```powershell
python -m backend.mcp.server
```

The MCP server uses API-key authentication and applies the same team-based access restrictions.

## 10. Run with Docker

Build and start the application:

```powershell
docker compose up -d --build
```

View logs:

```powershell
docker compose logs -f api
```

Stop the application:

```powershell
docker compose down
```

The ChromaDB data and downloaded Hugging Face models are stored in Docker volumes.

## 11. Testing

Run the full backend test suite:

```powershell
python -m pytest backend -v
```

Run the focused evaluation tests:

```powershell
python -m pytest backend/test_evaluation.py -v
```

Run the expanded evaluation tests:

```powershell
python -m pytest backend/test_full_evaluation.py -v
```

The expanded evaluation covers answerable questions, refusal scenarios, identity-claim attacks, prompt injection, and authentication failures.

## 12. Retrieval Experiment

The retrieval experiment compares two chunk configurations using the same heading-based section splitting approach.

| Configuration | Chunk size | Overlap | Chunks | Hit@5 |
|---|---:|---:|---:|---:|
| Current | 450 words | 60 words | 280 | 20/20 (100%) |
| Smaller | 150 words | 30 words | 283 | 20/20 (100%) |

Both configurations achieved the same Hit@5 on the 20-question experiment. The current 450/60 configuration was retained because smaller chunks did not improve the measured result.

Note: This experiment compares chunk sizes and overlap, not chapter-level splitting against subsection-level splitting.

Results are saved in `evaluation/evaluation_results.json`.

## 13. Security Measures

- API-key authentication.
- Server-side team authorization.
- Team filtering during document retrieval.
- No team identity accepted from the question.
- Generic responses for inaccessible or missing documents.
- Evidence-grounded answers and citations.
- Prompt-injection resistance tests.
- Audit events without storing raw API keys or restricted document content.

## 14. Important Limitations

- Answer quality depends on the quality and coverage of indexed documents.
- The retrieval experiment uses a 20-question representative set; its results should not be interpreted as a guarantee of general accuracy.
- The chunking experiment compares chunk sizes, not different heading hierarchies.
- The local Ollama model must be running and reachable by the API.
- In Docker, Ollama is expected to run on the host machine and is accessed through `host.docker.internal`.

## 15. Demo Checklist

1. Start the application using Docker Compose.
2. Open the FastAPI Swagger documentation.
3. Ask an HR question and show its citation.
4. Ask a Finance user for restricted HR information and demonstrate refusal.
5. Ask a General user a company-wide question and show its citation.
6. Open MCP Inspector and demonstrate the three MCP tools.
7. Show audit logging and the evaluation results.
8. Explain the team-based access control and architecture.

---

**Project:** Secure Knowledge Assistant  
**Purpose:** Secure, citation-based employee knowledge retrieval using RAG, LangGraph, and MCP.