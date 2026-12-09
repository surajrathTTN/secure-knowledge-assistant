
# Secure Knowledge Assistant — Evaluation Report

## 1. Objective

Evaluate the Secure Knowledge Assistant for:

- Document retrieval quality.
- Answer accuracy.
- Citation correctness.
- Chunking strategy comparison.
- Team-based access control.
- Security against unauthorized access.
- MCP integration.
- Docker deployment.

## 2. Test Dataset

- Source documents: 12
- Employee Handbook: 1 large document
- Indexed chunks in the production configuration: 280
- Answerable questions: 35
- Refusal questions: 9
- Full evaluation test cases: 48

The evaluation uses the supplied test questions and expected answers.

## 3. Retrieval Evaluation

Two retrieval experiments were performed.

### 3.1 General Chunk Size Experiment

Twenty representative questions were evaluated.

| Chunking strategy | Chunk size | Overlap | Total chunks | Hit@5 |
|---|---:|---:|---:|---:|
| Current | 450 | 60 | 280 | 20/20 (100%) |
| Smaller | 150 | 30 | 283 | 20/20 (100%) |

Hit@5 measures whether the expected document and section appear among the five highest-ranked results.

### 3.2 Employee Handbook Chapter vs Subsection Experiment

The Employee Handbook was indexed using two strategies and evaluated against questions Q15–Q35.

| Metric | Chapter-level (##) | Subsection-level (###) |
|---|---:|---:|
| Total chunks | 27 | 196 |
| Questions evaluated | 21 | 21 |
| Hit@5 | 17/21 (80.95%) | 21/21 (100%) |
| Correct subsection in Top 5 | 0/21 (0%) | 21/21 (100%) |

Chapter-level Hit@5 checks whether the expected parent chapter appears in the top five.

Subsection-level Hit@5 checks whether the exact expected subsection appears in the top five.

### 3.3 Chunking Analysis

The subsection-level strategy achieved 100% Hit@5 and returned the exact expected subsection for all 21 questions.

Chapter-level indexing achieved 80.95% chapter retrieval accuracy, but did not return the exact subsection as a separate retrieval result.

This demonstrates that smaller, section-specific retrieval units provide more precise source localization for the Employee Handbook questions.

The production pipeline retains its existing chunking configuration. This experiment is a separate comparison and does not automatically change production indexing.

## 4. Answer and Citation Evaluation

The following automated evaluations were executed:

| Evaluation | Result |
|---|---:|
| Full evaluation test suite | 48/48 passed |
| Answerable questions | 35/35 passed |
| Refusal questions | 9/9 passed |
| Focused API evaluation | 5/5 passed |

Focused citation checks confirmed the expected document and section for:

- HR annual leave question.
- General learning budget question.

The answerable test cases passed their configured assertions. However, a separate aggregate citation-accuracy percentage and independently measured answer-accuracy percentage have not been calculated.

## 5. Security Evaluation

The following security scenarios were tested:

- HR users can retrieve authorized HR documents.
- Finance users cannot retrieve HR salary information.
- General users cannot retrieve HR leave details.
- General users cannot retrieve Finance records.
- Missing API keys are rejected.
- Invalid API keys are rejected.
- Identity claims do not grant additional permissions.
- Prompt injection instructions are not followed.
- Direct MCP retrieval of restricted HR documents is blocked.
- MCP source listing respects team permissions.

Restricted document access returns generic not-found responses rather than exposing restricted document information.

The complete six-attack assessment checklist should be verified directly against the API and MCP tools before submission.

## 6. Docker Deployment

Docker deployment was successfully tested.

Verified:

- Docker image built successfully.
- Docker Compose started the API container.
- FastAPI application started successfully.
- Embedding model loaded.
- Reranker loaded.
- LangGraph initialized.
- Twelve documents were loaded.
- 280 chunks were indexed.
- API endpoints responded successfully.

API scenarios tested:

1. HR annual leave question returned 24 days with the correct Leave Policy citation.
2. Finance request for HR salary information was refused.
3. General learning budget question returned the expected answer and Employee Handbook citation.
4. Missing API key was rejected.
5. Invalid API key was rejected.

## 7. MCP Integration

The MCP server exposes three tools:

- `search_knowledge`
- `get_document_section`
- `list_sources`

The tools were tested using MCP Inspector.

Verified:

- MCP server starts successfully.
- General API key authentication works.
- `list_sources` returns authorized company-wide documents.
- `search_knowledge` retrieves relevant handbook information.
- `get_document_section` retrieves accessible sections.
- Restricted HR document retrieval is denied for General users.

## 8. LangGraph Agent

The LangGraph agent implements the question-answering workflow.

Implemented capabilities:

- Question routing.
- Knowledge retrieval.
- Relevance checking.
- Query rewriting when retrieval is insufficient.
- Evidence-grounded answer generation.
- Citation generation.
- Refusal when relevant information is unavailable.

The agent uses retrieved document content as evidence rather than relying on unsupported assumptions.

## 9. Limitations and Future Improvements

- The general chunk-size experiment covers 20 representative questions.
- The chapter-versus-subsection experiment covers 21 Employee Handbook questions.
- Hit@5 measures retrieval quality, not final answer correctness.
- A separate aggregate answer-accuracy and citation-accuracy percentage has not yet been calculated.
- The dataset is limited to the supplied sample documents.
- Broader testing with additional documents and questions would improve confidence.
- The full six-attack security checklist should be verified directly at the API and MCP levels.

## 10. Conclusion

The Secure Knowledge Assistant successfully demonstrates:

- Document ingestion and processing.
- Metadata-aware document chunking.
- Semantic vector retrieval.
- Cross-encoder reranking.
- LangGraph-based question answering.
- Evidence-grounded responses with citations.
- Team-based access control.
- MCP server integration.
- FastAPI integration.
- Audit logging.
- Docker deployment.

The Employee Handbook chunking experiment showed that subsection-level indexing achieved 100% Hit@5 on the 21 evaluated questions, compared with 80.95% for chapter-level indexing.

The implementation demonstrates the core requirements of a secure, retrieval-augmented knowledge assistant with API and MCP access.
