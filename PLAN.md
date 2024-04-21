# Pythia — Agentic LLM Search Backend

## Project Overview
Scalable Python backend that uses LangGraph to orchestrate a multi-step LLM agent over 10k+ documentation pages (500k+ chunks). The agent dynamically retrieves context via Pinecone vector search, reasons over it, or invokes external generative AI APIs through MCP tool-calling. A FastAPI layer deployed on AWS handles concurrent queries; LangFuse tracks latency and eval metrics with a target 40% end-to-end latency reduction.

## Tech Stack
- **Orchestration:** LangGraph (agent graph), LangChain
- **LLM:** Anthropic Claude (claude-sonnet-4-6) via MCP
- **Vector DB:** Pinecone (serverless index, cosine similarity)
- **Embedding:** text-embedding-3-small (OpenAI) or Cohere embed-v3
- **API Layer:** FastAPI + Uvicorn
- **Eval / Observability:** LangFuse, Prometheus, Grafana
- **Queue / Async:** asyncio, Redis (result cache)
- **Cloud:** AWS (ECS Fargate, ECR, S3, ALB)
- **Container:** Docker, Docker Compose

## Architecture Overview
```
Client
  │  POST /search
  ▼
┌─────────────────────────────────────┐
│          FastAPI Gateway            │
│    rate limiting · auth · tracing   │
└──────────────┬──────────────────────┘
               │
       ┌───────▼────────┐
       │  LangGraph     │
       │  Agent Graph   │
       │                │
       │  ┌──────────┐  │
       │  │ Retrieve │◄─┼── Pinecone (500k chunks)
       │  └────┬─────┘  │
       │       │        │
       │  ┌────▼──────┐ │
       │  │  Reason   │◄┼── Claude LLM
       │  └────┬──────┘ │
       │       │        │
       │  ┌────▼──────┐ │
       │  │ MCP Tools │◄┼── External GenAI APIs
       │  └───────────┘ │
       └───────┬────────┘
               │
       ┌───────▼────────┐
       │   LangFuse     │   ← traces, evals, latency
       └────────────────┘
```

## Project Structure
```
pythia/
├── services/
│   ├── ingest/
│   │   ├── chunker.py          # recursive text splitter, 512-token chunks, 64-token overlap
│   │   ├── embedder.py         # batch embed with retry + rate-limit backoff
│   │   ├── uploader.py         # upsert to Pinecone in batches of 100
│   │   └── pipeline.py         # orchestrates ingest: load → chunk → embed → upload
│   ├── retrieval/
│   │   ├── retriever.py        # hybrid search: dense (Pinecone) + BM25 rerank
│   │   ├── reranker.py         # Cohere rerank or cross-encoder
│   │   └── cache.py            # Redis semantic cache (TTL 300s)
│   └── agent/
│       ├── graph.py            # LangGraph StateGraph definition
│       ├── nodes.py            # node functions: retrieve, reason, tool_call, synthesize
│       ├── state.py            # AgentState TypedDict
│       ├── tools.py            # MCP tool schemas + dispatch
│       └── prompts.py          # system + node-level prompts
├── api/
│   ├── main.py                 # FastAPI app, lifespan, middleware
│   ├── routes.py               # POST /search, GET /health, GET /metrics
│   ├── schemas.py              # SearchRequest, SearchResponse, ChunkResult
│   └── middleware.py           # auth, rate limiting, LangFuse tracing middleware
├── eval/
│   ├── bench.py                # LangFuse dataset eval runner
│   ├── metrics.py              # RAGAS: faithfulness, answer relevance, context precision
│   └── dataset.json            # 100-question golden eval set
├── deploy/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── ecs-task-def.json
│   └── alb.tf                  # Terraform: ALB + ECS Fargate + ECR
└── monitoring/
    ├── prometheus.yml
    └── grafana/
        └── dashboards/
            └── pythia.json
```

## Phase 1: Document Ingest Pipeline
**Goal:** Chunk 10k+ docs and load 500k+ vectors into Pinecone.

### Tasks
1. `services/ingest/chunker.py`:
   - `RecursiveCharacterTextSplitter` with `chunk_size=512`, `chunk_overlap=64`
   - Preserve source URL + section heading as metadata
   - Output: `list[Chunk]` — `{id, text, metadata: {source, heading, page}}`
2. `services/ingest/embedder.py`:
   - Batch embed using OpenAI `text-embedding-3-small` (dimensions=1536)
   - Exponential backoff on rate-limit errors (max 5 retries)
   - `embed_batch(chunks: list[Chunk], batch_size=100) -> list[Vector]`
3. `services/ingest/uploader.py`:
   - Pinecone serverless index: `dimension=1536`, `metric=cosine`
   - `upsert_batch(vectors, namespace="docs")` with progress bar
   - Idempotent: skip vectors whose IDs already exist
4. `services/ingest/pipeline.py`:
   - CLI entrypoint: `python -m services.ingest.pipeline --source-dir ./docs --namespace docs`
   - Parallel embedding with `asyncio.gather` across batches
   - Log: chunks created, vectors upserted, elapsed time
5. `requirements.txt` for ingest:
   - `langchain-text-splitters`, `openai`, `pinecone-client`, `tqdm`, `aiohttp`

## Phase 2: Retrieval Service with Hybrid Search
**Goal:** Fast, high-recall retrieval with semantic cache.

### Tasks
1. `services/retrieval/retriever.py`:
   - `PineconeRetriever.search(query: str, top_k=20) -> list[Chunk]`:
     - Embed query → vector search in Pinecone → return top-k with scores
   - Hybrid: merge dense Pinecone results with BM25 sparse results (60/40 weight)
   - Filter by metadata namespace or source domain
2. `services/retrieval/reranker.py`:
   - `CohereReranker.rerank(query, chunks, top_n=5) -> list[RankedChunk]`
   - Falls back to score-based truncation if Cohere unavailable
3. `services/retrieval/cache.py`:
   - Redis semantic cache: hash query embedding → lookup cached result
   - `get(query_embedding) -> SearchResponse | None`
   - `set(query_embedding, response, ttl=300)`
   - Similarity threshold: cosine > 0.97 = cache hit

## Phase 3: LangGraph Agent
**Goal:** Multi-step agent that retrieves, reasons, and calls MCP tools.

### Tasks
1. `services/agent/state.py`:
   ```python
   class AgentState(TypedDict):
       query: str
       retrieved_chunks: list[Chunk]
       reasoning: str
       tool_calls: list[ToolCall]
       tool_results: list[ToolResult]
       final_answer: str
       iterations: int
   ```
2. `services/agent/nodes.py` — four node functions:
   - `retrieve_node(state)`: calls `PineconeRetriever.search` + reranker → updates `retrieved_chunks`
   - `reason_node(state)`: Claude LLM call with retrieved context → produces `reasoning` and decides next action (answer / tool_call / re-retrieve)
   - `tool_node(state)`: dispatches MCP tool calls → updates `tool_results`
   - `synthesize_node(state)`: final answer generation with citations
3. `services/agent/graph.py`:
   - `StateGraph` with nodes: `retrieve → reason → {tool | synthesize}`
   - Conditional edge from `reason`: if `tool_calls` → `tool_node` → back to `reason`; else → `synthesize`
   - Max iterations guard: if `state.iterations > 5` → force `synthesize`
4. `services/agent/tools.py` — MCP tool schemas:
   - `search_web(query)` — Brave Search API
   - `generate_code_example(language, topic)` — Claude code generation
   - `lookup_api_reference(api_name, method)` — structured API doc lookup
   - `summarize_document(url)` — fetch + summarize external page
5. `services/agent/prompts.py`:
   - System: "You are Pythia, an expert technical search assistant. Answer questions using the retrieved documentation context. When context is insufficient, use available tools."
   - Reason node: includes retrieved chunks formatted as `[Source N] {heading}: {text}`

## Phase 4: FastAPI Gateway
**Goal:** HTTP API with auth, rate limiting, and LangFuse tracing.

### Tasks
1. `api/schemas.py`:
   ```python
   class SearchRequest(BaseModel):
       query: str          # max 500 chars
       namespace: str = "docs"
       top_k: int = 5
       use_cache: bool = True

   class ChunkResult(BaseModel):
       text: str
       source: str
       score: float

   class SearchResponse(BaseModel):
       answer: str
       sources: list[ChunkResult]
       latency_ms: float
       trace_id: str
   ```
2. `api/routes.py`:
   - `POST /search`: validate → check cache → run agent graph → return response
   - `GET /health`: returns service + Pinecone + Redis status
   - `GET /metrics`: Prometheus metrics endpoint
3. `api/middleware.py`:
   - API key auth header (`X-API-Key`)
   - Rate limit: 60 req/min per key using Redis token bucket
   - LangFuse trace: wrap each request in a `langfuse.trace()` context, record input/output/latency
4. `api/main.py`:
   - Lifespan: init Pinecone, Redis, LangFuse, LangGraph on startup
   - Prometheus: track `search_latency_seconds`, `search_requests_total`, `cache_hit_total`
   - `uvicorn` with 4 workers, `--limit-concurrency 200`

## Phase 5: LangFuse Eval & Benchmarking
**Goal:** Measure quality and hit 40% latency reduction vs naive single-call baseline.

### Tasks
1. `eval/dataset.json`: 100 Q&A pairs spanning top retrieved namespaces
2. `eval/metrics.py`:
   - RAGAS metrics: faithfulness, answer relevance, context precision, context recall
   - Latency: p50/p95/p99 end-to-end from API request to response
3. `eval/bench.py`:
   - `LangFuseDatasetEval`: run dataset against live API, log scores to LangFuse
   - Baseline: single Claude call with no retrieval → compare answer quality + latency
   - Target: ≥40% p95 latency reduction vs baseline (via cache + reranking)
4. Optimization levers tracked:
   - Embedding cache hit rate (target >60%)
   - Reranker top-n reduction (20→5 chunks before LLM call)
   - Async parallel retrieval for multi-query expansion

## Phase 6: AWS Deploy
**Goal:** Production-ready ECS Fargate deployment behind ALB.

### Tasks
1. `deploy/Dockerfile`:
   - Multi-stage: `python:3.12-slim` builder → runtime image
   - Non-root user, no dev deps in final image
2. `deploy/docker-compose.yml`:
   - Services: `pythia-api`, `redis`, `prometheus`, `grafana`
   - Env vars via `.env` file (Pinecone key, OpenAI key, LangFuse key)
3. `deploy/ecs-task-def.json`:
   - Fargate: 1 vCPU / 2 GB RAM per task
   - Auto-scaling: target 70% CPU utilization, min 2 / max 10 tasks
4. `deploy/alb.tf`:
   - ALB + target group + ECS service wired via Terraform
   - HTTPS listener with ACM cert
5. `monitoring/prometheus.yml` + Grafana dashboard:
   - Panel: p50/p95/p99 search latency, cache hit rate, agent iteration distribution, error rate
