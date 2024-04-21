# Pythia — Agentic LLM Search Backend

A scalable Python backend that uses LangGraph to orchestrate a multi-step AI agent over large documentation corpora (10k+ pages, 500k+ chunks). The agent dynamically retrieves context via Pinecone vector search, reasons over it using Claude, and invokes external tools through MCP tool-calling when context is insufficient.

## Architecture

```
Client
  │  POST /search
  ▼
┌──────────────────────────────────────────────────────┐
│                 FastAPI Gateway                       │
│     API key auth · token-bucket rate limit · CORS    │
│     LangFuse trace injection · Prometheus metrics    │
└─────────────────────┬────────────────────────────────┘
                      │
              ┌───────▼────────────────┐
              │  Semantic Cache        │  ← Redis (cosine sim ≥ 0.97, TTL 300s)
              │  (query embedding →    │
              │   cached response)     │
              └───────┬────────────────┘
                      │ cache miss
              ┌───────▼────────────────────────────┐
              │        LangGraph Agent Graph        │
              │                                     │
              │  ┌─────────┐    embed + search      │
              │  │ Retrieve │◄──────────────────────┼── Pinecone (500k chunks)
              │  └────┬────┘    Cohere rerank        │
              │       │                             │
              │  ┌────▼──────┐                      │
              │  │  Reason   │◄─────────────────────┼── Claude claude-sonnet-4-6
              │  └────┬──────┘  (prompt cache)      │
              │       │                             │
              │  ┌────▼──────┐  ┌───────────────┐  │
              │  │  Tool?    │→ │  MCP Tools    │  │
              │  └────┬──────┘  │  search_web   │  │
              │       │         │  gen_code     │  │
              │  ┌────▼──────┐  │  api_ref      │  │
              │  │Synthesize │  │  summarize    │  │
              │  └───────────┘  └───────────────┘  │
              └───────┬─────────────────────────────┘
                      │
              ┌───────▼────────┐
              │   LangFuse     │  ← traces, evals, scores
              └────────────────┘
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| API Framework | FastAPI + Uvicorn (4 workers, 200 max connections) |
| Agent Orchestration | LangGraph StateGraph |
| LLM | Anthropic Claude (claude-sonnet-4-6) with prompt caching |
| Vector DB | Pinecone serverless (cosine similarity, 1536-dim) |
| Embeddings | OpenAI text-embedding-3-small |
| Reranking | Cohere rerank-english-v3.0 (fallback: score truncation) |
| Cache | Redis semantic cache (cosine sim ≥ 0.97, TTL 300s) |
| Observability | LangFuse (traces + evals) + Prometheus + Grafana |
| Deployment | Docker, Docker Compose, AWS ECS Fargate |

## Project Structure

```
pythia/
├── services/
│   ├── ingest/
│   │   ├── chunker.py        # RecursiveCharacterTextSplitter, 512-token chunks
│   │   ├── embedder.py       # Async batch embedding, exponential backoff
│   │   ├── uploader.py       # Pinecone upsert, idempotent, tqdm progress
│   │   └── pipeline.py       # CLI: load → chunk → embed → upload
│   ├── retrieval/
│   │   ├── retriever.py      # PineconeRetriever, top_k=20, metadata filter
│   │   ├── reranker.py       # CohereReranker, score-fallback
│   │   └── cache.py          # Redis semantic cache
│   └── agent/
│       ├── state.py          # AgentState TypedDict
│       ├── prompts.py        # System + reason node prompts
│       ├── tools.py          # 4 MCP tools + dispatch
│       ├── nodes.py          # retrieve / reason / tool / synthesize nodes
│       └── graph.py          # LangGraph StateGraph
├── api/
│   ├── schemas.py            # SearchRequest, SearchResponse, ChunkResult
│   ├── middleware.py         # Auth, rate limit, LangFuse trace
│   ├── routes.py             # POST /search, GET /health, GET /metrics
│   └── main.py               # FastAPI app, lifespan, Prometheus
├── eval/
│   ├── dataset.json          # 20 Q&A pairs
│   ├── metrics.py            # RAGAS-style faithfulness/relevance/precision
│   └── bench.py              # LangFuse dataset eval runner
├── deploy/
│   ├── Dockerfile            # Multi-stage, non-root user
│   ├── docker-compose.yml    # api + redis + prometheus + grafana
│   ├── .env.example          # All env vars documented
│   └── ecs-task-def.json     # Fargate 1vCPU/2GB, Secrets Manager
└── monitoring/
    ├── prometheus.yml
    └── grafana/dashboards/pythia.json
```

## Quickstart

### Prerequisites

- Docker and Docker Compose
- API keys: Anthropic, OpenAI, Pinecone

### 1. Configure environment

```bash
cp deploy/.env.example deploy/.env
# Edit deploy/.env and fill in your API keys
```

### 2. Start all services

```bash
cd deploy
docker-compose up -d

# Check status
docker-compose ps
docker-compose logs -f pythia-api
```

Services will be available at:
- **Pythia API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000 (admin / pythia-admin)

### 3. Ingest documents

```bash
# From the project root (with virtual env activated)
python -m services.ingest.pipeline \
  --source-dir ./docs \
  --namespace docs \
  --index-name pythia-docs
```

## API Usage

### POST /search

Search for documentation and get an AI-generated answer.

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{
    "query": "How do I implement rate limiting in FastAPI?",
    "namespace": "docs",
    "top_k": 5,
    "use_cache": true
  }'
```

Response:
```json
{
  "answer": "To implement rate limiting in FastAPI...",
  "sources": [
    {
      "text": "Rate limiting can be implemented...",
      "source": "https://docs.example.com/rate-limiting",
      "score": 0.923,
      "heading": "Rate Limiting Guide"
    }
  ],
  "latency_ms": 312.4,
  "trace_id": "abc123",
  "cached": false,
  "iterations": 1
}
```

### GET /health

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "healthy",
  "services": {
    "redis": "healthy",
    "pinecone": "healthy (vectors=523847)",
    "langfuse": "healthy"
  },
  "version": "1.0.0"
}
```

### GET /metrics

```bash
curl http://localhost:8000/metrics
# Returns Prometheus text format
```

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | Yes | — | Claude API key |
| `OPENAI_API_KEY` | Yes | — | OpenAI embedding key |
| `PINECONE_API_KEY` | Yes | — | Pinecone API key |
| `PINECONE_INDEX_NAME` | No | `pythia-docs` | Pinecone index |
| `PINECONE_NAMESPACE` | No | `docs` | Pinecone namespace |
| `COHERE_API_KEY` | No | — | Cohere reranking (optional) |
| `BRAVE_SEARCH_API_KEY` | No | — | Brave Search tool (optional) |
| `REDIS_URL` | No | `redis://localhost:6379` | Redis connection |
| `LANGFUSE_SECRET_KEY` | No | — | LangFuse tracing |
| `LANGFUSE_PUBLIC_KEY` | No | — | LangFuse tracing |
| `PYTHIA_API_KEYS` | No | — | Comma-separated valid API keys |
| `PYTHIA_ENV` | No | `production` | `development` disables auth |
| `WORKERS` | No | `4` | Uvicorn worker count |
| `PORT` | No | `8000` | Server port |

See `deploy/.env.example` for the complete reference.

## Eval & Benchmarking

Run the RAGAS-style benchmark against the 20-question golden dataset:

```bash
# Ensure the API is running
python -m eval.bench \
  --api-url http://localhost:8000 \
  --api-key your-api-key \
  --concurrency 3
```

The benchmark:
1. Runs each question through the Pythia agent pipeline
2. Runs each question through a baseline single Claude call (no RAG)
3. Scores both using RAGAS-style metrics (faithfulness, answer relevance, context precision)
4. Compares p50/p95/p99 latency
5. Logs results to LangFuse
6. Prints a comparison table targeting ≥40% p95 latency reduction

### Metrics (how they are computed)

Defined in `eval/metrics.py`, run by `eval/bench.py`:

| Metric | Definition | Implementation |
|--------|------------|----------------|
| Faithfulness | Fraction of answer claims grounded in the retrieved context. | LLM-judge prompt: split answer into atomic claims, classify each as supported / unsupported by `sources`. |
| Answer relevance | Cosine similarity between the question embedding and an LLM-generated re-question of the answer. | OpenAI `text-embedding-3-small`. |
| Context precision | Of the chunks used, how many are actually relevant to the question (binary judge per chunk, then mean). | LLM-judge per chunk. |
| Retrieval Recall@k | For the 20 golden Q&A pairs, fraction whose annotated source URL appears in the top-k Pinecone hits. | Direct ID match against `eval/dataset.json`. |
| Exact match | Substring match of the gold answer span in the generated answer. | String comparison. |
| Latency p50 / p95 / p99 | Per-request wall time from API entry to response. | Computed from per-question timings. |

Reported as a markdown table from `eval/bench.py` and pushed to LangFuse as a dataset run.

## AWS Deployment

### Push to ECR and deploy to ECS

```bash
# Build and push
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com

docker build -t pythia -f deploy/Dockerfile .
docker tag pythia:latest ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com/pythia:latest
docker push ACCOUNT_ID.dkr.ecr.us-east-1.amazonaws.com/pythia:latest

# Register task definition
aws ecs register-task-definition \
  --cli-input-json file://deploy/ecs-task-def.json

# Update service
aws ecs update-service \
  --cluster pythia-cluster \
  --service pythia-api \
  --force-new-deployment
```

The ECS task definition (`deploy/ecs-task-def.json`) configures:
- **Fargate**: 1 vCPU / 2 GB RAM
- **Auto-scaling**: target 70% CPU, min 2 / max 10 tasks
- **Secrets**: all API keys from AWS Secrets Manager
- **Logging**: CloudWatch Logs (`/ecs/pythia-api`)

## Key Design Decisions

- **Prompt caching**: System prompt and large static contexts are marked with `cache_control: {type: ephemeral}` for Anthropic's prompt caching, reducing cost and latency on repeat calls.
- **Idempotent ingest**: Chunk IDs are SHA-256 hashes of content+source, enabling safe re-runs of the ingest pipeline without duplicating vectors.
- **Semantic cache**: Rather than exact-match caching, queries with cosine similarity ≥ 0.97 are treated as cache hits, dramatically increasing hit rate for semantically equivalent queries.
- **Max iterations guard**: The agent graph enforces a maximum of 5 reason→tool loops before forcing synthesis, preventing infinite loops.
- **Cohere reranking**: Reduces the LLM context from 20 retrieved chunks to 5, improving both answer quality and latency.
