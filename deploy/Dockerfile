# =============================================================================
# Pythia — Multi-stage Dockerfile
# Stage 1 (builder): install dependencies
# Stage 2 (runtime): minimal production image
# =============================================================================

# ---- Stage 1: Builder ----
FROM python:3.12-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip and install wheel
RUN pip install --upgrade pip wheel

# Copy requirements first for layer caching
COPY requirements.txt .

# Install dependencies into a virtual env for clean isolation
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --no-cache-dir -r requirements.txt


# ---- Stage 2: Runtime ----
FROM python:3.12-slim AS runtime

LABEL maintainer="pythia@example.com"
LABEL description="Pythia agentic LLM search backend"
LABEL version="1.0.0"

WORKDIR /app

# Install only runtime system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONPATH="/app"
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Create non-root user for security
RUN groupadd --gid 1001 pythia && \
    useradd --uid 1001 --gid pythia --shell /bin/bash --create-home pythia

# Copy application source
COPY --chown=pythia:pythia services/ ./services/
COPY --chown=pythia:pythia api/ ./api/
COPY --chown=pythia:pythia eval/ ./eval/

# Switch to non-root user
USER pythia

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

# Default command: run uvicorn with 4 workers
CMD ["python", "-m", "uvicorn", "api.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "4", \
     "--loop", "asyncio", \
     "--limit-concurrency", "200", \
     "--access-log"]
