# ScaleAI — Scalable AI Inference and Monitoring System

ScaleAI is a Kubernetes-focused AI inference engineering project centered on scalable model serving, automatic scaling, fault tolerance, observability, and performance engineering.

**Day 1** delivers the foundational containerized sentiment analysis microservice: a modular, tested, stateless FastAPI + PyTorch CPU inference service backed by Hugging Face Transformers.

---

## Problem Statement

Deploying machine learning models in production requires more than wrapping a model call in a script. Without process-level model caching, strict input validation, non-blocking execution, health/readiness separation, and reproducible container packaging, inference APIs suffer from high latency, out-of-memory crashes, slow autoscaling cold starts, and unsafe error exposure.

Day 1 establishes a clean, production-oriented inference API container that will serve as the workload unit for Kubernetes deployment, autoscaling, and observability on subsequent days.

---

## Day 1 Architecture

```mermaid
flowchart LR
    Client["Client (HTTP / JSON)"] --> FastAPI["FastAPI + Pydantic Validation"]
    FastAPI --> Tokenizer["DistilBERT Tokenizer (Truncated)"]
    Tokenizer --> Model["PyTorch CPU Model (eval + inference_mode)"]
    Model --> Response["Prediction Response (Sentiment, Confidence, Latency)"]
```

### Architectural Highlights
- **Single Process-Level Model Initialization:** `SentimentService` loads `distilbert/distilbert-base-uncased-finetuned-sst-2-english` once during FastAPI `lifespan` startup and reuses it across all requests.
- **Non-Blocking Inference Execution:** `POST /predict` is defined as a synchronous route so FastAPI runs CPU-bound PyTorch inference on AnyIO's worker threadpool rather than blocking the asyncio event loop.
- **Kubernetes-Ready Probes:** `/health` (liveness) stays lightweight without inference; `/ready` (readiness) reports HTTP `200` only when the model is loaded and HTTP `503` otherwise.
- **Stateless Design:** No per-request state, session storage, or database coupling—ready for horizontal pod replication.
- **Structured JSON Logging:** Emits single-line JSON logs with latency and token-count metadata while never logging raw user text.

---

## Technology Stack

| Component | Technology |
| :--- | :--- |
| Language | Python 3.11 |
| Web Framework | FastAPI (`0.168.0`) |
| ASGI Server | Uvicorn (`0.57.0`) |
| Validation & Config | Pydantic (`2.14.4`) |
| Inference Engine | PyTorch CPU (`2.15.0+cpu`) |
| Pretrained NLP | Hugging Face Transformers (`5.27.1`) |
| Testing | Pytest (`9.2.0`) + HTTPX (`0.29.0`) |
| Containerization | Docker (`python:3.11-slim`, non-root user) |

---

## Implemented Features

- Pretrained SST-2 sentiment classification (`POSITIVE` / `NEGATIVE`) on CPU
- Deterministic evaluation mode (`model.eval()`) and `torch.inference_mode()`
- Softmax confidence scoring (`[0.0, 1.0]`) and `time.perf_counter()` latency measurement
- Strict Pydantic request/response validation (rejects empty, whitespace-only, missing, non-string, and oversized inputs)
- Environment-variable configuration via `app/config.py` and `.env.example`
- Built-in Swagger UI documentation at `GET /docs`
- 19 mocked unit tests + 1 real-model end-to-end smoke test
- Non-root, CPU-only Docker image with pre-baked model weights and a Python `HEALTHCHECK`

---

## Folder Structure

```text
ScaleAI/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── inference.py
│   ├── schemas.py
│   └── config.py
├── tests/
│   ├── __init__.py
│   └── test_api.py
├── docs/
│   └── day01-notes.md
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .env.example
├── requirements.txt
├── requirements-dev.txt
├── README.md
└── LICENSE
```

---

## Local Installation & Virtual Environment Setup (Windows PowerShell)

1. **Create and activate a Python 3.11 virtual environment:**
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install runtime and development dependencies (CPU-only PyTorch):**
   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements-dev.txt
   ```
   > `requirements.txt` specifies `--extra-index-url https://download.pytorch.org/whl/cpu` and pins `torch==2.15.0+cpu` so CUDA packages are never downloaded.

3. **Optional environment overrides:**
   ```powershell
   Copy-Item .env.example .env
   ```

4. **Run the API locally:**
   ```powershell
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
   ```

---

## API Endpoints

| Method | Path | Purpose | Success Code |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Service name, version, running status | `200 OK` |
| `GET` | `/health` | Lightweight liveness probe (no inference) | `200 OK` |
| `GET` | `/ready` | Readiness probe verifying model initialization | `200 OK` / `503` |
| `POST` | `/predict` | Sentiment prediction, confidence, and latency | `200 OK` |
| `GET` | `/docs` | Interactive Swagger / OpenAPI UI | `200 OK` |

### Example Requests & Responses (PowerShell)

**Predict Sentiment (`POST /predict`):**
```powershell
$body = @{ text = "I love this product!" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body
```
Example response:
```json
{
  "sentiment": "POSITIVE",
  "confidence": 0.999878,
  "inference_time_ms": 14.885
}
```

**Health & Readiness Checks:**
```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get
Invoke-RestMethod -Uri "http://127.0.0.1:8000/ready" -Method Get
```

**Validation Error Example (`422 Unprocessable Entity`):**
```powershell
curl.exe -s -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d '{\"text\":\"\"}'
```

---

## Docker Build & Execution

1. **Build the image (`scaleai:v1`):**
   ```powershell
   docker build -t scaleai:v1 .
   ```
   > Model weights for `distilbert/distilbert-base-uncased-finetuned-sst-2-english` are pre-downloaded into `/app/.cache/huggingface` during image build so container startups do not depend on downloading weights at runtime.

2. **Run the container:**
   ```powershell
   docker run --rm --name scaleai -p 8000:8000 scaleai:v1
   ```
   *(If host port `8000` is already in use, map an alternate host port such as `-p 8001:8000`.)*

3. **Check container logs and status:**
   ```powershell
   docker ps --filter "name=scaleai"
   docker logs scaleai
   ```

---

## Automated Testing

Run fast mocked unit tests (no model download required):
```powershell
.\.venv\Scripts\python.exe -m pytest -v -k "not smoke"
```

Run the full suite including the real-model smoke test:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Current Limitations

- Single-replica, CPU-only inference without batching or GPU acceleration
- No Kubernetes manifests, Horizontal Pod Autoscaler (HPA), or Ingress yet
- No Prometheus metrics endpoint, Grafana dashboards, or distributed tracing yet
- No load testing benchmarks (Locust / k6) executed yet; scalability is not yet tested

---

## Future Roadmap

- **Day 2+:** Kubernetes Deployment, Service, ConfigMap, Liveness/Readiness probes, and resource requests/limits
- **Autoscaling & Load Testing:** HPA configuration and Locust/k6 concurrency benchmarking
- **Observability:** Prometheus `/metrics`, Grafana dashboards, latency percentiles (`p50`/`p95`/`p99`), and structured log aggregation
- **Performance Engineering:** ONNX Runtime / quantization exploration and graceful shutdown tuning

---

## Learning Notes

Detailed engineering concepts, architecture notes, and technical interview Q&A are documented in [docs/day01-notes.md](docs/day01-notes.md).

Kubernetes Deployment Progress

- Configured Kubernetes Deployment and ClusterIP Service.
- Implemented startup, readiness and liveness probes.
- Integrated Metrics Server for CPU and memory monitoring.
- Configured HPA with 2–4 replicas and a 60% CPU utilization target.
- Successfully verified pod self-healing and deployment rollback.
- Load-based autoscaling verification is pending.
- Next milestone: Prometheus and Grafana integration.
