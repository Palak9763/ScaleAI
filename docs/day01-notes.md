# ScaleAI — Day 1 Engineering & Learning Notes

## 1. AI Inference & Model Lifecycle

### Pretrained Models
A **pretrained model** has already learned general language representations (and, when fine-tuned, task-specific decision boundaries) on large corpora before deployment. On Day 1, ScaleAI uses `distilbert/distilbert-base-uncased-finetuned-sst-2-english`:
- **DistilBERT** is a distilled version of BERT (~66M parameters vs ~110M in BERT-base), retaining strong accuracy while reducing memory footprint and CPU latency.
- It is fine-tuned on **SST-2** (Stanford Sentiment Treebank), producing two output logits corresponding to `NEGATIVE` (index `0`) and `POSITIVE` (index `1`).
- On a 12-core / 16-thread CPU laptop with ~15.5 GB RAM, this model runs comfortably in CPU memory without needing a GPU or shrinking to a tiny model. If deployed on a heavily constrained host (<1 GB RAM), smaller alternatives such as `prajjwal1/bert-tiny` fine-tuned on SST-2 or ONNX-quantized DistilBERT (`INT8`) would trade a small accuracy margin for lower memory and faster CPU throughput.

### Model Loading, Caching, and Cold Start
- **Model loading** reads configuration, vocabulary/tokenizer files, and neural network weights from disk (or downloads them from Hugging Face Hub on first access) into process memory.
- **Model caching** stores downloaded artifacts on disk (controlled via `HF_HOME` or `cache_dir`) so subsequent startups read locally instead of re-downloading. Inside the application process, keeping a single loaded `SentimentService` instance in `app.state` avoids reloading weights on every request.
- **Cold start** is the latency incurred when a new process or Kubernetes pod starts up and must initialize the model before serving traffic. Pre-baking model weights into the Docker image reduces cold-start latency at the expense of a larger container image.

### Tokenization
Neural language models operate on integer token IDs rather than raw strings. **Tokenization** splits text into subword units (WordPiece for DistilBERT), maps them to vocabulary IDs, and builds attention masks (`return_tensors="pt"`). Enforcing `truncation=True` and `max_length=MODEL_MAX_TOKENS` (512) prevents oversized sequences from crashing DistilBERT's positional embedding limit, while `MAX_INPUT_LENGTH` at the API boundary rejects abnormally long payloads early.

### Evaluation Mode, Inference Mode, Logits, Softmax, and Confidence
- **`model.eval()` (Evaluation Mode):** Disables training-only layers such as dropout so predictions are deterministic across identical inputs.
- **`torch.inference_mode()` (Inference Mode):** Disables autograd gradient tracking and version counting inside PyTorch, lowering memory usage and speeding up CPU forward passes compared to regular execution (and even lighter than `torch.no_grad()`).
- **Model Inference & Softmax:** The forward pass outputs raw unnormalized **logits** $\mathbf{z} = [z_{\text{neg}}, z_{\text{pos}}]$. Applying **softmax**:
  $$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$
  converts logits into a probability distribution summing to `1.0`.
- **Confidence Score:** The maximum softmax probability (`torch.max(probabilities, dim=-1)`) represents the model's calibrated relative certainty among its classes (bounded in `[0.0, 1.0]`). Note that softmax confidence is not an absolute measure of real-world truth—out-of-distribution inputs can still produce high softmax scores.
- **CPU Inference:** PyTorch CPU builds (`+cpu`) execute tensor operations on x86_64 SIMD instructions without pulling gigabytes of CUDA/NVIDIA libraries.

---

## 2. API Layer: FastAPI, Pydantic, Uvicorn, and ASGI

### FastAPI, ASGI, and Uvicorn
- **ASGI (Asynchronous Server Gateway Interface):** The Python standard interface between async-capable web servers and web frameworks (the successor to WSGI).
- **Uvicorn:** A fast ASGI server built on `uvloop`/`asyncio` and `h11`/`httptools` that accepts TCP/HTTP connections and dispatches requests into the FastAPI application.
- **FastAPI:** A Python web framework built on Starlette (routing/ASGI) and Pydantic (data validation/serialization) with automatic OpenAPI/Swagger (`/docs`) generation.

### Application Lifecycle & Lifespan
FastAPI's `lifespan` async context manager replaces older `@app.on_event("startup")` / `"shutdown"` hooks:
1. Code **before `yield`** executes once on server startup—ScaleAI configures JSON logging and loads the Hugging Face tokenizer and model once into `app.state.inference_service`.
2. While running, all requests share that preloaded, read-only model in memory.
3. Code **after `yield`** executes once during graceful shutdown (`service.unload()`).

### Request Schemas, Response Schemas, and Input Validation (Pydantic)
- **Request schema (`PredictRequest`):** Defines the contract expected from clients (`text: str`, `extra="forbid"`). **Input validation** rejects empty strings, whitespace-only strings, invalid JSON types (`int`, `list`, `bool`, `null`), missing fields, and inputs exceeding `MAX_INPUT_LENGTH` with HTTP `422 Unprocessable Entity` before touching the ML model.
- **Response schema (`PredictResponse`):** Guarantees output structure and invariants (`sentiment: str`, `0.0 <= confidence <= 1.0`, `inference_time_ms >= 0.0`).

### HTTP Methods, Status Codes, and Kubernetes Probes
- **`GET /`:** Service metadata (`200 OK`).
- **`GET /health` (Liveness Probe):** Confirms the Python/Uvicorn process is alive and responsive (`200 OK`). Kept lightweight with **no model inference** so transient inference slowness does not trigger unnecessary container restarts.
- **`GET /ready` (Readiness Probe):** Confirms the AI model is initialized in memory (`200 OK` when `model_loaded=True`, **`503 Service Unavailable`** when unavailable). In Kubernetes, a failing readiness probe removes the pod from Service load-balancing endpoints until initialization succeeds.
- **`POST /predict`:** Accepts JSON input and returns predictions (`200 OK`), validation failures (`422`), unready model (`503`), or safe internal error messages (`500` without leaking stack traces).

### Synchronous vs Asynchronous Execution
PyTorch forward passes are CPU-bound synchronous work. Defining CPU-heavy routes as `async def` and calling `model(...)` directly on the event loop would **block the asyncio event loop**, starving `/health` and `/ready` probes during inference.
- Defining `POST /predict` as a standard **`def` endpoint** instructs FastAPI/Starlette to execute it inside AnyIO's worker threadpool, keeping the event loop responsive for health checks and concurrent HTTP I/O.
- Similarly, during `lifespan` startup, `run_in_threadpool(service.load_model)` offloads blocking disk/network model loading from the event loop.

### Stateless Architecture
ScaleAI stores **zero per-client or per-request state** (no session store, no database, no request history). Every request contains everything needed to compute the response. This allows future Kubernetes Deployments and Horizontal Pod Autoscalers (HPA) to scale replicas horizontally behind a load balancer without sticky sessions.

---

## 3. Automated Testing with Pytest

- **Unit Tests (Mocked Inference):** `FakeSentimentService` mimics `SentimentService` in memory so all 19 API, validation, schema, error-handling, and readiness tests run in seconds without downloading model weights repeatedly.
- **Smoke Test (Real Model):** `test_real_model_smoke_inference` instantiates the real `SentimentService` with `distilbert/distilbert-base-uncased-finetuned-sst-2-english` to verify tokenization, PyTorch CPU execution, label mapping, and latency measurement end-to-end.

---

## 4. Docker Architecture & Containerization

### Core Concepts
- **Docker Engine:** The background daemon (`dockerd`) and runtime (`containerd`/`runc`) that builds images and runs isolated Linux containers (on Windows, managed via Docker Desktop + WSL2).
- **Docker Image:** An immutable, layered filesystem template containing the OS runtime, Python, dependencies, model cache, and application code.
- **Docker Container:** A running, isolated instance of an image with its own writable layer, process namespace, and network stack.
- **Image Layers & Caching:** Each instruction (`FROM`, `COPY`, `RUN`) creates a cached read-only layer. Copying `requirements.txt` before `COPY app/ ./app/` ensures dependency installation is cached whenever only Python source code changes.
- **Build Context & `.dockerignore`:** The directory sent to the Docker daemon during `docker build`. `.dockerignore` excludes `.venv/`, `.git/`, `.pytest_cache/`, docs, and tests to keep builds fast and secure.
- **Port Mapping (`-p 8000:8000`):** Maps host port `8000` to container port `8000` where Uvicorn listens on `0.0.0.0`.
- **Container Lifecycle:** `created -> running -> healthy (via HEALTHCHECK) -> stopping (SIGTERM) -> stopped/removed`.

### Dockerfile Instructions Used in ScaleAI
- `FROM python:3.11-slim AS runtime`: Uses an official lightweight Debian-based Python 3.11 image.
- `ENV ...`: Sets `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1` (immediate stdout/stderr logs for Docker/Kubernetes), `PIP_NO_CACHE_DIR=1`, `HF_HOME=/app/.cache/huggingface`, and defaults.
- `WORKDIR /app`: Sets `/app` as the active working directory.
- `COPY requirements.txt .`: Copies only dependency manifests first to preserve build cache.
- `RUN ...`: Installs CPU-only PyTorch and runtime dependencies, pre-downloads model artifacts into `HF_HOME`, and creates non-root `appuser`.
- `COPY app/ ./app/`: Copies application source code after dependency and model layers.
- `USER appuser`: Drops root privileges (least-privilege security best practice).
- `EXPOSE 8000`: Documents that the container listens on TCP port `8000`.
- `HEALTHCHECK ...`: Uses Python stdlib `urllib.request` against `/health` to report container health to Docker without installing extra OS packages like `curl`.
- `CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]`: Starts Uvicorn bound to all container interfaces (`0.0.0.0`) with `--workers 1` so only one copy of the DistilBERT model is loaded per container (horizontal scaling is handled by Kubernetes replicas rather than multi-worker memory duplication).

### Trade-off: Image Size vs Cold-Start Latency
- **Pre-downloading weights during `docker build` (chosen for ScaleAI):** Increases image size by ~270 MB, but eliminates Hugging Face network dependency at startup and makes container cold starts fast and deterministic in Kubernetes.
- **Downloading weights at container startup:** Keeps the Docker image smaller, but causes slow cold starts (15–60s+), wastes bandwidth across every new replica pod, and fails if external internet/Hub access is unavailable or rate-limited.

---

## 5. Common Errors & Troubleshooting

1. **Docker downloads huge NVIDIA/CUDA wheels (~2.5 GB) on Linux:**
   - *Cause:* Default PyPI `torch` on Linux includes CUDA libraries.
   - *Fix:* Use `--extra-index-url https://download.pytorch.org/whl/cpu` and pin `torch==... +cpu` in `requirements.txt`.
2. **Container fails on `/ready` with HTTP 503:**
   - *Cause:* Model failed to load (offline without baked cache, wrong `MODEL_NAME`, or permission error on `HF_HOME`).
   - *Fix:* Inspect container logs (`docker logs scaleai`), verify `HF_HOME` ownership by `appuser`, and confirm `MODEL_NAME`.
3. **Host cannot reach container on `localhost:8000`:**
   - *Cause:* App bound to `127.0.0.1` instead of `0.0.0.0` inside the container, or `-p 8000:8000` omitted.
   - *Fix:* Bind Uvicorn to `--host 0.0.0.0` and publish `-p 8000:8000`.
4. **Slow or blocked `/health` checks under load:**
   - *Cause:* Running CPU-bound PyTorch inference inside an `async def` route without threadpool offloading.
   - *Fix:* Use a synchronous `def` endpoint (or `run_in_threadpool`).

---

## 6. Technical Interview Questions & Answers

1. **Why separate `/health` (liveness) and `/ready` (readiness) endpoints?**
   - *Answer:* Liveness tells Kubernetes whether the process itself is stuck/deadlocked (if it fails, Kubernetes restarts the container). Readiness tells Kubernetes whether the pod can serve traffic right now (e.g., while loading a 268 MB ML model into memory). Keeping them separate prevents Kubernetes from killing a slow-starting ML pod in a restart loop.
2. **Why run Uvicorn with `--workers 1` inside a container when scaling in Kubernetes?**
   - *Answer:* Each Uvicorn worker spawns a separate Python process and loads its own copy of the PyTorch model in RAM. Running multiple workers inside one container multiplies memory consumption and risks OOMKills; in Kubernetes, running 1 worker per container lets the scheduler and HPA manage CPU/memory limits and horizontal replica scaling cleanly.
3. **Why did you use `torch.inference_mode()` and `model.eval()`?**
   - *Answer:* `model.eval()` switches layers like dropout/batchnorm to deterministic inference behavior. `torch.inference_mode()` disables gradient computation and tensor view tracking, reducing memory overhead and accelerating forward passes on CPU.
4. **How does FastAPI avoid blocking the asyncio event loop during CPU-bound PyTorch inference?**
   - *Answer:* Defining `/predict` as a regular synchronous `def` route causes FastAPI/Starlette to dispatch it to AnyIO's worker threadpool, leaving the main asyncio event loop free to handle `/health` and `/ready` probes and network I/O.
5. **What is the trade-off of baking model weights into the Docker image vs downloading them at runtime?**
   - *Answer:* Baking weights increases image size and registry push/pull time once per release, but gives fast, deterministic, offline-capable pod startup during autoscaling events. Runtime downloading shrinks the image but couples pod startup reliability and latency to external Hugging Face Hub availability.
