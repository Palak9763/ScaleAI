
# ScaleAI — Scalable AI Inference & Monitoring System

A Kubernetes-based AI inference engineering project demonstrating containerized model serving, horizontal autoscaling, fault tolerance, observability, automated testing, and performance benchmarking.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C)
![Docker](https://img.shields.io/badge/Docker-Containerization-2496ED)
![Kubernetes](https://img.shields.io/badge/Kubernetes-Orchestration-326CE5)
![Prometheus](https://img.shields.io/badge/Prometheus-Monitoring-E6522C)
![Grafana](https://img.shields.io/badge/Grafana-Visualization-F46800)
![Locust](https://img.shields.io/badge/Locust-Load_Testing-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

## Project Highlights

- 1,443 completed requests with zero recorded failures.
- Automatic horizontal scaling from 2 to 4 Kubernetes replicas.
- Distributed load testing with 25 concurrent virtual users.
- Real-time monitoring using Prometheus and Grafana.
- Verified Kubernetes pod self-healing and deployment rollback.
- Automated testing and Docker build workflow using GitHub Actions.

## Problem Statement

Deploying machine learning models requires more than exposing a prediction endpoint. Reliable inference systems need reproducible packaging, resource management, health monitoring, fault tolerance, and the ability to respond to changing workloads.

ScaleAI explores these engineering challenges through an end-to-end, locally deployed AI inference system.

## System Architecture

```mermaid
flowchart TD
    Client["Client / Locust"] --> Service["Kubernetes ClusterIP Service"]
    Service --> P1["ScaleAI Pod 1"]
    Service --> P2["ScaleAI Pod 2"]
    Service -.-> P3["Additional Pod 3"]
    Service -.-> P4["Additional Pod 4"]

    P1 --> M1["FastAPI + DistilBERT"]
    P2 --> M2["FastAPI + DistilBERT"]
    P3 --> M3["FastAPI + DistilBERT"]
    P4 --> M4["FastAPI + DistilBERT"]

    P1 --> MS["Metrics Server"]
    P2 --> MS
    P3 --> MS
    P4 --> MS
    MS --> HPA["Horizontal Pod Autoscaler"]
    HPA --> Deployment["Kubernetes Deployment"]
    Deployment -.-> P3
    Deployment -.-> P4

    Prometheus["Prometheus"] -.-> P1
    Prometheus -.-> P2
    Prometheus -.-> P3
    Prometheus -.-> P4
    Prometheus --> Grafana["Grafana Dashboard"]
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Backend Framework | FastAPI |
| ASGI Server | Uvicorn |
| Data Validation | Pydantic |
| Inference Engine | PyTorch CPU |
| NLP Model | Hugging Face DistilBERT |
| Containerization | Docker |
| Orchestration | Kubernetes / Minikube |
| Autoscaling | Horizontal Pod Autoscaler |
| Resource Metrics | Kubernetes Metrics Server |
| Monitoring | Prometheus |
| Visualization | Grafana |
| Load Testing | Locust |
| Automated Testing | Pytest, HTTPX |
| Continuous Integration | GitHub Actions |

## Implemented Features

### AI Inference Service

- Pretrained DistilBERT sentiment classification.
- Positive and negative sentiment predictions.
- Confidence scoring and inference latency measurement.
- Single model initialization per application process.
- Stateless architecture supporting horizontal replication.
- Strict Pydantic input and output validation.
- CPU-only inference using evaluation and inference modes.
- Synchronous prediction route executed through FastAPI's worker threadpool.
- Structured JSON logging without raw user text.
- Environment-variable configuration.
- Interactive Swagger API documentation.

### Containerization

- Lightweight Python 3.11 slim base image.
- CPU-only PyTorch dependencies.
- Non-root container execution.
- Model weights downloaded during image build.
- Reproducible container packaging.
- Docker health checks.

### Kubernetes Orchestration

- Dedicated ScaleAI namespace.
- Kubernetes Deployment and ClusterIP Service.
- Startup, readiness, and liveness probes.
- CPU and memory requests and limits.
- Automatic pod replacement.
- Deployment rollback verification.
- CPU-based horizontal autoscaling.

### Observability

- Prometheus metrics endpoint.
- HTTP request counters.
- Prediction throughput monitoring.
- Custom inference latency histogram.
- Grafana monitoring dashboard.
- Average inference latency and P95 estimation.
- Available inference replica monitoring.

### Load Testing

- Locust-based concurrent user simulation.
- Automated response validation.
- Baseline testing with 5 users.
- Moderate load testing with 10 users.
- Cluster-wide testing with 25 users.
- Saved benchmark reports and autoscaling evidence.

## Repository Structure

```text
ScaleAI/
├── .github/
│   └── workflows/
│       └── ci.yml
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── inference.py
│   ├── schemas.py
│   └── config.py
├── tests/
│   └── test_api.py
├── k8s/
│   ├── namespace.yaml
│   ├── deployment.yaml
│   ├── service.yaml
│   ├── hpa.yaml
│   ├── prometheus.yaml
│   ├── grafana.yaml
│   ├── locust.yaml
│   └── dashboards/
│       └── scaleai-dashboard.json
├── load_testing/
│   ├── locustfile.py
│   └── results/
├── docs/
│   ├── day01-notes.md
│   └── benchmark-report.md
├── Dockerfile
├── .dockerignore
├── .gitignore
├── .env.example
├── requirements.txt
├── requirements-dev.txt
├── README.md
└── LICENSE
```

## Getting Started

### Prerequisites

- Python 3.11
- Git
- Docker Desktop
- Minikube
- kubectl

### 1. Clone the Repository

```powershell
git clone https://github.com/Palak9763/ScaleAI.git
cd ScaleAI
```

### 2. Create a Virtual Environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

The runtime requirements use CPU-only PyTorch packages.

### 4. Optional Environment Configuration

```powershell
Copy-Item .env.example .env
```

### 5. Start the API

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Swagger documentation:

http://localhost:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service information |
| GET | `/health` | Liveness status |
| GET | `/ready` | Model readiness status |
| POST | `/predict` | Sentiment classification |
| GET | `/metrics` | Prometheus metrics |
| GET | `/docs` | Swagger documentation |

### Example Prediction

```powershell
$body = @{ text = "I love this product!" } | ConvertTo-Json

Invoke-RestMethod `
  -Uri "http://localhost:8000/predict" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

Example response:

```json
{
  "sentiment": "POSITIVE",
  "confidence": 0.999878,
  "inference_time_ms": 14.885
}
```

### Health and Readiness Checks

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/ready
```

## Docker Deployment

Build the application image:

```powershell
docker build -t scaleai:v3 .
```

Run the container:

```powershell
docker run --rm --name scaleai -p 8001:8000 scaleai:v3
```

Access the API:

http://localhost:8001/docs

Inspect container status and logs:

```powershell
docker ps --filter "name=scaleai"
docker logs scaleai
```

## Kubernetes Deployment

Start Minikube and enable resource metrics:

```powershell
minikube start
minikube addons enable metrics-server
```

Load the Docker image into Minikube:

```powershell
minikube image load scaleai:v3
```

Deploy the application:

```powershell
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/hpa.yaml
```

Verify deployment:

```powershell
kubectl get pods -n scaleai
kubectl get services -n scaleai
kubectl get hpa -n scaleai
kubectl top pods -n scaleai
```

Access the inference API locally:

```powershell
kubectl port-forward service/scaleai 8002:8000 -n scaleai
```

API documentation:

http://localhost:8002/docs

Note: kubectl port forwarding selects a backend pod and should not be used to establish cluster-wide load distribution.

## Horizontal Pod Autoscaling

| Configuration | Value |
|---|---|
| Minimum replicas | 2 |
| Maximum replicas | 4 |
| CPU request per replica | 250m |
| CPU limit per replica | 1000m |
| Memory request per replica | 512Mi |
| Memory limit per replica | 1536Mi |
| HPA CPU target | 60% |

Monitor autoscaling:

```powershell
kubectl get hpa -n scaleai -w
```

Inspect scaling events:

```powershell
kubectl describe hpa scaleai-hpa -n scaleai
```

### Verified Autoscaling Result

During cluster-wide load testing, Kubernetes automatically increased the deployment from two to four replicas.

The HPA recorded a SuccessfulRescale event confirming CPU-based horizontal scaling.

## Monitoring and Observability

### Prometheus

```powershell
kubectl apply -f k8s/prometheus.yaml
kubectl port-forward service/prometheus 9090:9090 -n scaleai
```

Dashboard:

http://localhost:9090

### Grafana

```powershell
kubectl apply -f k8s/grafana.yaml
kubectl port-forward service/grafana 3000:3000 -n scaleai
```

Dashboard:

http://localhost:3000

Import the dashboard configuration from:

[k8s/dashboards/scaleai-dashboard.json](k8s/dashboards/scaleai-dashboard.json)

Select the configured Prometheus data source if prompted.

### Dashboard Panels

- Available AI Pods
- Prediction Throughput
- Average Inference Latency
- P95 Inference Latency

## Load Testing

### Local Load Testing

Install Locust if it is not already installed:

```powershell
python -m pip install locust
```

Start Locust:

```powershell
locust -f load_testing/locustfile.py
```

Open:

http://localhost:8089

For local Kubernetes port-forward testing, configure the host as:

http://localhost:8002

### Cluster-wide Load Testing

Create the Locust script ConfigMap:

```powershell
kubectl create configmap scaleai-locust-script --from-file=locustfile.py=load_testing/locustfile.py -n scaleai --dry-run=client -o yaml | kubectl apply -f -
```

Start the Kubernetes load testing job:

```powershell
kubectl apply -f k8s/locust.yaml
```

Monitor the experiment:

```powershell
kubectl logs -f job/scaleai-load-test -n scaleai
```

In a separate terminal:

```powershell
kubectl get hpa -n scaleai -w
```

Wait for completion:

```powershell
kubectl wait --for=condition=complete job/scaleai-load-test -n scaleai --timeout=480s
```

Delete the completed job before repeating the experiment:

```powershell
kubectl delete job scaleai-load-test -n scaleai
```

## Performance Benchmark Results

| Metric | Moderate Load | Cluster-wide Load |
|---|---:|---:|
| Concurrent users | 10 | 25 |
| Completed requests | 417 | 1,443 |
| Failed requests | 0 | 0 |
| Failure rate | 0% | 0% |
| Average latency | 120.51 ms | 3,319 ms |
| Median latency | 33 ms | 2,200 ms |
| P95 latency | 490 ms | 11,000 ms |
| P99 latency | 1,600 ms | 21,000 ms |
| Maximum latency | 3,580 ms | 22,266 ms |

The cluster-wide test ran for approximately five minutes and achieved an aggregate throughput of 4.69 requests per second.

### Key Findings

- Zero recorded failures across both reported experiments.
- Automatic horizontal scaling from two to four replicas.
- Increased response latency under higher concurrency.
- CPU utilization exceeded the HPA target.
- The configured maximum replica count was reached.

These experiments used different concurrency levels and traffic paths, so the results do not represent a controlled comparison of scaling efficiency.

Detailed results:

- [Performance Benchmark Report](docs/benchmark-report.md)
- [Raw Benchmark Results](load_testing/results/)

## Automated Testing

Run mocked unit tests:

```powershell
python -m pytest -v -k "not smoke"
```

Run the full test suite:

```powershell
python -m pytest -v
```

The test suite includes mocked API tests and a real-model smoke test.

## Continuous Integration

GitHub Actions is configured to automatically:

1. Check out the repository.
2. Configure Python 3.11.
3. Install runtime and development dependencies.
4. Validate dependency compatibility.
5. Execute Pytest.
6. Build the Docker image after successful tests.

Workflow execution status:

[GitHub Actions](https://github.com/Palak9763/ScaleAI/actions)

The workflow provides continuous integration. Automated continuous deployment is outside the current project scope.

## Known Limitations

- Local single-node Kubernetes environment.
- CPU-only inference without batching or GPU acceleration.
- Elevated tail latency under higher concurrent load.
- Maximum autoscaling limit of four replicas.
- Automatic scale-down has not been independently verified.
- One transient FailedGetScale Unauthorized warning was observed; its cause remains unverified.
- Prometheus histogram buckets require extension for high-latency percentile estimation.
- No cloud deployment or automated continuous deployment.
- Response validation does not establish model classification accuracy.

## Future Enhancements

- Multi-node Kubernetes deployment.
- ONNX Runtime and model quantization.
- Inference batching and CPU thread optimization.
- Extended latency histogram buckets.
- Distributed tracing using OpenTelemetry.
- Cloud infrastructure deployment.
- Automated continuous deployment.

## Engineering Learning Outcomes

This project demonstrates practical experience in:

- AI model serving and inference engineering.
- Containerization and Kubernetes orchestration.
- Resource management and horizontal scaling.
- Fault tolerance and deployment recovery.
- Observability and application monitoring.
- Performance benchmarking and bottleneck analysis.
- Automated software testing and continuous integration.

Additional learning notes:

[Engineering Notes](docs/day01-notes.md)

## Author

**Palak Deshmukh**

AI Engineering | Backend Development | MLOps

GitHub: [Palak9763](https://github.com/Palak9763)

## License

This project is licensed under the MIT License.
