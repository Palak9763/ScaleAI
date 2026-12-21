# ScaleAI — Performance Benchmark Report

## 1. Objective

Evaluate the reliability, performance and automatic horizontal scaling of a containerized AI inference service deployed on Kubernetes.

## 2. Testing Environment

- Model: DistilBERT sentiment classification
- Backend: FastAPI
- Containerization: Docker
- Kubernetes: Minikube (single-node cluster)
- Monitoring: Prometheus and Grafana
- Load testing: Locust
- Minimum replicas: 2
- Maximum replicas: 4
- CPU request per replica: 250m
- HPA CPU utilization target: 60%

## 3. Benchmark Results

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

The cluster-wide test achieved an aggregate throughput of 4.69 requests per second.

## 4. Autoscaling Verification

During the cluster-wide load test, Kubernetes automatically increased the number of replicas from two to four.

The Horizontal Pod Autoscaler recorded a SuccessfulRescale event, confirming automatic scaling based on CPU utilization.

## 5. Key Findings

- All completed requests passed response validation in both reported benchmarks.
- Kubernetes successfully distributed workload across multiple replicas.
- Automatic horizontal scale-up was demonstrated.
- Higher concurrency resulted in significantly increased response latency.
- The HPA reached its configured maximum replica count.

## 6. Known Limitations

- Testing was conducted on a local single-node Kubernetes cluster.
- The moderate test used port forwarding, while the cluster-wide test used the internal Kubernetes service. Therefore, these results are not a controlled comparison of scaling efficiency.
- CPU contention is a possible cause of elevated latency but requires further profiling.
- One FailedGetScale Unauthorized warning was observed during testing.
- Automatic scale-down was not independently verified.
- Prometheus inference histogram buckets require extension for accurately estimating high tail latencies.
- Response validation does not establish model classification accuracy.

## 7. Future Enhancements

- Multi-node Kubernetes deployment
- CPU and inference performance optimization
- Extended latency histogram buckets
- Cloud deployment
- Automated continuous deployment

## 8. Conclusion

ScaleAI successfully demonstrates containerized AI inference, Kubernetes orchestration, monitoring, load testing and CPU-based horizontal autoscaling. The cluster-wide benchmark completed 1,443 requests with zero recorded failures while automatically scaling from two to four replicas.