"""Prometheus metrics for API requests and retrieval branches."""
from prometheus_client import CollectorRegistry, Counter, Histogram

registry = CollectorRegistry()
requests = Counter("video_rag_http_requests_total", "Completed requests",
                   ("method", "route", "status"), registry=registry)
http_duration = Histogram("video_rag_http_request_duration_seconds", "Time to response headers",
                          ("route",), registry=registry)
branch_duration = Histogram("video_rag_retrieval_duration_seconds", "Embedding and search latency",
                            ("branch",), registry=registry)
branch_errors = Counter("video_rag_retrieval_errors_total", "Failed retrieval branches",
                        ("branch",), registry=registry)
