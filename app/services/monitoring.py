import time
import logging
from fastapi import FastAPI
from prometheus_client import Counter, Histogram, Gauge
import statistics
from typing import Dict, Any, List

logger = logging.getLogger("sentiment_api.monitoring")

# Monitoring data
request_times: List[float] = []
prediction_counts: Dict[str, int] = {"positive": 0, "negative": 0}
confidence_scores: List[float] = []

# Prometheus metrics
REQUESTS = Counter('sentiment_api_requests_total', 'Total number of requests')
PREDICTIONS = Counter('sentiment_api_predictions', 'Predictions by sentiment', ['sentiment'])
PROCESSING_TIME = Histogram('sentiment_api_processing_seconds', 'Time spent processing request')
CONFIDENCE = Gauge('sentiment_api_confidence', 'Confidence of predictions')

def setup_monitoring(app: FastAPI):
    """Setup monitoring middleware and endpoints"""
    
    @app.middleware("http")
    async def monitoring_middleware(request, call_next):
        # Track request time
        start_time = time.time()
        response = await call_next(request)
        duration = time.time() - start_time
        
        # Update Prometheus metrics
        REQUESTS.inc()
        PROCESSING_TIME.observe(duration)
        
        return response

def record_prediction(result: Dict[str, Any]):
    """Record prediction metrics"""
    sentiment = result["sentiment"]
    confidence = result["confidence"]
    processing_time = result["processing_time"]
    
    # Update internal metrics
    prediction_counts[sentiment] += 1
    confidence_scores.append(confidence)
    request_times.append(processing_time)
    
    # Update Prometheus metrics
    PREDICTIONS.labels(sentiment=sentiment).inc()
    CONFIDENCE.set(confidence)

def get_monitoring_stats() -> Dict[str, Any]:
    """Get current monitoring statistics"""
    if not request_times:
        return {
            "total_requests": 0,
            "avg_processing_time": 0,
            "prediction_distribution": prediction_counts,
            "avg_confidence": 0,
            "min_confidence": 0,
            "max_confidence": 0
        }
    
    return {
        "total_requests": len(request_times),
        "avg_processing_time": statistics.mean(request_times),
        "prediction_distribution": prediction_counts,
        "avg_confidence": statistics.mean(confidence_scores),
        "min_confidence": min(confidence_scores),
        "max_confidence": max(confidence_scores)
    }