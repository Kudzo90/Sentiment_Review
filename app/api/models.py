from pydantic import BaseModel, Field
from typing import List, Optional

class SentimentRequest(BaseModel):
    text: str = Field(
        ..., 
        min_length=1, 
        example="I really enjoyed this movie!"
    )
    
class BatchSentimentRequest(BaseModel):
    texts: List[str] = Field(
        ..., 
        min_items=1, 
        example=["I loved it!", "Terrible experience"]
    )

class SentimentResponse(BaseModel):
    text: str
    sentiment: str
    score: float
    confidence: float
    processing_time: float

class BatchSentimentResponse(BaseModel):
    results: List[SentimentResponse]
    processing_time: float
    
class FileUploadResponse(BaseModel):
    message: str
    results_file: str
    sample_results: List[SentimentResponse]
    processing_time: float
    
class MonitoringStats(BaseModel):
    total_requests: int
    avg_processing_time: float
    prediction_distribution: dict
    avg_confidence: float
    min_confidence: float
    max_confidence: float