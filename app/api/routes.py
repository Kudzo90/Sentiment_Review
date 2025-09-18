from fastapi import APIRouter, File, UploadFile, HTTPException, BackgroundTasks, Depends
import logging
from typing import List

from app.api.models import (
    SentimentRequest, 
    BatchSentimentRequest, 
    SentimentResponse, 
    BatchSentimentResponse,
    FileUploadResponse,
    MonitoringStats
)
from app.core.model_manager import sentiment_model
from app.core.security import detect_adversarial_attack
from app.services.file_processor import process_file
from app.services.monitoring import get_monitoring_stats

logger = logging.getLogger("sentiment_api.routes")

router = APIRouter()

@router.post("/predict", response_model=SentimentResponse)
async def predict(request: SentimentRequest):
    """
    Analyze the sentiment of a single text input.
    Returns sentiment classification (positive/negative), confidence score, and processing time.
    """
    try:
        # Check for potential adversarial attacks
        if detect_adversarial_attack(request.text):
            raise HTTPException(status_code=400, detail="Potential adversarial attack detected")
            
        result = sentiment_model.predict(request.text)
        return result
    except Exception as e:
        logger.error(f"Error processing request: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict/batch", response_model=BatchSentimentResponse)
async def predict_batch(request: BatchSentimentRequest):
    """
    Analyze sentiment for multiple text inputs.
    Returns sentiment classification for each text along with confidence scores.
    """
    import time
    start_time = time.time()
    
    try:
        # Check for potential adversarial attacks in each text
        for text in request.texts:
            if detect_adversarial_attack(text):
                raise HTTPException(status_code=400, detail="Potential adversarial attack detected")
        
        results = [sentiment_model.predict(text) for text in request.texts]
        total_time = time.time() - start_time
        
        return {"results": results, "processing_time": total_time}
    except Exception as e:
        logger.error(f"Error processing batch request: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict/file", response_model=FileUploadResponse)
async def predict_from_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """
    Process a CSV or TXT file containing text for sentiment analysis.
    For CSV files, the first column should contain the text to analyze.
    For TXT files, each line is treated as a separate text.
    """
    try:
        result = await process_file(file, background_tasks)
        return result
    except Exception as e:
        logger.error(f"Error processing file: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/monitoring/stats", response_model=MonitoringStats)
async def get_stats():
    """Get API usage statistics and model performance metrics"""
    try:
        stats = get_monitoring_stats()
        return stats
    except Exception as e:
        logger.error(f"Error getting monitoring stats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))