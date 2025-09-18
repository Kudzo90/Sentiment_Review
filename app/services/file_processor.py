import pandas as pd
import io
import json
import time
from datetime import datetime
from fastapi import UploadFile, HTTPException, BackgroundTasks
import logging
from pathlib import Path

from app.core.model_manager import sentiment_model
from app.core.security import detect_adversarial_attack

logger = logging.getLogger("sentiment_api.file_processor")

async def process_file(file: UploadFile, background_tasks: BackgroundTasks):
    """Process uploaded file for sentiment analysis"""
    start_time = time.time()
    
    # Read file content
    content = await file.read()
    
    # Process based on file type
    if file.filename.endswith('.csv'):
        # Parse CSV
        try:
            csv_data = pd.read_csv(io.StringIO(content.decode('utf-8')))
            if len(csv_data.columns) == 0:
                raise HTTPException(status_code=400, detail="CSV file must have at least one column")
            
            texts = csv_data.iloc[:, 0].tolist()  # Use first column
        except Exception as e:
            logger.error(f"Error parsing CSV file: {str(e)}")
            raise HTTPException(status_code=400, detail=f"Error parsing CSV file: {str(e)}")
    
    elif file.filename.endswith('.txt'):
        # Parse TXT (one text per line)
        try:
            texts = content.decode('utf-8').splitlines()
        except Exception as e:
            logger.error(f"Error parsing TXT file: {str(e)}")
            raise HTTPException(status_code=400, detail=f"Error parsing TXT file: {str(e)}")
    
    else:
        raise HTTPException(status_code=400, detail="Only CSV and TXT files are supported")
    
    # Process texts (limit to first 1000 for safety)
    texts = [t for t in texts if t and not detect_adversarial_attack(t)][:1000]
    
    if not texts:
        raise HTTPException(status_code=400, detail="No valid texts found in file")
    
    results = [sentiment_model.predict(text) for text in texts]
    
    # Generate output filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"results_{timestamp}.json"
    output_path = Path("data") / "processed" / output_filename
    
    # Save results to file (in background)
    background_tasks.add_task(
        save_results_to_file, 
        results=results, 
        filepath=output_path
    )
    
    total_time = time.time() - start_time
    
    return {
        "message": f"Processed {len(results)} texts in {total_time:.2f} seconds",
        "results_file": str(output_filename),
        "sample_results": results[:5],  # Return first 5 results as preview
        "processing_time": total_time
    }

def save_results_to_file(results, filepath):
    """Save results to a file"""
    try:
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {filepath}")
    except Exception as e:
        logger.error(f"Error saving results to file: {str(e)}")