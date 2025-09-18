import torch
import time
import logging
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, Any

from app.config import MODEL_PATH, DEFAULT_MODEL, MAX_SEQUENCE_LENGTH
from app.core.security import apply_adversarial_defense

logger = logging.getLogger("sentiment_api.model")

class SentimentModel:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self.load_model()
        
    def load_model(self):
        """Load the sentiment analysis model and tokenizer"""
        try:
            logger.info(f"Loading model from {MODEL_PATH}")
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
            self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
            self.model.to(self.device)
            self.model.eval()
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.warning(f"Failed to load model from {MODEL_PATH}: {str(e)}")
            logger.info(f"Loading default model: {DEFAULT_MODEL}")
            self.tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                DEFAULT_MODEL, 
                num_labels=2
            )
            self.model.to(self.device)
            self.model.eval()
            
    def predict(self, text: str) -> Dict[str, Any]:
        """
        Predict sentiment for a given text with adversarial defense
        """
        start_time = time.time()
        
        # Tokenize input
        inputs = self.tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            padding=True, 
            max_length=MAX_SEQUENCE_LENGTH
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Apply adversarial defense
        inputs = apply_adversarial_defense(self.model, inputs)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=1)
            prediction = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][prediction].item()
        
        # Map prediction to sentiment
        sentiment = "positive" if prediction == 1 else "negative"
        score = probabilities[0][1].item()  # Score for positive class
        
        processing_time = time.time() - start_time
        
        # Log prediction
        logger.debug(f"Prediction: {sentiment}, Confidence: {confidence:.4f}, Time: {processing_time:.4f}s")
        
        return {
            "text": text,
            "sentiment": sentiment,
            "score": score,
            "confidence": confidence,
            "processing_time": processing_time
        }

# Create a singleton instance
sentiment_model = SentimentModel()