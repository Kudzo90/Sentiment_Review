import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AdamW
from datasets import load_dataset
from torch.utils.data import DataLoader
import logging
import os
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger("train_model")

# Configuration
MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "models" / "sentiment_model"
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
NUM_EPOCHS = 3
EPSILON = 0.01  # Perturbation size for adversarial examples
MAX_SEQ_LENGTH = 512

def create_adversarial_examples(model, inputs, epsilon=EPSILON):
    """Generate adversarial examples using FGSM"""
    # Clone inputs and set requires_grad
    perturbed_inputs = {k: v.clone().detach() for k, v in inputs.items() if isinstance(v, torch.Tensor)}
    for k in perturbed_inputs:
        if k == 'input_ids':
            continue  # Skip perturbing discrete tokens
        perturbed_inputs[k].requires_grad = True
    
    # Forward pass
    outputs = model(**perturbed_inputs, labels=inputs['labels'])
    loss = outputs.loss
    
    # Backward pass
    loss.backward()
    
    # Create perturbation
    for k in perturbed_inputs:
        if k == 'input_ids':
            continue
        if perturbed_inputs[k].grad is not None:
            perturbation = epsilon * torch.sign(perturbed_inputs[k].grad)
            perturbed_inputs[k] = perturbed_inputs[k] + perturbation
            perturbed_inputs[k] = torch.clamp(perturbed_inputs[k], 0, 1)  # Ensure valid values
            perturbed_inputs[k].detach_()
    
    return perturbed_inputs

def train_model():
    logger.info("Starting model training with adversarial defense")
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Load tokenizer and model
    logger.info(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    
    # Load dataset
    logger.info("Loading IMDB dataset")
    dataset = load_dataset("imdb")
    train_dataset = dataset["train"].shuffle(seed=42).select(range(10000))  # Using subset for faster training
    test_dataset = dataset["test"].shuffle(seed=42).select(range(1000))
    
    # Tokenize dataset
    logger.info("Tokenizing dataset")
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=MAX_SEQ_LENGTH)
    
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_test = test_dataset.map(tokenize_function, batched=True)
    
    # Prepare data loaders
    train_dataloader = DataLoader(
        tokenized_train.remove_columns(["text"]), 
        batch_size=BATCH_SIZE, 
        shuffle=True
    )
    test_dataloader = DataLoader(
        tokenized_test.remove_columns(["text"]), 
        batch_size=BATCH_SIZE
    )
    
    # Setup training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    
    # Training loop with adversarial training
    logger.info("Starting training")
    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0
        
        for batch_idx, batch in enumerate(train_dataloader):
            # Move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Standard forward pass
            outputs = model(**batch)
            loss = outputs.loss
            
            # Generate adversarial examples
            adv_batch = create_adversarial_examples(model, batch)
            
            # Forward pass with adversarial examples
            adv_outputs = model(**adv_batch)
            adv_loss = adv_outputs.loss
            
            # Combined loss (standard + adversarial)
            combined_loss = loss + adv_loss
            total_loss += combined_loss.item()
            
            # Backward and optimize
            combined_loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            # Log progress
            if (batch_idx + 1) % 50 == 0:
                logger.info(f"Epoch {epoch+1}/{NUM_EPOCHS}, Batch {batch_idx+1}/{len(train_dataloader)}, Loss: {combined_loss.item():.4f}")
        
        avg_loss = total_loss / len(train_dataloader)
        logger.info(f"Epoch {epoch+1}/{NUM_EPOCHS}, Average Loss: {avg_loss:.4f}")
        
        # Evaluate
        evaluate_model(model, test_dataloader, device)
    
    # Save the model
    logger.info(f"Saving model to {OUTPUT_DIR}")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    logger.info("Training complete")

def evaluate_model(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            predictions = torch.argmax(outputs.logits, dim=-1)
            correct += (predictions == batch["labels"]).sum().item()
            total += batch["labels"].size(0)
    
    accuracy = correct / total
    logger.info(f"Evaluation Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    train_model()