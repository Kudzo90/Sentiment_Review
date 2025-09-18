import torch
import logging
from typing import Dict, Any

from app.config import ADVERSARIAL_EPSILON

logger = logging.getLogger("sentiment_api.security")

def apply_adversarial_defense(model, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """
    Apply adversarial defense to input before prediction.
    This helps make the model more robust against adversarial attacks.
    """
    # Create a copy of inputs to avoid modifying the original
    defended_inputs = {k: v.clone().detach() for k, v in inputs.items()}
    
    # We don't modify discrete tokens (input_ids)
    # Only continuous embeddings like attention_mask can be perturbed
    for k in defended_inputs:
        if k == 'input_ids':
            continue
            
        # Add small random noise as a defense mechanism
        if defended_inputs[k].dtype == torch.float32:
            noise = torch.randn_like(defended_inputs[k]) * ADVERSARIAL_EPSILON
            defended_inputs[k] = torch.clamp(defended_inputs[k] + noise, 0, 1)
    
    return defended_inputs

def detect_adversarial_attack(text: str) -> bool:
    """
    Detect potential adversarial attacks in the input text.
    
    This is a simple heuristic-based detection that looks for:
    1. Unusual character sequences
    2. Invisible characters
    3. Extremely long inputs
    
    Returns True if an attack is suspected.
    """
    # Check for unusually long inputs
    if len(text) > 5000:
        logger.warning(f"Potential attack detected: Unusually long input ({len(text)} chars)")
        return True
        
    # Check for invisible characters
    invisible_chars = ['\u200b', '\u200c', '\u200d', '\u2060', '\u2061', '\u2062', '\u2063', '\u2064']
    for char in invisible_chars:
        if char in text:
            logger.warning(f"Potential attack detected: Invisible character found")
            return True
            
    # Check for unusual character repetition
    for char in set(text):
        if text.count(char) > len(text) * 0.5 and len(text) > 20:
            logger.warning(f"Potential attack detected: Character '{char}' repeated unusually often")
            return True
            
    return False