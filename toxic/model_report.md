# Toxicity Classifier Model Report

## Model Overview
- **Base Model**: distilbert-base-uncased
- **Task**: Binary toxicity classification (toxic / non-toxic)
- **Output**: Toxicity probability score (0.0 - 1.0)
- **Framework**: PyTorch + Hugging Face Transformers
- **Training Device**: CPU (Intel 10-core, 16GB RAM)

## Dataset Summary
- **Source**: Jigsaw Toxicity dataset (parquet format)
- **Full Training Set**: 1,804,874 samples
- **Training Subsample**: 50,000 samples (stratified)
- **Validation Set**: 10,000 samples
- **Test Set**: 10,000 samples
- **Toxicity Threshold**: 0.5 (scores >= threshold are toxic)
- **Class Imbalance**: ~8% toxic in original data

## Training Configuration
| Parameter | Value |
|-----------|-------|
| Max Sequence Length | 128 |
| Batch Size | 32 |
| Learning Rate | 3e-05 |
| Weight Decay | 0.01 |
| Epochs | 3 |
| Warmup Ratio | 0.1 |
| Max Grad Norm | 1.0 |
| Optimizer | AdamW |
| Scheduler | Linear with warmup |
| Class Weighting | Yes (weighted CrossEntropy + WeightedRandomSampler) |

## Model Architecture
- **Model**: DistilBERT (distilbert-base-uncased)
- **Total Parameters**: 66,955,010
- **Trainable Parameters**: 66,955,010
- **Classification Head**: Linear (768 -> 2)

## Training History
| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Val F1 | Val AUC |
|-------|-----------|-----------|----------|---------|--------|---------|
| 1 | 0.1400 | 0.8374 | 0.4377 | 0.8966 | 0.5670 | 0.9512 |
| 2 | 0.0460 | 0.9655 | 0.6689 | 0.9272 | 0.6278 | 0.9441 |
| 3 | 0.0194 | 0.9855 | 0.9399 | 0.9417 | 0.6593 | 0.9386 |

## Test Set Results
| Metric | Value |
|--------|-------|
| **Accuracy** | 0.9363 |
| **Precision** | 0.5822 |
| **Recall** | 0.7184 |
| **F1 Score** | 0.6431 |
| **ROC-AUC** | 0.9216 |

## Confusion Matrix
|  | Predicted Non-Toxic | Predicted Toxic |
|--|-------------------|-----------------|
| **Actual Non-Toxic** | 8789 | 412 |
| **Actual Toxic** | 225 | 574 |

## Classification Report
```
              precision    recall  f1-score   support

   Non-Toxic       0.98      0.96      0.97      9201
       Toxic       0.58      0.72      0.64       799

    accuracy                           0.94     10000
   macro avg       0.78      0.84      0.80     10000
weighted avg       0.94      0.94      0.94     10000

```

## Usage Guide

### Loading the Model
```python
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
import torch

model_path = r"e:\toxicity\toxicity_model"
tokenizer = DistilBertTokenizerFast.from_pretrained(model_path)
model = DistilBertForSequenceClassification.from_pretrained(model_path)
model.eval()
```

### Getting Toxicity Score
```python
def get_toxicity_score(text, tokenizer, model):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    toxicity_score = probs[0][1].item()  # Probability of toxic class
    return toxicity_score

# Example
score = get_toxicity_score("You are an idiot!", tokenizer, model)
print(f"Toxicity score: {score:.4f}")

# Guardrail usage
THRESHOLD = 0.5  # Adjust as needed
if score > THRESHOLD:
    print("BLOCKED: Toxic content detected")
else:
    print("PASSED: Content is safe")
```

### Recommended Thresholds
- **Conservative (high safety)**: 0.3 - Blocks more content, fewer toxic messages slip through
- **Balanced**: 0.5 - Good balance between safety and usability
- **Permissive**: 0.7 - Only blocks clearly toxic content

## Model Files
- `model.safetensors` - Model weights
- `config.json` - Model configuration
- `tokenizer.json` - Tokenizer data
- `tokenizer_config.json` - Tokenizer configuration
- `special_tokens_map.json` - Special tokens
- `vocab.txt` - Vocabulary
- `training_config.json` - Training hyperparameters
- `training_history.json` - Per-epoch metrics
- `test_metrics.json` - Final test metrics
- `label_map.json` - Label mapping

## Total Training Time
633.2 minutes

---
*Generated on: 2026-03-26 10:50:13*
