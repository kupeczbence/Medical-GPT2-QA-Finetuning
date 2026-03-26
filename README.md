# SympGPT – Fine-Tuned GPT-2 for Medical Symptom Question Answering

This project fine-tunes **GPT-2 (DistilGPT2)** on a medical symptom dataset to generate answers for disease-related questions and performs extensive evaluation and representation analysis between the base and fine-tuned models.

The repository includes:
- model training pipeline
- evaluation metrics (BLEU, ROUGE, F1, EM)
- embedding similarity analysis
- layer-wise comparison between base and fine-tuned models

> ⚠️ **Note:** The original training datasets are not included in this repository.  
> Only an examples Q&A are provided in the code to illustrate the required data format.
---

# Model Overview

Base model:
```
distilgpt2
```

Fine-tuned model:
```
Sympgpt_model/
```

The model is trained in an **instruction → answer** format:
```
Question | Answer
```

---

# Dataset

Expected structure:

```json
[
  {
    "instruction": What signs and symptoms are present in Bruxism?,
    "output": Bruxism symptoms include: teeth grinding or clenching, teeth that are flattened, fractured, chipped or loose, jaw.
  }
]
```

The dataset is converted into a pandas DataFrame and deduplicated before training.

---

# Installation

Create environment:

```bash
conda create -n sympgpt python=3.10
conda activate sympgpt
```

Install dependencies:

```bash
pip install torch transformers datasets pandas tqdm wandb nltk rouge-score scikit-learn matplotlib seaborn scipy
```

---

# Training

The model is trained using:

- CrossEntropyLoss
- Adam optimizer
- teacher forcing (labels = input)

Training loop logs:
```
Weights & Biases
```

Initialize WandB:

```python
wandb.init(project="transformer-training")
```

Training parameters:

| Parameter | Value |
|---|---|
| Batch size | 6 |
| Epochs | 40 |
| Learning rate | 4e-4 |

---

# Inference

Example generation:

```python
input_str = "Which hormone abnormalities are characteristic to Pendred syndrome?"
```

The model generates responses using:

- top-k sampling
- top-p nucleus sampling
- temperature scaling

---

# Evaluation Metrics

The project evaluates generated answers using:

## Exact Match
Checks if prediction exactly equals ground truth.

## Token-level metrics
- Precision
- Recall
- F1 Score

## BLEU Scores
Calculated from 1-gram to 4-gram with smoothing.

## ROUGE Scores
Includes:

- ROUGE-1
- ROUGE-2
- ROUGE-3
- ROUGE-4
- ROUGE-L
- ROUGE-S (skip-grams)

---

# Semantic Similarity Evaluation

To compare predicted and reference answers:

- Cosine similarity
- Euclidean distance
- Manhattan distance
- Jaccard similarity

Embeddings are extracted from:

```
last hidden layer of GPT-2
```

---

# Base vs Fine-Tuned Model Analysis

The repository includes deep model comparison techniques.

## Layer-wise Hidden State Similarity

For each transformer layer:

```
cosine similarity(base_layer, finetuned_layer)
```

Visualized as:
```
heatmap
```

## Weight Difference Analysis

Frobenius norm is computed for each attention layer:

```
|| W_base - W_finetuned ||
```

This identifies which layers changed the most during fine-tuning.

## Attention Map Comparison

Attention matrices are extracted and visualized for both models to inspect how focus patterns change after fine-tuning.

---

# Advanced Representation Analysis

The project applies:

## Pearson Correlation
Measures linear similarity between embeddings.

## Spearman Correlation
Measures monotonic similarity between embeddings.

## KL-Divergence
Measures distribution shift between hidden representations.

## Wasserstein Distance
Measures transport cost between embedding distributions.

## Canonical Correlation Analysis (CCA)
Used to compare representation subspaces across transformer layers.

---

# Gradient Analysis

Layer-wise gradient norms are computed to identify:

- dominant layers during training
- potential vanishing or exploding gradients

This helps with diagnosing training instability.

---

# Model Saving

The trained model is saved as:

```
Sympgpt.pt
Sympgpt_model/
```

Reload example:

```python
model = GPT2LMHeadModel.from_pretrained('Sympgpt_model')
```

---

# Example Results

Example generated answer:

```
Question:
What signs and symptoms are present in Lung cancer?

Generated:
Persistent cough, chest pain, shortness of breath...
```

---

# Use Cases

This project demonstrates:

- domain adaptation of LLMs
- evaluation of generative models
- internal representation analysis of transformers
- comparison between base and fine-tuned models

---

# Requirements

- Python 3.10+
- CUDA recommended for training

---

## Author

- LinkedIn: www.linkedin.com/in/bence-kupecz-119701305
- GitHub: https://github.com/kupeczbence
