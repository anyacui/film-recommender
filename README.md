
# Film Recommender System

A Neural Collaborative Filtering (NCF) recommender system trained on the
MovieLens 1M dataset. The model learns dense latent representations of users
and films from historical rating interactions and predicts ratings for unseen
user-film pairs.

| Metric    | Value  |
|-----------|--------|
| Test RMSE | 0.8879 |
| Val RMSE  | 0.8859 |
| Epochs    | 19     |

---

## Overview

Collaborative filtering operates on the principle that users who have agreed
historically tend to agree on future items. Rather than relying on explicit
film metadata, this model learns user and film representations implicitly
from rating patterns alone.

The architecture extends classical matrix factorisation by replacing the
dot-product similarity function with a Multi-Layer Perceptron, allowing the
model to capture non-linear user-item interactions that a linear inner product
cannot represent, at the cost of increased model complexity and computational
overhead.

A known limitation of purely collaborative approaches is cold start, where users
or films absent from the training data retain randomly initialised embeddings
and cannot be meaningfully represented by the model.

---

## Architecture

User and film IDs are mapped to dense embedding vectors of dimension 128 via
learnable lookup tables, updated end-to-end during training alongside the MLP
weights. These vectors are concatenated into a 256-dimensional input and passed
through two fully-connected layers with ReLU activations and dropout
regularisation, before a final linear layer outputs a single predicted rating.
```
User ID  →  Embedding(6040, 128)  ─┐
                                    ├─ Concat(256) → Linear(256→64) → ReLU → Dropout(0.2)
Film ID  →  Embedding(3706, 128)  ─┘               → Linear(64→32)  → ReLU → Dropout(0.2)
                                                   → Linear(32→1)
                                                   → Predicted Rating
```

| Component      | Detail                  |
|----------------|-------------------------|
| Embedding dim  | 128                     |
| Input to MLP   | 256 (128 + 128)         |
| Hidden layers  | 64 → 32                 |
| Activation     | ReLU                    |
| Dropout        | 0.2                     |
| Loss           | Mean Squared Error      |
| Optimiser      | Adam (lr=1e-3, wd=1e-5) |
| Batch size     | 1024                    |

---

## Dataset

[MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) — 1,000,209
ratings from 6,040 users across 3,706 films. The user-item interaction matrix
is 95.5% sparse, meaning the model learns to predict ratings across an
overwhelmingly unobserved space from the 4.5% of interactions it has seen.

| Split | Ratings |
|-------|---------|
| Train | 800,167 |
| Val   | 100,021 |
| Test  | 100,021 |

---

## Results

Hyperparameters were selected via systematic search across embedding dimension
(32, 64, 128) and dropout rate (0.1, 0.2, 0.3), evaluated on the validation
set. The optimal epoch count of 19 was identified from the validation loss
curve. Results below are from the seeded production run (`torch.manual_seed(42)`)
and are fully reproducible.

| Configuration            | Val RMSE |
|--------------------------|----------|
| embedding_dim=32,  dropout=0.2 | 0.8995 |
| embedding_dim=64,  dropout=0.2 | 0.8867 |
| embedding_dim=128, dropout=0.1 | 0.8900 |
| embedding_dim=128, dropout=0.2 | 0.8859 |
| embedding_dim=128, dropout=0.3 | 0.8861 |

**Final test RMSE: 0.8879** evaluated once on the held-out test set using
the optimal configuration.

RMSE is reported in rating units (1–5 stars). A test RMSE of 0.8879 indicates
predictions are on average less than one star from the actual rating.

---

## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/[your-username]/film-recommender
cd film-recommender
```

**2. Set up environment**
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**3. Download the data**

Download [MovieLens 1M](https://files.grouplens.org/datasets/movielens/ml-1m.zip),
unzip, and place `ratings.dat` in the `data/` directory.

**4. Train**
```bash
python main.py
```

The best model checkpoint is saved to `ncf_model.pt` based on validation RMSE.

---

## Known Limitations

**Random split.** The train/val/test split is performed randomly across all
ratings without stratification by user. Users with few ratings risk having no
training observations, leaving their embeddings randomly initialised. Partitioning within each user's ratings would
guarantee all evaluated users were seen during training.

**Cold start.** The model has no mechanism to represent users or films absent
from training data. Embeddings for unseen entities are never updated from random
initialisation, producing unreliable predictions.

---

## Planned Extensions

**User-stratified train/val/test split.** Partition ratings within each user
to guarantee all validation and test users appeared during training, producing
a more rigorous evaluation.

**Content-aware hybrid model.** Initialise item embeddings from BERT encodings 
of film plot summaries rather than random noise, providing new films with a meaningful representation before any user has rated them. 
Directly addresses the cold start problem for unseen items.

**Interactive demo.** Streamlit application allowing a user ID to be entered
and returning ranked film recommendations based on predicted ratings.



