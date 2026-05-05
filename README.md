# Deeplearning_AmazonBooks

Amazon Books recommendation system using LightGCN and PyTorch Geometric.

## Overview

This project implements a **LightGCN** (Light Graph Convolutional Network) based collaborative filtering model to recommend books to users using the [AmazonBook](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.AmazonBook.html) dataset from PyTorch Geometric.

### Key features

- Loads the AmazonBook dataset via `torch_geometric.datasets.AmazonBook`
- Trains a LightGCN model with Bayesian Personalized Ranking (BPR) loss
- Evaluates the model using Recall@10 on a held-out validation set
- Provides a `recommend(user_id, k)` function for top-k book recommendations

## Requirements

- Python 3.8+
- PyTorch 2.0+
- PyTorch Geometric 2.3+

Install dependencies:

```bash
pip install -r requirements.txt
```

> **Note:** Depending on your CUDA version, you may need to install PyTorch and PyTorch Geometric manually. See the [PyTorch Geometric installation guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) for details.

## Usage

```bash
python main.py
```

The script will:
1. Download the AmazonBook dataset (first run only)
2. Train the LightGCN model for 20 epochs
3. Print per-epoch loss, positive/negative scores, and Recall@10
4. Print a sample top-5 recommendation for user 0

### Example output

```
Epoch 1, Loss: 0.6931, PosScore: 0.0012, NegScore: -0.0005, Recall@10: 0.0100
...
Epoch 20, Loss: 0.4823, PosScore: 0.3541, NegScore: -0.1872, Recall@10: 0.0840
Recommendations for user 0: [142  87 203  11 456]
```

## Model Architecture

The **LightGCN** model consists of:
- User and item embedding layers (64-dimensional by default)
- 2 LightGCN convolutional layers (`LGConv`)
- Final embeddings are the mean of all layer outputs (including the initial embedding)

Training uses **BPR loss** with the Adam optimizer (lr=0.005, weight_decay=1e-6).
