import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch_geometric.datasets import AmazonBook
from torch_geometric.nn import LGConv
from torch_geometric.utils import structured_negative_sampling

# ======================
# 1. Dataset loading
# ======================
torch.autograd.set_detect_anomaly(True)

dataset = AmazonBook(root="data/AmazonBook")
data = dataset[0]

full_edge_index = data["user", "rates", "book"].edge_index

max_edges = 100000  # try: 10k, 50k, 100k
edge_index = full_edge_index[:, :max_edges]

num_users = data["user"].num_nodes
num_books = data["book"].num_nodes

perm = torch.randperm(edge_index.size(1))
train_size = int(edge_index.size(1) * 0.9)
train_edge_index = edge_index[:, perm[:train_size]]
valid_edge_index = edge_index[:, perm[train_size:]]

# user + book shared index space
train_edge_index = train_edge_index.clone()
train_edge_index[1] += num_users
valid_edge_index = valid_edge_index.clone()
valid_edge_index[1] += num_users

# ======================
# 2. Model
# ======================

class LightGCN(nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=64, num_layers=2):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.user_emb = nn.Embedding(num_users, embedding_dim)
        self.item_emb = nn.Embedding(num_items, embedding_dim)
        self.convs = nn.ModuleList([
            LGConv() for _ in range(num_layers)
        ])
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

    def forward(self, edge_index):
        x = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        all_embeddings = [x]
        for conv in self.convs:
            x = conv(x, edge_index)
            all_embeddings.append(x)
        out = torch.stack(all_embeddings, dim=0).mean(dim=0)
        user_emb, item_emb = torch.split(
            out, [self.num_users, self.num_items]
        )
        return user_emb, item_emb

# ======================
# 3. Loss
# ======================

def bpr_loss(user_emb, pos_emb, neg_emb):
    pos_scores = (user_emb * pos_emb).sum(dim=1)
    neg_scores = (user_emb * neg_emb).sum(dim=1)
    return F.softplus(neg_scores - pos_scores).mean()

# ======================
# 4. Setup
# ======================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LightGCN(num_users, num_books).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-6)

train_edge_index = train_edge_index.to(device)
valid_edge_index = valid_edge_index.to(device)

positive_items_by_user = {}
for user_id, item_id in zip(train_edge_index[0].tolist(), (train_edge_index[1] - num_users).tolist()):
    positive_items_by_user.setdefault(user_id, set()).add(item_id)

all_positives_by_user = {}
for user_id, item_id in zip(full_edge_index[0].tolist(), full_edge_index[1].tolist()):
    all_positives_by_user.setdefault(user_id, set()).add(item_id)

# ======================
# 5. Train loop
# ======================

def sample(batch_size):
    # select random edges
    idx = torch.randint(0, train_edge_index.size(1), (batch_size,), device=train_edge_index.device)
    users = train_edge_index[0, idx]
    pos_items = train_edge_index[1, idx] - num_users

    # choose a negative sample that is not actually positive for the given user
    neg_items = []
    for user_id in users.tolist():
        user_positives = positive_items_by_user.get(user_id, set())
        neg_item = torch.randint(0, num_books, (1,), device=train_edge_index.device).item()
        while neg_item in user_positives:
            neg_item = torch.randint(0, num_books, (1,), device=train_edge_index.device).item()
        neg_items.append(neg_item)
    neg_items = torch.tensor(neg_items, device=train_edge_index.device)
    return users, pos_items, neg_items


def evaluate_recall_at_k(k=10, num_negatives=99, max_examples=1000):
    """Evaluate Recall@k on the validation set.

    For each validation (user, item) pair, sample ``num_negatives`` random
    negative items that the user has not interacted with, then check whether
    the true positive item appears in the top-k scored candidates.

    Args:
        k (int): Cut-off rank for Recall@k.
        num_negatives (int): Number of negative items to include per evaluation.
        max_examples (int): Maximum number of validation pairs to evaluate.

    Returns:
        float: Recall@k averaged over evaluated examples.
    """
    model.eval()
    hits = 0
    total = 0
    with torch.no_grad():
        user_emb, item_emb = model(train_edge_index)
        valid_users = valid_edge_index[0]
        valid_items = valid_edge_index[1] - num_users
        for user_id, pos_item in zip(valid_users.tolist()[:max_examples], valid_items.tolist()[:max_examples]):
            candidates = [pos_item]
            user_seen = all_positives_by_user.get(user_id, set())
            while len(candidates) < num_negatives + 1:
                neg_item = torch.randint(0, num_books, (1,), device=train_edge_index.device).item()
                if neg_item not in user_seen and neg_item not in candidates:
                    candidates.append(neg_item)
            candidate_tensor = torch.tensor(candidates, device=train_edge_index.device)
            scores = torch.matmul(user_emb[user_id], item_emb[candidate_tensor].T)
            top_k = torch.topk(scores, k=min(k, scores.numel())).indices
            if 0 in top_k:
                hits += 1
            total += 1
    return hits / max(total, 1)


def train():
    model.train()
    total_loss = 0.0
    total_pos_score = 0.0
    total_neg_score = 0.0
    steps_per_epoch = 50
    for _ in range(steps_per_epoch):
        optimizer.zero_grad()
        user_emb, item_emb = model(train_edge_index)
        users, pos_items, neg_items = sample(batch_size=1024)
        u_emb = user_emb[users]
        pos_emb = item_emb[pos_items]
        neg_emb = item_emb[neg_items]
        loss = bpr_loss(u_emb, pos_emb, neg_emb)
        pos_scores = (u_emb * pos_emb).sum(dim=1).mean().item()
        neg_scores = (u_emb * neg_emb).sum(dim=1).mean().item()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_pos_score += pos_scores
        total_neg_score += neg_scores
    return (
        total_loss / steps_per_epoch,
        total_pos_score / steps_per_epoch,
        total_neg_score / steps_per_epoch,
    )

# ======================
# 6. Training
# ======================

for epoch in range(1, 21):
    loss, pos_score, neg_score = train()
    recall_at_10 = evaluate_recall_at_k(k=10)
    print(
        f"Epoch {epoch}, Loss: {loss:.4f}, PosScore: {pos_score:.4f}, "
        f"NegScore: {neg_score:.4f}, Recall@10: {recall_at_10:.4f}"
    )

# ======================
# 7. Recommendation function
# ======================

def recommend(user_id, k=10):
    """Return the top-k recommended book indices for a given user.

    Args:
        user_id (int): Index of the user (0-based, matching the dataset's user node IDs).
        k (int): Number of top recommendations to return.

    Returns:
        numpy.ndarray: Array of ``k`` raw book item indices (0-based) with the
            highest predicted interaction scores, in descending order.
    """
    model.eval()
    with torch.no_grad():
        user_emb, item_emb = model(train_edge_index)
        scores = torch.matmul(user_emb[user_id], item_emb.T)
        top_k = torch.topk(scores, k=k).indices
    return top_k.cpu().numpy()

# ======================
# 8. Test
# ======================

print("Recommendations for user 0:", recommend(user_id=0, k=5))
