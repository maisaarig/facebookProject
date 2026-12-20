import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.link_prediction import LinkPrediction

import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")

def normalized_adjacency(G, nodes):
    index = {v: i for i, v in enumerate(nodes)}
    n = len(nodes)
    src = [index[u] for u, v in G.edges()]
    dst = [index[v] for u, v in G.edges()]
    rows = np.array(src + dst + list(range(n)))
    cols = np.array(dst + src + list(range(n)))
    degree = np.bincount(rows, minlength=n)
    values = 1.0 / np.sqrt(degree[rows] * degree[cols])
    A_hat = torch.sparse_coo_tensor(np.vstack([rows, cols]), values, (n, n), dtype=torch.float32)
    return A_hat.coalesce()

def node_features(G, nodes, attributes):
    blocks = []
    for attr in attributes:
        values = [G.nodes[v][attr] for v in nodes]
        categories = sorted(set(values) - {0})
        position = {c: j for j, c in enumerate(categories)}
        block = np.zeros((len(nodes), len(categories)), dtype=np.float32)
        for i, value in enumerate(values):
            if value != 0:
                block[i, position[value]] = 1.0
        blocks.append(block)
    return torch.tensor(np.hstack(blocks))

class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, A_hat, H):
        return torch.sparse.mm(A_hat, self.linear(H))

class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout=0.5):
        super().__init__()
        self.conv1 = GCNLayer(in_dim, hidden_dim)
        self.conv2 = GCNLayer(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, A_hat, X):
        H = F.relu(self.conv1(A_hat, X))
        H = F.dropout(H, p=self.dropout, training=self.training)
        return self.conv2(A_hat, H)

def train_node_classifier(A_hat, X, y, train_idx, num_classes, node_vectors=True,
                        hidden_dim=64, epochs=200, lr=0.01, weight_decay=0.0, seed=0):
    torch.manual_seed(seed)
    n = A_hat.shape[0]
    extra_parameters = []
    if node_vectors:
        E = nn.Parameter(torch.empty(n, hidden_dim))
        nn.init.xavier_uniform_(E)
        extra_parameters = [E]

    def inputs():
        if not node_vectors:
            return X
        return E if X is None else torch.cat([X, E], dim=1)

    model = GCN(inputs().shape[1], hidden_dim, num_classes)
    optimizer = torch.optim.Adam(list(model.parameters()) + extra_parameters,
                                lr=lr, weight_decay=weight_decay)
    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(A_hat, inputs())
        loss = F.cross_entropy(out[train_idx], y[train_idx])
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        return model(A_hat, inputs()).argmax(dim=1)

class GCNLinkPredictor(LinkPrediction):
    def __init__(self, graph, features=None, hidden_dim=64, epochs=200, lr=0.01, seed=0):
        super(GCNLinkPredictor, self).__init__(graph)
        self.features = features
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.lr = lr
        self.seed = seed

    def fit(self):
        torch.manual_seed(self.seed)
        nodes = list(self.graph)
        index = {v: i for i, v in enumerate(nodes)}
        A_hat = normalized_adjacency(self.graph, nodes)
        X = self.features if self.features is not None else torch.eye(len(nodes))

        edges = torch.tensor([[index[u], index[v]] for u, v in self.graph.edges()])
        model = GCN(X.shape[1], self.hidden_dim, self.hidden_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

        model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            Z = model(A_hat, X)
            negatives = torch.randint(0, len(nodes), edges.shape)   
            pos_score = (Z[edges[:, 0]] * Z[edges[:, 1]]).sum(dim=1)
            neg_score = (Z[negatives[:, 0]] * Z[negatives[:, 1]]).sum(dim=1)
            loss = (F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score))
                    + F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score)))
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            Z = model(A_hat, X)
            pairs = list(self.candidate_pairs())
            u = torch.tensor([index[a] for a, b in pairs])
            v = torch.tensor([index[b] for a, b in pairs])
            scores = (Z[u] * Z[v]).sum(dim=1).tolist()
        self.scores = dict(zip(pairs, scores))
        return self

    