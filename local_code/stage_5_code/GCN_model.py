import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

class GraphConvolution(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adj):
        return torch.sparse.mm(adj, x @ self.weight) + self.bias

class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes, dropout=0.5,
                 lr=0.01, weight_decay=5e-4, epochs=200):
        super().__init__()
        self.gc1 = GraphConvolution(in_dim, hidden_dim)
        self.gc2 = GraphConvolution(hidden_dim, num_classes)
        self.dropout, self.lr, self.wd, self.epochs = dropout, lr, weight_decay, epochs
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}


    def forward(self, x, adj):
        x = F.dropout(x, self.dropout, training=self.training)
        h = F.relu(self.gc1(x, adj))
        out = self.gc2(F.dropout(h, self.dropout, training=self.training), adj)
        return out, h

    def fit(self, X, adj, y, idx_train, idx_val):
        opt = torch.optim.Adam([
            {'params': self.gc1.parameters(), 'weight_decay': self.wd},
            {'params': self.gc2.parameters(), 'weight_decay': 0.0},
        ], lr=self.lr)
        best_val_loss, best_state = float('inf'), None  # NEW
        for ep in range(self.epochs):
            self.train()
            opt.zero_grad()
            out, _ = self(X, adj)
            loss = F.cross_entropy(out[idx_train], y[idx_train])
            loss.backward()
            opt.step()

            self.eval()
            with torch.no_grad():
                out, _ = self(X, adj)
                pred = out.argmax(1)
                self.history['train_loss'].append(loss.item())
                self.history['val_loss'].append(F.cross_entropy(out[idx_val], y[idx_val]).item())
                self.history['train_acc'].append((pred[idx_train] == y[idx_train]).float().mean().item())
                self.history['val_acc'].append((pred[idx_val] == y[idx_val]).float().mean().item())
            if self.history['val_loss'][-1] < best_val_loss:
                best_val_loss = self.history['val_loss'][-1]
                best_state = copy.deepcopy(self.state_dict())
            if ep % 20 == 0:
                print(f"Epoch {ep:3d} | loss {loss.item():.4f} | val acc {self.history['val_acc'][-1]:.3f}")
        self.load_state_dict(best_state)


    def predict(self, X, adj):
        self.eval()
        with torch.no_grad():
            return self(X, adj)[0].argmax(1)