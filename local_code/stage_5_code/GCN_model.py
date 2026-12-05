import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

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
                 lr=0.01, weight_decay=5e-4, epochs=400):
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

    def fit(self, X, adj, y, idx_train, idx_val, patience=100, min_delta=1e-5, verbose=False):
        opt = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.wd)
        best_val, best_state, wait = float('inf'), None, 0

        for ep in range(self.epochs):
            self.train()
            opt.zero_grad()
            out, _ = self(X, adj)
            loss = F.cross_entropy(out[idx_train], y[idx_train])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=10.0)
            opt.step()

            self.eval()
            with torch.no_grad():
                out, _ = self(X, adj)
                val_loss = F.cross_entropy(out[idx_val], y[idx_val]).item()
                pred = out.argmax(1)
                self.history['train_loss'].append(loss.item())
                self.history['val_loss'].append(val_loss)
                self.history['train_acc'].append((pred[idx_train] == y[idx_train]).float().mean().item())
                self.history['val_acc'].append((pred[idx_val] == y[idx_val]).float().mean().item())

            # smoothed val loss for early stopping (5-epoch window)
            window = self.history['val_loss'][-5:]
            smooth = float(np.mean(window)) if len(window) >= 5 else val_loss

            if smooth < best_val - min_delta:
                best_val = smooth
                best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    if verbose:
                        print(f"early stop @ ep {ep}, best val={best_val:.4f}")
                    break

        if best_state is not None:
            self.load_state_dict(best_state)
        return best_val

    def predict(self, X, adj):
        self.eval()
        with torch.no_grad():
            return self(X, adj)[0].argmax(1)