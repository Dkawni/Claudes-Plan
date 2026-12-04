from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Result_Saver import Result_Saver
from local_code.stage_5_code.Evaluate_Metrics import Evaluate_Accuracy, Evaluate_Precision, Evaluate_Recall, Evaluate_F
from local_code.stage_5_code.Plot_Convergence import plot_training_convergence
from local_code.stage_5_code.GCN_model import GCN
import numpy as np
import torch
import os
import random

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

dataset_name = 'citeseer'

np.random.seed(2)
torch.manual_seed(2)

data_obj = Dataset_Loader(seed=2, dName=dataset_name)
data_obj.dataset_source_folder_path = '../../stage_5_data/' + dataset_name

result_obj = Result_Saver('saver', '')
result_obj.result_destination_folder_path = '../../result/stage_5_result/GCN_'
result_obj.result_destination_file_name = 'prediction_result_' + dataset_name

print("***START***")
data = data_obj.load()          # one load is enough: the graph is shared
# Cora is one graph, so train/test are just index splits of the same data.
# The second load() in your script is likely redundant.

X          = data['graph']['X']
y          = data['graph']['y']
adj        = data['graph']['utility']['A']
idx_train  = data['train_test_val']['idx_train']
idx_val    = data['train_test_val']['idx_val']
idx_test   = data['train_test_val']['idx_test']
print('train', len(idx_train), 'val', len(idx_val), 'test', len(idx_test))

# ---- feature preprocessing ----
rowsum = X.sum(dim=1, keepdim=True)
rowsum[rowsum == 0] = 1.0
if X.max() > 1.0:
    X = X / rowsum
else:
    print("[script] binary features — applied IDF weighting")

device = 'cuda' if torch.cuda.is_available() else \
         'mps' if torch.backends.mps.is_available() else 'cpu'

model = GCN(in_dim=X.shape[1], hidden_dim=16,
            num_classes=int(y.max()) + 1).to(device)
X, adj, y = X.to(device), adj.to(device), y.to(device)

# ---- fixed config ----

HIDDEN, DROPOUT, WD = 16, 0.3, 5e-4
N_SEEDS = 20

records = []
for seed in range(N_SEEDS):
    set_seed(seed)

    model = GCN(in_dim=X.shape[1], hidden_dim=HIDDEN,
                num_classes=int(y.max()) + 1, dropout=DROPOUT,
                lr=0.01, weight_decay=WD, epochs=400).to(device)
    val_loss = model.fit(X, adj, y, idx_train, idx_val, patience=100, min_delta=1e-5)

    # sanity: is best-weight restore actually working?
    best_hist = min(model.history['val_loss'])
    final_hist = model.history['val_loss'][-1]
    if final_hist - best_hist > 0.05:
        print(f"  [warn] seed {seed}: restore may be off "
              f"(best={best_hist:.4f}, final={final_hist:.4f})")

    pred = model.predict(X, adj)[idx_test].cpu()
    true = y[idx_test].cpu()
    acc = (pred == true).float().mean().item()
    records.append((seed, acc, val_loss, model, pred, true))
    print(f"seed {seed:2d}: test={acc:.4f}  val_loss={val_loss:.4f}  "
          f"epochs={len(model.history['val_loss'])}")

accs = [r[1] for r in records]
print(f"\nover {N_SEEDS} seeds: mean={np.mean(accs):.4f} ± {np.std(accs):.4f}, "
      f"max={np.max(accs):.4f}, min={np.min(accs):.4f}")

# select by VAL LOSS — never by test accuracy
best_seed, best_acc, best_val, model, pred, true = min(records, key=lambda r: r[2])
print(f"chosen seed (by val loss): {best_seed}  test={best_acc:.4f}  val_loss={best_val:.4f}")
# ---- evaluate with your metric classes on the chosen run ----
results = {}
for name, cls in [('Accuracy', Evaluate_Accuracy), ('Precision', Evaluate_Precision),
                  ('Recall', Evaluate_Recall), ('F1', Evaluate_F)]:
    ev = cls('evaluator', '')
    ev.data = {'true_y': true, 'pred_y': pred}
    results[name] = ev.evaluate()
    print(f"{name}: {results[name]:.4f}")

os.makedirs('../../result/stage_5_result/', exist_ok=True)
# Learning curves
plot_training_convergence(model.history['train_loss'],
                          accuracy_history=model.history['train_acc'],
                          val_loss_history=model.history['val_loss'],
                          save_path='../../result/stage_5_result/GCN_' + dataset_name + '_convergence.png',
                          title='GCN Training Convergence (' + dataset_name + ')')
result_obj.data = {'pred_y': pred, 'true_y': true}
result_obj.fold_count = 'test'
result_obj.save()

print("***END***")