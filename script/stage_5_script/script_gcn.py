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


dataset_name = 'pubmed'      # 'cora' / 'citeseer' / 'pubmed'
split_mode = 'random'          # 'readme' (balanced, ReadMe) or 'random' (GCN paper, splits)

# hyper-parameters from the GCN paper (p.6 Sec 5.2, p.7 Sec 6.1)
HIDDEN, DROPOUT, LR, WD, EPOCHS = 16, 0.5, 0.01, 5e-4, 200
N_RUNS = 10                    # paper: mean over 10 random splits

device = 'cuda' if torch.cuda.is_available() else 'cpu'
tag = dataset_name + '_' + split_mode
os.makedirs('../../result/stage_5_result/', exist_ok=True)

print("***START " + tag + "***")
all_scores = {'Accuracy': [], 'Precision': [], 'Recall': [], 'F1': []}
for run in range(N_RUNS):
    set_seed(run)

    # a new random split for every run (loader seed = run)
    data_obj = Dataset_Loader(seed=run, dName=dataset_name)
    data_obj.dataset_source_folder_path = '../../stage_5_data/' + dataset_name
    data_obj.split_mode = split_mode
    data = data_obj.load()

    X          = data['graph']['X']
    y          = data['graph']['y']
    adj        = data['graph']['utility']['A']
    idx_train  = data['train_test_val']['idx_train']
    idx_val    = data['train_test_val']['idx_val']
    idx_test   = data['train_test_val']['idx_test']
    if run == 0:
        print('train', len(idx_train), 'val', len(idx_val), 'test', len(idx_test))

    # row-normalize input features (GCN paper p.6 Sec 5.2)
    X = X / X.sum(1, keepdim=True).clamp(min=1e-12)

    X, adj, y = X.to(device), adj.to(device), y.to(device)
    model = GCN(in_dim=X.shape[1], hidden_dim=HIDDEN,
                num_classes=int(y.max()) + 1, dropout=DROPOUT,
                lr=LR, weight_decay=WD, epochs=EPOCHS).to(device)
    model.fit(X, adj, y, idx_train, idx_val)

    pred = model.predict(X, adj)[idx_test].cpu()
    true = y[idx_test].cpu()
    scores = {}
    for name, cls in [('Accuracy', Evaluate_Accuracy), ('Precision', Evaluate_Precision),
                      ('Recall', Evaluate_Recall), ('F1', Evaluate_F)]:
        ev = cls('evaluator', '')
        ev.data = {'true_y': true, 'pred_y': pred}
        scores[name] = ev.evaluate()
        all_scores[name].append(scores[name])
    print(f"run {run}: " + "  ".join(f"{k} {v:.4f}" for k, v in scores.items())
)

    if run == 0:   # learning curve + saved predictions of the first run
        plot_training_convergence(model.history['train_loss'],
                                  accuracy_history=model.history['train_acc'],
                                  val_loss_history=model.history['val_loss'],
                                  save_path='../../result/stage_5_result/GCN_' + tag + '_convergence.png',
                                  title='GCN Training Convergence (' + dataset_name + ', ' + split_mode + ' split)')
        result_obj = Result_Saver('saver', '')
        result_obj.result_destination_folder_path = '../../result/stage_5_result/GCN_'
        result_obj.result_destination_file_name = 'prediction_result_' + tag
        result_obj.data = {'pred_y': pred, 'true_y': true}
        result_obj.fold_count = 'test'
        result_obj.save()

print(f"\n{tag}: mean ± std over {N_RUNS} random splits")
for name, vals in all_scores.items():
    print(f"{name}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
print("***END " + tag + "***")
