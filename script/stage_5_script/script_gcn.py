from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Result_Saver import Result_Saver
from local_code.stage_5_code.Evaluate_Metrics import Evaluate_Accuracy, Evaluate_Precision, Evaluate_Recall, Evaluate_F
from local_code.stage_5_code.Plot_Convergence import plot_training_convergence
from local_code.stage_5_code.GCN_model import GCN
import numpy as np
import torch
import os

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

# Adjust these keys to whatever your loader returns:
X          = data['graph']['X']
y          = data['graph']['y']
adj        = data['graph']['utility']['A']
idx_train  = data['train_test_val']['idx_train']
idx_val    = data['train_test_val']['idx_val']
idx_test   = data['train_test_val']['idx_test']
print('train', len(idx_train), 'val', len(idx_val), 'test', len(idx_test))

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = GCN(in_dim=X.shape[1], hidden_dim=16,
            num_classes=int(y.max()) + 1).to(device)
X, adj, y = X.to(device), adj.to(device), y.to(device)

# Train
model.fit(X, adj, y, idx_train, idx_val)

# Test
pred = model.predict(X, adj)[idx_test].cpu()
true = y[idx_test].cpu()

# Evaluate with your metric classes
results = {}
for name, cls in [('Accuracy', Evaluate_Accuracy), ('Precision', Evaluate_Precision),
                  ('Recall', Evaluate_Recall), ('F1', Evaluate_F)]:
    ev = cls('evaluator', '')
    ev.data = {'true_y': true, 'pred_y': pred}
    results[name] = ev.evaluate()
    print(f"{name}: {results[name]:.4f}")

# Learning curves
plot_training_convergence(model.history['train_loss'],
                          accuracy_history=model.history['train_acc'],
                          val_loss_history=model.history['val_loss'],
                          save_path='../../result/stage_5_result/GCN_' + dataset_name + '_convergence.png',
                          title='GCN Training Convergence (' + dataset_name + ')')

# Save predictions
os.makedirs('../../result/stage_5_result/', exist_ok=True)
result_obj.data = {'pred_y': pred, 'true_y': true}
result_obj.fold_count = 'test'
result_obj.save()

print("***END***")

