from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader
from local_code.stage_5_code.Result_Saver import Result_Saver
from local_code.stage_5_code.Evaluate_Metrics import Evaluate_Accuracy, Evaluate_Precision, Evaluate_Recall, Evaluate_F
from local_code.stage_5_code.Plot_Convergence import plot_training_convergence
from local_code.stage_5_code.Setting_TrainingTest import Setting_TrainingTest
#import GCN
import numpy as np
import torch

test_data_obj = Dataset_Loader('test', '')
test_data_obj.dataset_source_folder_path = '../../data/stage_5_data/cora'
test_data_obj.dataset_name = 'cora-small'

train_data_obj = Dataset_Loader('train', '')
train_data_obj.dataset_source_folder_path = '../../data/stage_5_data/citeseer'
train_data_obj.dataset_name = 'citeseer'

result_obj = Result_Saver('saver', '')
result_obj.result_destination_folder_path = '../../result/stage_5_result/GCN_'
result_obj.result_destination_file_name = 'prediction_result'

print("***START***")
train_data = train_data_obj.load()
test_data = test_data_obj.load()