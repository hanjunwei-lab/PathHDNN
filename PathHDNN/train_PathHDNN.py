from binn import BINN, Network
import pandas as pd;
from sklearn import preprocessing;
import numpy as np;
from typing import Union;
import torch;
from pytorch_lightning import Trainer
import torch.nn.functional as F
from sklearn.metrics import roc_curve,auc
import matplotlib.pyplot as plt
import joblib
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score


def fit_data_matrix_to_network_input(data_matrix: pd.DataFrame, features, feature_column="Protein") -> pd.DataFrame:
    nr_features_in_matrix = len(data_matrix.index)
    if len(features) > nr_features_in_matrix:
        features_df = pd.DataFrame(features, columns=[feature_column])
        data_matrix = data_matrix.merge(
            features_df, how='right', on=feature_column)
    if len(features) > 0:
        data_matrix.set_index(feature_column, inplace=True)
        data_matrix = data_matrix.loc[features]
    return data_matrix


def generate_data(data_matrix: pd.DataFrame, design_matrix: pd.DataFrame):
    GroupOneCols = design_matrix[design_matrix['group']
                                 == 0]['sample'].values
    GroupTwoCols = design_matrix[design_matrix['group']
                                 == 1]['sample'].values

    df1 = data_matrix[GroupOneCols].T
    df2 = data_matrix[GroupTwoCols].T
    y = np.array([0 for _ in GroupOneCols] + [1 for _ in GroupTwoCols])
    X = pd.concat([df1, df2]).fillna(0).to_numpy()

    return X, y

input_data = pd.read_csv("./data/SKCM110/pre-processing/brca_maf12.txt",sep="\t");
translation = pd.read_csv("./data/SKCM110/pre-processing/reactome_data12.txt",sep="\t");
pathways = pd.read_csv("./data/pathways.tsv", sep="\t");

network = Network(input_data=input_data,pathways=pathways,mapping=translation,input_data_column = "Protein",source_column = "child",target_column = "parent")

torch.manual_seed(666)
binn = BINN(network=network,n_layers=4,dropout=0.5,validate=True,residual=False,learning_rate=0.001)
design_matrix = pd.read_csv('./data/SKCM110/pre-processing/sample_data12.txt',sep="\t")
protein_matrix = fit_data_matrix_to_network_input(input_data, features=binn.features)
X, y = generate_data(protein_matrix, design_matrix=design_matrix)
dataset = torch.utils.data.TensorDataset(torch.tensor(X, dtype=torch.float64),torch.tensor(y, dtype=torch.float64))
torch.manual_seed(666)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=27, shuffle=True,drop_last=False,num_workers=0)

test_da1=pd.read_csv('./data/SKCM60/pre-processing/test_data_12.txt',sep="\t")
test_sam1=pd.read_csv('./data/SKCM60/pre-processing/sample_test_12.txt',sep="\t")
protein_matrix1 = fit_data_matrix_to_network_input(test_da1, features=binn.features)
test_input1, test_group1 = generate_data(protein_matrix1, design_matrix=test_sam1)
a1=tuple([tuple(e) for e in test_input1])




GroupOneCols = test_sam1[test_sam1['group']== 0]['sample'].values
GroupTwoCols = test_sam1[test_sam1['group']== 1]['sample'].values
a_60=GroupOneCols.tolist()+GroupTwoCols.tolist()



GroupOneCols = design_matrix[design_matrix['group']== 0]['sample'].values
GroupTwoCols = design_matrix[design_matrix['group']== 1]['sample'].values
a_110=GroupOneCols.tolist()+GroupTwoCols.tolist()

a=tuple([tuple(e) for e in X])
optimizers, schedulers = binn.configure_optimizers()
optimizer = optimizers[0]
scheduler = schedulers[0]["scheduler"]
num_epochs =10000
avg_loss_all = [];avg_auc_all = [];avg_auc_all1 = [];avg_auc_all2 = [];avg_auc_all3 = []
i=0
torch.manual_seed(666)

dataset = dataloader.dataset
train_indices, val_indices = train_test_split(
                range(len(dataset)),
                test_size=0.2,
                stratify=y,
                random_state=42,
)
train_set = Subset(dataset, train_indices)
val_set = Subset(dataset, val_indices)
train_loader = DataLoader(train_set, batch_size=dataloader.batch_size, shuffle=True)
val_loader = DataLoader(val_set, batch_size=dataloader.batch_size, shuffle=False)
best_val_loss = float("inf")
for epoch in range(num_epochs):
    i=i+1
    if (i%1000) ==0:
        print(i)
    binn.train() 
    total_loss = 0
    total_auc = 0
    train_targets, train_scores = [], []
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs = inputs.to(binn.device).type(torch.float32)
        targets = targets.to(binn.device).type(torch.LongTensor)
        optimizer.zero_grad()
        output = binn(inputs).to(binn.device)
        loss = F.cross_entropy(output, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * targets.size(0)
        train_targets.extend(targets.cpu().tolist())
        train_scores.extend(output.detach().softmax(dim=1)[:, 1].cpu().tolist())
        
    avg_loss = total_loss / len(train_set)
    avg_auc = roc_auc_score(train_targets, train_scores)
    binn.eval()
    total_val_loss = 0
    val_targets, val_scores = [], []

    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(binn.device, dtype=torch.float32)
            targets = targets.to(binn.device, dtype=torch.long)

            output = binn(inputs)
            loss = F.cross_entropy(output, targets)

            total_val_loss += loss.item() * targets.size(0)
            val_targets.extend(targets.cpu().tolist())
            val_scores.extend(output.softmax(dim=1)[:, 1].cpu().tolist())

    val_loss = total_val_loss / len(val_set)
    scheduler.step(val_loss)
    val_auc = roc_auc_score(val_targets, val_scores)
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        joblib.dump(binn, "./data/110_train_model.joblib")

binn = joblib.load("./data/110_train_model.joblib")
binn.eval()
@torch.no_grad()
def predict_proba(data):
    inputs = torch.as_tensor(data, dtype=torch.float32, device=binn.device)
    logits = binn(inputs)
    prob_1 = logits.softmax(dim=1)[:, 1:2]
    return torch.cat([logits, prob_1], dim=1).cpu().numpy()

b = predict_proba(X)
fpr,tpr,thersholds=roc_curve(y[train_indices], b[train_indices, 2])
roc_auc=auc(fpr,tpr)
avg_auc_all.append(roc_auc)
b = pd.DataFrame(b, index=a_110, columns=["0", "1", "prob_1"])

#    b.to_csv('./data/output_110.csv')

b1=predict_proba(test_input1)
fpr1,tpr1,thersholds1=roc_curve(test_group1, b1[:, 2])
roc_auc1=auc(fpr1,tpr1)
avg_auc_all1.append(roc_auc1)
b1=pd.DataFrame(b1, index=a_60, columns=["0", "1", "prob_1"])

#    b2.to_csv('./data/output_60.csv')

plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, lw=2, label='110_train (area = %0.3f)' % roc_auc, linestyle='-') 
plt.plot(fpr1, tpr1,lw=2, label='60_test (area = %0.3f)' % roc_auc1, linestyle='--')


plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([-0.02, 1.05])
plt.ylim([-0.02, 1.05])
plt.xlabel('1 - Specificity')
plt.ylabel('Sensitivity')
plt.title('ROC')
plt.legend(loc="lower right")
plt.savefig("./data/110_train.pdf")




new_list = [x for x in [avg_auc_all, avg_auc_all1]]
np.savetxt("./data/performance_110.txt",new_list,delimiter='\t')
