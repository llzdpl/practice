import torch

from torch import no_grad, nn
from torch.nn import Linear, Sigmoid, Sequential
from torch.optim import SGD
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F
import torch as th

from sklearn.datasets import make_classification, make_circles

batch_size = 1000
torch.manual_seed(1024)

X, y = make_circles(n_samples=1000, noise=0.1, factor=0.5, random_state=42)
X = (X - X.mean(axis=0)) / X.std(axis=0)
X,y = th.tensor(X,dtype = th.float32), th.tensor(y,dtype=th.int64)

#分别创建张量：X =th.tensor(X,dtype=float32)
#           y = th.tensor(y,dtype=th.int64
dataset = TensorDataset(X,y.unsqueeze(1))
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
n_hidden=100 #得到统一规律，网络参数数量扩大
activation=Sigmoid()
model = Sequential(
    Linear(2, n_hidden),
    activation,
    Linear(n_hidden, n_hidden),
    activation,
    Linear(n_hidden, n_hidden),
    activation,
    Linear(n_hidden, n_hidden),
    activation,
    Linear(n_hidden, 2),
)
#定义一个多层感知机模型 (2分类问题)
optimizer = SGD(model.parameters(), lr=0.1)  #随机梯度优化器，步长为0.1
for p in model.parameters():
    if p.ndim == 2:
        nn.init.normal_(p)

#对2维参数进行正态分布初始化操作
model.train()
max_epochs = 10
print_interval = max_epochs // 10
#训练模式跟训练参数 10轮 打印间隔为10
gui = {}
for epoch in range(max_epochs):
    for i, (X_batch, y_batch) in enumerate(dataloader):
        y_hat = model(X_batch)
        loss = F.cross_entropy(y_hat, y_batch.squeeze(),reduction='mean')
        model.zero_grad()
        loss.backward()
        optimizer.step()
        with th.no_grad():
            for j,param in enumerate(model.parameters()):
                if param.grad is not None:
                    gui[j] = gui.get(j,[])+[
                        param.grad.std().item() / param.std().item()
                    ]
                else:
                    raise ValueError(f"param.grad is None at {j}")
    if (epoch + 1) % print_interval == 0:
        print(f"Epoch {epoch+1}/{max_epochs}, loss: {loss.item()*1e2:.4f}")