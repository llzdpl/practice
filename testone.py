import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear,Sigmoid,Tanh,Sequential   #按照连接层，Sigmoid激活，Tanh双曲正切函数
from torch.optim.sgd import SGD
from torch.utils.data import TensorDataset,DataLoader





import numpy as np
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler

import math
import matplotlib.pyplot as plt


np.random.seed(1024)   #确保随机操作的可重复性
X,y = make_moons(n_samples=1000, noise=0.1)
scalar = StandardScaler()
X = scalar.fit_transform(X)
# 打印数据信息
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")
print(f"X mean: {X.mean():.4f}")
print(f"X variance: {X.var():.4f}")

# 可选：可视化数据
plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.RdYlBu)
plt.title("Moons Dataset")
plt.show()



