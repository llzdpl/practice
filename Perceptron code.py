#实现 MLP各组件，如线性层，激活函数，Sequential等
import matplotlib.pyplot as plt
import torch
from sklearn.datasets import make_circles
from torch.utils.data import TensorDataset,DataLoader


class Linear:
    def __init__(self,in_features,out_features,bias=True):
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.weight = torch.randn(in_features,out_features)
        self.bias = torch.randn(out_features) if bias else None

    def __call__(self,x):
        self.out = x @ self.weight
        if self.bias is not None:
            self.out += self.bias
        return self.out

    def parameters(self):
        if self.bias is not None:
            return [self.weight,self.bias]
        else:
            return [self.weight]

    def zero_grad(self):
        for param in self.parameters():
            param.grad = None


class Sigmoid:
    def __call__(self,x):
        self.out = 1 / (1 + torch.exp(-x))
        return self.out

    def parameters(self):
        return []
    def zero_grad(self):
        pass

class Sequential:
    def __init__(self,*modules):
        self.modules = modules

    def __call__(self,x):
        for module in self.modules:
            x = module(x)
        self.out = x
        return self.out

    def parameters(self):
        return [param for module in self.modules for param in module.parameters()]

    def zero_grad(self):
        for module in self.modules:
            module.zero_grad()

def cross_entropy(y_pred,y_true):
    #模拟torch.nn.functional.cross_entropy
    y_pred = torch.exp(y_pred)/torch.sum(torch.exp(y_pred),dim = 1,keepdim = True)
    y_one_hot = torch.zeros_like(y_pred)
    y_one_hot.scatter_(1,y_true.long(),1)
    #NLLoss
    return -torch.sum(y_one_hot * torch.log(y_pred))
def  accuracy(y_pred,y_true):
    y_pred= torch.argmax(y_pred,dim = 1, keepdim = True)
    return torch.sum(y_pred == y_true).item()/len(y_true)

X,y = make_circles(n_samples = 1000,noise = 0.1,factor=0.5,random_state= 42)
#可视化数据
plt.scatter(X[:,0],X[:,1],c=y,cmap=plt.cm.RdYlBu)
plt.show()