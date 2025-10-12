import torch
import torch.nn as nn
from sklearn.datasets import make_circles
from torch.utils.data import TensorDataset, DataLoader


def accuracy(y_pred, y_true):
    # 确保在正确的维度上计算 argmax
    if y_pred.dim() == 1:
        y_pred_class = y_pred  # 如果已经是1维，直接使用
    else:
        y_pred_class = torch.argmax(y_pred, dim=1)  # 对于2维张量

    # 确保 y_true 是正确形状
    if y_true.dim() > 1:
        y_true = y_true.squeeze()

    return (y_pred_class == y_true).float().mean()


if __name__ == "__main__":
    #生成训练数据
    X,y = make_circles(n_samples=1000, noise=0.1 , factor=0.5,random_state = 42)
    X = (X-X.mean(axis=0))/X.std(axis=0)
    X,y = (
        torch.tensor(X,dtype=torch.float32),
        torch.tensor(y,dtype=torch.long)
    )

    #定义多层感知机
    model = nn.Sequential(
        nn.Linear(2,4),
        nn.Sigmoid(),
        nn.Linear (4,8),
        nn.Sigmoid(),
        nn.Linear(8,4),
        nn.Sigmoid(),
        nn.Linear(4,2),
    )
    for param in model.parameters():
        param.requires_grad = True


    max_epochs = 1000
    batch_size = 100
    learning_rate = 0.1
    print_interval = 100
    dataset = TensorDataset(X,y)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(max_epochs):
        loss_avg = 0.0
        for batch_idx,(X_batch,y_batch) in enumerate(dataloader):
            y_pred = model(X_batch)
            loss = nn.functional.cross_entropy(y_pred, y_batch)

            loss_avg += loss.item()
            model.zero_grad()
            loss.backward()
            for param in model.parameters():
                param.data -=learning_rate*param.grad
        if epoch % print_interval == 0:
            with torch.no_grad():
                loss_avg /= len(dataloader)
                acc = accuracy(model(X), y)
                print(f"Epoch{epoch},Loss:{loss_avg*1e3:.2f},Acc:{acc*1e2:.2f}")
