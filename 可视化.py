import torch as th

# 原始标签数据
y = th.tensor([0, 1, 0, 1, 1])  # 5个样本的标签
print(f"原始 y 形状: {y.shape}")  # torch.Size([5])

# 使用 unsqueeze(1) 后
y_reshaped = y.unsqueeze(1)
print(f"unsqueeze 后形状: {y_reshaped.shape}")  # torch.Size([5, 1])
print(y_reshaped)
# tensor([[0],
#         [1],
#         [0],
#         [1],
#         [1]])