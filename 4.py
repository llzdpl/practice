#gradient descent
import numpy as np

from test import Linear, mse

x = np.arange(0,10,0.1)
x = (x-x.mean())/x.std()
eps = np.random.randn(len(x))/10
y = 2*x+ 3 + eps
#batch——size为一次参数更新用到的样本数量
#借助gpu并行计算优势，加快训练速度，但需要较大的显存
batch_size = 20
#设置梯度累计次数，实际每次使用小批次micro_size个样本构建计算图，并行计算梯度，用小批次模拟更大的batch_size
gradient_accumulation_iter = 4
micro_size = int(batch_size/gradient_accumulation_iter)
lr = 0.1
model = Linear()
for t in range(30 * gradient_accumulation_iter):
    #前向传播
    ix = (t*micro_size) % len(x)
    xx = x[ix:ix+micro_size]
    yy = y[ix:ix+micro_size]
    loss = mse([model.error(x_input, y_gt) for x_input,y_gt in zip(xx,yy)])
    loss *= 1/gradient_accumulation_iter
    #f反向传播
    loss.backward()
    #更新参数
    if (t+1) % gradient_accumulation_iter == 0:
        for param in model.parameters():
            param.value -= lr * param.grad
            #梯度清空
            param.grad = .0
            print(f'Step{t+1},Result: {model.string()}')