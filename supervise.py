#激活函数输出分布情况
import torch as th

active_out = {}
with th.no_grad():
    out = X
    for i in range(len(model)):
        layer = model[i]
        out = layer(out)
        if isinstance(layer,(Sigmoid,Tanh)):
            activ_out[i] = out.datach().cpu().numpy().flatten()

plt.figure(figsize=(8,6))
