import torch
import mlp_seg

params = mlp_seg.init_params()
X = torch.rand(5, 49)
out = mlp_seg.forward(X, params)
print(out.shape)
print(out.flatten())