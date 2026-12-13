import torch
import mlp_seg

params = mlp_seg.init_params()
X = torch.rand(1000, 49)
y = (torch.rand(1000, 1) > 0.5).float()
logits = mlp_seg.forward(X, params)
print(mlp_seg.bce_loss(logits, y).item())
