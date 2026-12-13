import torch
import mlp_seg

params = mlp_seg.init_params()
X = torch.rand(1000, 49)
y = (torch.rand(1000, 1) > 0.5).float()

before = mlp_seg.compute_gradients(params, X, y)
mlp_seg.update_params(params, lr=1.0)   # big step, only for this check
after = mlp_seg.bce_loss(mlp_seg.forward(X, params), y).item()

print("loss before:", before)
print("loss after one update:", after)