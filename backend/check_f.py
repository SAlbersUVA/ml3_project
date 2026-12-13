import torch
import mlp_seg

params = mlp_seg.init_params()
X = torch.rand(1000, 49)
y = (torch.rand(1000, 1) > 0.5).float()

loss = mlp_seg.compute_gradients(params, X, y)
print("loss:", loss)
for name, p in zip(["W1", "b1", "W2", "b2"], params):
    print(name, tuple(p.grad.shape), "average size of gradient:", p.grad.abs().mean().item())