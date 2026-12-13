import mlp_seg

W1, b1, W2, b2 = mlp_seg.init_params()
print(W1.shape, b1.shape, W2.shape, b2.shape)
print(sum(p.numel() for p in (W1, b1, W2, b2)))