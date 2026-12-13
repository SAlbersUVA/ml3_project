import numpy as np
import data
import mlp_seg

samples = []
for _ in range(5):
    mask = np.zeros((1200, 1200), bool)
    mask[400:800, 400:800] = True
    image = np.random.rand(1200, 1200)
    image[mask] += 1.0                       # painted area is brighter
    samples.append(data.make_sample(image, mask, "test"))

X_train, y_train, X_test, y_test = mlp_seg.build_dataset(samples)
params, history = mlp_seg.train(X_train, y_train, X_test, y_test)