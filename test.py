from BLS import broadnet_enhmap
import numpy as np

X = np.random.randn(100, 512).astype(np.float32)
y = np.random.randint(0, 7, size=(100,))

bls = broadnet_enhmap(
    maptimes=10,
    enhencetimes=10,
    traintimes=2,
    map_function='relu',
    enhence_function='relu',
    batchsize=64,
    acc=1,
    mapstep=2,
    enhencestep=2,
    reg=1e-3
)

bls.fit(X, y)
pred = bls.predict(X)
proba = bls.predict_proba(X)

print(pred.shape)
print(proba.shape)
print(proba[:2])