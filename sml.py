import numpy as np
import struct
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

def load_images(filename):
    with open(filename, 'rb') as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.fromfile(f, dtype=np.uint8).reshape(num, rows*cols)
        return images

def load_labels(filename):
    with open(filename, 'rb') as f:
        magic, num = struct.unpack(">II", f.read(8))
        labels = np.fromfile(f, dtype=np.uint8)
        return labels

X_train_full = load_images("train-images.idx3-ubyte")
y_train_full = load_labels("train-labels.idx1-ubyte")

X_test_full = load_images("t10k-images.idx3-ubyte")
y_test_full = load_labels("t10k-labels.idx1-ubyte")

X_train_full = X_train_full / 255.0
X_test_full = X_test_full / 255.0

train_mask = (y_train_full == 0) | (y_train_full == 1) | (y_train_full == 2)
test_mask = (y_test_full == 0) | (y_test_full == 1) | (y_test_full == 2)

X_train_full = X_train_full[train_mask]
y_train_full = y_train_full[train_mask]

X_test_full = X_test_full[test_mask]
y_test_full = y_test_full[test_mask]

train_indices = []
test_indices = []

np.random.seed(42)

for digit in [0,1,2]:
    idx_train = np.where(y_train_full == digit)[0]
    idx_test = np.where(y_test_full == digit)[0]
    train_indices.extend(np.random.choice(idx_train,100,replace=False))
    test_indices.extend(np.random.choice(idx_test,100,replace=False))

X_train = X_train_full[train_indices]
y_train = y_train_full[train_indices]

X_test = X_test_full[test_indices]
y_test = y_test_full[test_indices]

X_train = X_train.T
X_test = X_test.T

mu = np.mean(X_train, axis=1, keepdims=True)

Xc = X_train - mu

S = (Xc @ Xc.T) / (Xc.shape[1] - 1)

eigvals, eigvecs = np.linalg.eigh(S)

idx = np.argsort(eigvals)[::-1]

eigvals = eigvals[idx]
eigvecs = eigvecs[:, idx]

var_ratio = eigvals / np.sum(eigvals)
cum_var = np.cumsum(var_ratio)

p = np.where(cum_var >= 0.75)[0][0]

Up = eigvecs[:, :p]

Y_train = Up.T @ Xc

X_test_centered = X_test - mu

Y_test = Up.T @ X_test_centered

X_reconstructed = Up @ Y_train + mu

mse = np.mean((X_train[:, :5] - X_reconstructed[:, :5])**2)

print("Reconstruction MSE:", mse)

for i in range(5):

    plt.figure(figsize=(6,3))

    plt.subplot(1,2,1)
    plt.imshow(X_train[:,i].reshape(28,28), cmap='gray')
    plt.title("Original")

    plt.subplot(1,2,2)
    plt.imshow(X_reconstructed[:,i].reshape(28,28), cmap='gray')
    plt.title("Reconstructed")

    plt.show()

classes = [0,1,2]

mean_total = np.mean(Y_train, axis=1, keepdims=True)

dim = Y_train.shape[0]

SB = np.zeros((dim, dim))
SW = np.zeros((dim, dim))

for c in classes:

    Xc_class = Y_train[:, y_train == c]

    mean_c = np.mean(Xc_class, axis=1, keepdims=True)

    Nc = Xc_class.shape[1]

    SB += Nc * (mean_c - mean_total) @ (mean_c - mean_total).T

    for i in range(Nc):

        diff = Xc_class[:, i:i+1] - mean_c
        SW += diff @ diff.T

eigvals_fda, eigvecs_fda = np.linalg.eig(np.linalg.inv(SW) @ SB)

idx = np.argsort(eigvals_fda)[::-1]

W = eigvecs_fda[:, idx[:2]]

Z_train = W.T @ Y_train
Z_test = W.T @ Y_test

lda = LinearDiscriminantAnalysis()

lda.fit(Y_train.T, y_train)

train_pred_lda = lda.predict(Y_train.T)
test_pred_lda = lda.predict(Y_test.T)

print("LDA Train Accuracy:", np.mean(train_pred_lda == y_train))
print("LDA Test Accuracy:", np.mean(test_pred_lda == y_test))

qda = QuadraticDiscriminantAnalysis()

qda.fit(Y_train.T, y_train)

train_pred_qda = qda.predict(Y_train.T)
test_pred_qda = qda.predict(Y_test.T)

print("QDA Train Accuracy:", np.mean(train_pred_qda == y_train))
print("QDA Test Accuracy:", np.mean(test_pred_qda == y_test))

plt.scatter(Y_train[0,:], Y_train[1,:], c=y_train)
plt.title("PCA Projection")
plt.show()

plt.scatter(Z_train[0,:], Z_train[1,:], c=y_train)
plt.title("FDA Projection")
plt.show()

p90 = np.where(cum_var >= 0.90)[0][0]

Up90 = eigvecs[:, :p90]

Y_train90 = Up90.T @ Xc
Y_test90 = Up90.T @ X_test_centered

lda90 = LinearDiscriminantAnalysis()

lda90.fit(Y_train90.T, y_train)

acc90 = np.mean(lda90.predict(Y_test90.T) == y_test)

print("Accuracy with 90% PCA variance:", acc90)

Up2 = eigvecs[:, :2]

Y_train2 = Up2.T @ Xc
Y_test2 = Up2.T @ X_test_centered

lda2 = LinearDiscriminantAnalysis()

lda2.fit(Y_train2.T, y_train)

print("Train accuracy with 2 PCs:", np.mean(lda2.predict(Y_train2.T) == y_train))
print("Test accuracy with 2 PCs:", np.mean(lda2.predict(Y_test2.T) == y_test))