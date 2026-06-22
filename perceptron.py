import numpy as np
import matplotlib.pyplot as plt

X = np.array([
    [3, 3],
    [4, 3],
    [1, 1]
])
y = np.array([1, 1, -1])
X_bias = np.column_stack([X, np.ones(3)])
def perceptron(X, y, update_order, eta=1, max_epochs=50):
    w = np.zeros(X.shape[1])
    history_w = []
    losses = []
    for epoch in range(max_epochs):
        error_count = 0
        updated = False
        for i in update_order:
            xi = X[i]
            yi = y[i]
            if yi * np.dot(w, xi) <= 0:
                w += eta * yi * xi
                w = w + np.random.randn(*w.shape) * 0.05
                error_count += 1
                updated = True
                break
        history_w.append(w.copy())
        losses.append(error_count)
        if not updated:
            break
    return w, history_w, losses
orders = [
    [0, 1, 2],
    [2, 1, 0],
    [1, 0, 2]
]
results = []
for order in orders:
    w, hw, ls = perceptron(X_bias, y, order)
    results.append((order, w, hw, ls))
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ax = axes[0]
ax.scatter(X[:2, 0], X[:2, 1], color='red', s=100, label='+1')
ax.scatter(X[2, 0], X[2, 1], color='blue', s=100, label='-1')
x_vals = np.linspace(0, 5, 100)
for order, w, _, _ in results:
    if w[1] != 0:
        y_vals = -(w[0]*x_vals + w[2]) / w[1]
        ax.plot(x_vals, y_vals, '--', label=f'Order {order}')
    else:
        x0 = -w[2] / w[0]
        ax.axvline(x0, linestyle='--', label=f'Order {order}')
ax.set_xlim(0, 5)
ax.set_ylim(0, 5)
ax.set_title("Different Hyperplanes from Different Update Orders")
ax.legend()
ax.grid(True)
ax.plot(x_vals, y_vals, '--', alpha=0.5, label=f'Order {order}')
ax.plot([], [], '--', label=f'Order {order}')
ax2 = axes[1]
for order, _, _, losses in results:
    ax2.plot(losses, marker='o', label=f'Order {order}')
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Misclassified Points")
ax2.set_title("Loss Function")
ax2.legend()
ax2.grid(True)
plt.tight_layout()
plt.show()

# ======================
# sklearn 感知机实现代码
# ======================

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron

X = np.array([
    [3, 3],
    [4, 3],
    [1, 1]
])

y = np.array([1, 1, -1])

orders = [
    [0, 1, 2],
    [2, 1, 0],
    [1, 0, 2]
]

results = []

for order in orders:
    model = Perceptron(
        max_iter=1,
        warm_start=True,
        eta0=1,
        fit_intercept=True,
        shuffle=False
    )

    for _ in range(10):  # 多 epoch
        model.partial_fit(X[order], y[order], classes=np.array([-1, 1]))

    w = model.coef_[0]
    b = model.intercept_[0]

    results.append((order, w, b))


plt.figure(figsize=(6, 6))

# scatter
plt.scatter(X[:2, 0], X[:2, 1], c='red', label='+1', s=100)
plt.scatter(X[2, 0], X[2, 1], c='blue', label='-1', s=100)

x_vals = np.linspace(0, 5, 100)

for order, w, b in results:
    if abs(w[1]) > 1e-6:
        y_vals = -(w[0] * x_vals + b) / w[1]
        plt.plot(x_vals, y_vals, '--', label=f'order {order}')
    else:
        x0 = -b / w[0]
        plt.axvline(x0, linestyle='--', label=f'order {order}')

plt.title("Perceptron (sklearn) - Different Update Orders")
plt.xlim(0, 5)
plt.ylim(0, 5)
plt.legend()
plt.grid()
plt.show()