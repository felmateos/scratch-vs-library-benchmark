"""Regressão logística binária com regularização L2, por gradiente descendente em lote completo.

Contraparte: `LogisticRegression` (penalty="l2", solver="lbfgs"). O objetivo é o MESMO do sklearn,
dividido por C·n (o que não muda o mínimo):

    J(w, b) = (1/n) Σᵢ log-loss(yᵢ, σ(xᵢ·w + b))  +  ‖w‖² / (2 C n)

- o intercepto `b` não é penalizado
- C grande = pouca regularização (C é o inverso da força)
- o otimizador é outro (gradiente descendente com passo `lr` fixo); a equivalência é avaliada pelo
  desempenho
- para quando a maior componente do gradiente fica abaixo de `tol`, ou em `max_iter`; `n_iter_`
  guarda quantas iterações foram feitas
- aceita `X` denso e `csr_matrix` (`X @ w` funciona nos dois)
"""

import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


class LogisticRegression:

    def __init__(self, C=1.0, lr=0.1, tol=1e-4, max_iter=100_000):
        self.C = C
        self.lr = lr
        self.tol = tol
        self.max_iter = max_iter

    def fit(self, X, y):
        self.classes_, y = np.unique(y, return_inverse=True)
        n, d = X.shape
        self.coef_ = np.zeros(d)
        self.intercept_ = 0.0

        for self.n_iter_ in range(1, self.max_iter + 1):
            p = sigmoid(X @ self.coef_ + self.intercept_)
            erro = p - y

            grad_w = X.T @ erro / n + self.coef_ / (self.C * n)
            grad_b = erro.mean()

            if max(np.abs(grad_w).max(), abs(grad_b)) < self.tol:
                break

            self.coef_ = self.coef_ - self.lr * grad_w
            self.intercept_ = self.intercept_ - self.lr * grad_b

        return self

    def predict_proba(self, X):
        p = sigmoid(X @ self.coef_ + self.intercept_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
