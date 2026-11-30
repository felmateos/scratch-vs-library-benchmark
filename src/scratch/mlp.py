"""MLP com uma camada oculta, para classificação binária (a "Implementação 2" de notebooks/mlp.ipynb).

O método é o do notebook: ativação sigmoide nas duas camadas, entropia cruzada, backpropagation em
lote completo com o viés como uma coluna de 1s (em `X` e em `H`), atualização `W ← W − etha · grad`.

Portabilidade para o padrão do sklearn (contraparte: `MLPClassifier(solver="sgd",
activation="logistic")` com os ajustes de `bench/library.py`):
- hiperparâmetros com os nomes do sklearn: `etha` → `learning_rate_init`, `epochs` → `max_iter`
- pesos iniciais sorteados como no sklearn (Glorot uniforme, limite = sqrt(2 / (fan_in + fan_out)),
  pesos e depois vieses, camada a camada, com `np.random.RandomState(random_state)`, o mesmo gerador
  e a mesma ordem do sklearn), em vez de passados no construtor: com a mesma semente, os dois lados
  partem dos mesmos pesos
- termo L2 do sklearn: perda + (alpha / 2n) Σ‖W‖², gradiente + (alpha / n) W, sem penalizar o viés
- critério de parada do sklearn: para quando a perda não melhora pelo menos `tol` em relação à melhor
  perda vista por mais de `n_iter_no_change` épocas seguidas, ou em `max_iter`
- recebe `X` sem a coluna de 1s (ela é acrescentada aqui), denso ou `csr_matrix`
- `predict_proba` devolve (n, 2) = [1 − p, p] na ordem de `classes_`
- os pesos ficam visíveis também no formato do sklearn: `coefs_` = [W1 (d, h), W2 (h, 1)] e
  `intercepts_` = [b1 (h,), b2 (1,)], que leem e escrevem nas colunas de `W1`/`W2`
"""

import numpy as np
from scipy.sparse import hstack, issparse


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))


def deriv_sigmoid(x):
    return sigmoid(x) * (1 - sigmoid(x))


def cross_entropy(y_true, y_pred):
    # clip para não calcular log(0)
    y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


class MLP:

    def __init__(self, hidden_layer_sizes=(100,), alpha: float = 1e-4, learning_rate_init: float = 1e-3,
                 max_iter: int = 200, tol: float = 1e-4, n_iter_no_change: int = 10,
                 random_state: int | None = None) -> None:
        self.hidden_layer_sizes = tuple(hidden_layer_sizes)    # uma camada só: (n_oculta,)
        self.alpha = alpha
        self.learning_rate_init = learning_rate_init           # etha
        self.max_iter = max_iter                               # épocas
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state

        if len(self.hidden_layer_sizes) != 1:
            raise ValueError("esta MLP tem exatamente uma camada oculta")

    # --- pesos no formato do sklearn (vistas de W1/W2: coluna 0 = viés) ---------------------------

    @property
    def coefs_(self):
        return [self.W1[:, 1:].T, self.W2[:, 1:].T]

    @coefs_.setter
    def coefs_(self, coefs):
        self.W1[:, 1:] = coefs[0].T
        self.W2[:, 1:] = coefs[1].T

    @property
    def intercepts_(self):
        return [self.W1[:, 0], self.W2[:, 0]]

    @intercepts_.setter
    def intercepts_(self, intercepts):
        self.W1[:, 0] = intercepts[0]
        self.W2[:, 0] = intercepts[1]

    # --- método do notebook --------------------------------------------------------------------------

    def _com_bias(self, X):
        # primeira coluna de 1s para multiplicar a coluna de bias dos pesos
        if issparse(X):
            return hstack([np.ones((X.shape[0], 1)), X], format="csr")
        return np.hstack([np.ones((X.shape[0], 1)), np.asarray(X, dtype=float)])

    def _inicializar(self, n_entradas):
        # como o sklearn para a ativação logística: RandomState e ordem pesos → vieses, camada a camada
        rng = np.random.RandomState(self.random_state)
        camadas = [n_entradas, self.hidden_layer_sizes[0], 1]
        W = []
        for fan_in, fan_out in zip(camadas[:-1], camadas[1:]):
            limite = np.sqrt(2 / (fan_in + fan_out))
            pesos = rng.uniform(-limite, limite, (fan_in, fan_out))
            bias = rng.uniform(-limite, limite, fan_out)
            W.append(np.column_stack([bias, pesos.T]))   
        self.W1, self.W2 = W

    def _feed_forward(self, X):
        # camada de entrada
        self.Z = X @ self.W1.T

        ## adicionando coluna do coef. do bias pra camada de entrada
        self.H = np.hstack([np.ones((self.Z.shape[0], 1)), sigmoid(self.Z)])

        # camada de saida
        self.O = self.H @ self.W2.T
        return sigmoid(self.O)                            

    def fit(self, X, y):
        self.classes_, y = np.unique(y, return_inverse=True)
        if len(self.classes_) != 2:
            raise ValueError("esta MLP é para classificação binária")
        y_true = y.reshape(-1, 1).astype(float)
        X = self._com_bias(X)
        n = X.shape[0]
        self._inicializar(X.shape[1] - 1)

        self.loss_curve_ = []
        self.best_loss_ = np.inf
        sem_melhora = 0
        for self.n_iter_ in range(1, self.max_iter + 1):
            # feed forward
            self.y_pred = self._feed_forward(X)
            penalidade = (0.5 * self.alpha) * (np.sum(self.W1[:, 1:] ** 2) + np.sum(self.W2[:, 1:] ** 2)) / n
            self.error = cross_entropy(y_true, self.y_pred) + penalidade

            # back propagation

            ## camada de saida: a derivada da sigmoide cancela com a da entropia cruzada
            delta_2 = (self.y_pred - y_true) / n                                
            self.grad_2 = delta_2.T @ self.H                                    

            ## camada de entrada (sem a coluna de bias de W2)
            delta_1 = (delta_2 @ self.W2[:, 1:]) * deriv_sigmoid(self.Z)         
            self.grad_1 = np.asarray((X.T @ delta_1).T)                         

            ## L2: só nos pesos, não na coluna de bias
            self.grad_2[:, 1:] += self.alpha * self.W2[:, 1:] / n
            self.grad_1[:, 1:] += self.alpha * self.W1[:, 1:] / n

            # atualizando pesos: contra o gradiente
            self.W2 = self.W2 - self.learning_rate_init * self.grad_2
            self.W1 = self.W1 - self.learning_rate_init * self.grad_1

            # critério de parada do sklearn
            self.loss_curve_.append(float(self.error))
            if self.loss_curve_[-1] > self.best_loss_ - self.tol:
                sem_melhora += 1
            else:
                sem_melhora = 0
            if self.loss_curve_[-1] < self.best_loss_:
                self.best_loss_ = self.loss_curve_[-1]
            if sem_melhora > self.n_iter_no_change:
                break

        self.loss_ = self.loss_curve_[-1]
        return self

    def predict_proba(self, X) -> np.ndarray:
        p = self._feed_forward(self._com_bias(X)).ravel()
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
