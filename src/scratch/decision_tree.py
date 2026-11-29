"""Árvore de classificação CART (divisões binárias `x[j] <= limiar`), crescida de forma gulosa e recursiva.

- `fit` constrói a árvore; `predict` só desce até a folha
- estrutura em arrays, um item por nó, no mesmo formato de `DecisionTreeClassifier().tree_`
  (`feature_`, `threshold_`, `children_left_`, `children_right_`, `value_`, `impurity_`,
  `n_node_samples_`): a validação compara nó a nó
- nós numerados em pré-ordem, esquerda primeiro, igual ao sklearn
- convenções do sklearn seguidas para dar a mesma árvore: `X` em `float32`, limiar no ponto médio,
  `min_impurity_decrease` ponderado por `n_nó / n_total`
- desempate entre divisões de mesmo ganho: menor atributo, depois menor limiar (o sklearn sorteia a
  ordem dos atributos a cada nó)
- fora do escopo: `ccp_alpha` (poda), `max_features`, `class_weight`, `max_leaf_nodes`

Contraparte: `DecisionTreeClassifier`.
"""

import numpy as np
from scipy.sparse import issparse

FEATURE_THRESHOLD = 1e-7              
EPSILON = np.finfo(np.float64).eps     


class DecisionTree:
    def __init__(self, criterion: str = "gini", max_depth: int | None = None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1, min_impurity_decrease: float = 0.0) -> None:
        self.criterion = criterion                   
        self.max_depth = max_depth                   
        self.min_samples_split = min_samples_split   
        self.min_samples_leaf = min_samples_leaf      
        self.min_impurity_decrease = min_impurity_decrease

        self.classes_ = None
        self.feature_ = None      
        self.threshold_ = None        
        self.children_left_ = None    
        self.children_right_ = None   
        self.value_ = None           
        self.impurity_ = None         
        self.n_node_samples_ = None   

    def fit(self, X, y) -> "DecisionTree":
        self._X = self._como_float32(X)
        self.classes_, self._y = np.unique(y, return_inverse=True)
        self._n_total = len(y)
        self.feature_ = []
        self.threshold_ = []
        self.children_left_ = []
        self.children_right_ = []
        self.value_ = []
        self.impurity_ = []
        self.n_node_samples_ = []

        self._construir(np.arange(len(y)), profundidade=0)

        self.feature_ = np.array(self.feature_)
        self.threshold_ = np.array(self.threshold_)
        self.children_left_ = np.array(self.children_left_)
        self.children_right_ = np.array(self.children_right_)
        self.value_ = np.array(self.value_)
        self.impurity_ = np.array(self.impurity_)
        self.n_node_samples_ = np.array(self.n_node_samples_)

        del self._X, self._y          
        return self

    def _impureza(self, contagens):
        probs = contagens / np.sum(contagens, axis=-1, keepdims=True)

        if self.criterion == "gini":
            return 1 - np.sum(np.pow(probs, 2), axis=-1)
        elif self.criterion == "entropy":
            with np.errstate(divide="ignore", invalid="ignore"):
                termos = np.where(probs > 0, probs * np.log2(probs), 0)
            return -np.sum(termos, axis=-1)
        raise ValueError(f"criterion desconhecido: {self.criterion!r} (use 'gini' ou 'entropy')")

    def _como_float32(self, X):

        if issparse(X):
            X = X.tocsr().astype(np.float32, copy=True)
            X.eliminate_zeros()
            return X
        return np.asarray(X, dtype=np.float32)

    def _coluna(self, idx, j):
        coluna = self._X[idx, j]
        return coluna.toarray().ravel() if issparse(coluna) else coluna

    def _atributos_ordenados(self, idx, y_no, total):

        n, K = len(idx), len(total)
        if not issparse(self._X):
            for j in range(self._X.shape[1]):
                valores = self._X[idx, j]
                o = np.argsort(valores, kind="stable")
                yield j, valores[o], np.eye(K)[y_no[o]], np.ones(n, dtype=int)
            return

        sub = self._X[idx].tocsc()                    
        nnz = np.diff(sub.indptr)
        for j in np.flatnonzero(nnz):          
            a, b = sub.indptr[j], sub.indptr[j + 1]
            o = np.argsort(sub.data[a:b], kind="stable")
            valores = sub.data[a:b][o]
            contagens = np.eye(K)[y_no[sub.indices[a:b][o]]]
            tamanhos = np.ones(b - a, dtype=int)
            n_zeros = n - (b - a)
            if n_zeros > 0:
                pos = int(np.searchsorted(valores, 0)) 
                valores = np.insert(valores, pos, 0)
                contagens = np.insert(contagens, pos, total - contagens.sum(axis=0), axis=0)
                tamanhos = np.insert(tamanhos, pos, n_zeros)
            yield j, valores, contagens, tamanhos

    def _melhor_divisao(self, idx):
        n = len(idx)
        K = len(self.classes_)

        y_no = self._y[idx]
        total = np.bincount(y_no, minlength=K)
        impureza_no = self._impureza(total)

        melhor = None
        for j, valores_ordenados, contagens, tamanhos in self._atributos_ordenados(idx, y_no, total):
            if valores_ordenados[-1] <= valores_ordenados[0] + FEATURE_THRESHOLD:
                continue

            esq = np.cumsum(contagens, axis=0)[:-1]
            dir = total - esq
            n_esq = np.cumsum(tamanhos)[:-1]         
            n_dir = n - n_esq

            ganhos = impureza_no - n_esq / n * self._impureza(esq) - n_dir / n * self._impureza(dir)

            validos = ((valores_ordenados[1:] > valores_ordenados[:-1] + FEATURE_THRESHOLD)
                       & (n_esq >= self.min_samples_leaf) & (n_dir >= self.min_samples_leaf))
            if not validos.any():
                continue
            ganhos = np.where(validos, ganhos, -np.inf)

            i = int(np.argmax(ganhos))
            if melhor is None or ganhos[i] > melhor[0]:
                limiar = float(valores_ordenados[i]) / 2 + float(valores_ordenados[i + 1]) / 2
                if limiar == float(valores_ordenados[i + 1]):
                    limiar = float(valores_ordenados[i])
                melhor = (float(ganhos[i]), j, limiar)

        return melhor

    def _construir(self, idx, profundidade):
        no = len(self.feature_)
        contagens = np.bincount(self._y[idx], minlength=len(self.classes_))
        n = len(idx)
        self.feature_.append(-2)
        self.threshold_.append(-2.0)
        self.children_left_.append(-1)
        self.children_right_.append(-1)
        self.value_.append(contagens / n)
        impureza = self._impureza(contagens)
        self.impurity_.append(impureza)
        self.n_node_samples_.append(n)
        if (profundidade == self.max_depth or n < self.min_samples_split or impureza <= EPSILON
                or n < 2 * self.min_samples_leaf):
            return no

        melhor = self._melhor_divisao(idx)
        if melhor is None:
            return no
        ganho, atributo, limiar = melhor
        if (n / self._n_total) * ganho + EPSILON < self.min_impurity_decrease:
            return no
        mascara = self._coluna(idx, atributo) <= limiar

        esq = self._construir(idx[mascara], profundidade + 1)
        dir = self._construir(idx[~mascara], profundidade + 1)

        self.feature_[no] = atributo
        self.threshold_[no] = limiar
        self.children_left_[no] = esq
        self.children_right_[no] = dir
        return no

    def _folhas(self, X):
        no = np.zeros(X.shape[0], dtype=int)
        ativas = np.flatnonzero(self.children_left_[no] != -1)
        while ativas.size:
            t = no[ativas]
            valores = np.asarray(X[ativas, self.feature_[t]]).ravel() 
            no[ativas] = np.where(valores <= self.threshold_[t], self.children_left_[t], self.children_right_[t])
            ativas = ativas[self.children_left_[no[ativas]] != -1]
        return no

    def predict_proba(self, X) -> np.ndarray:
        X = self._como_float32(X)
        return self.value_[self._folhas(X)]

    def predict(self, X) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]
