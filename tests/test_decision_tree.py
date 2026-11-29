"""Paridade da árvore com o DecisionTreeClassifier, nó a nó.

Empates de ganho são inevitáveis: o sklearn percorre os atributos numa ordem sorteada a cada nó, e esta
implementação desempata pelo menor atributo. A comparação percorre as duas árvores juntas:
- nós equivalentes: `n_node_samples`, `impurity` e `value` têm de bater
- folha × nó dividido: falha (critério de parada errado)
- mesmo atributo e mesma partição, limiar diferente: falha (limiar fora do ponto médio)
- divisões diferentes: ganho igual é empate (a subárvore deixa de ser comparada), diferente é falha
"""

import numpy as np
import pytest
from scipy.sparse import csr_matrix, issparse
from sklearn.tree import DecisionTreeClassifier

from scratch import DecisionTree


def _impureza_ref(contagens, criterion):
    p = contagens / contagens.sum()
    if criterion == "gini":
        return 1 - np.sum(p ** 2)
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


def _ganho_ref(X32, y_cod, idx, j, thr, criterion, K):
    m = X32[idx, j] <= thr
    def cont(s):
        return np.bincount(y_cod[s], minlength=K).astype(float)
    n, nl = len(idx), m.sum()
    return (_impureza_ref(cont(idx), criterion)
            - nl / n * _impureza_ref(cont(idx[m]), criterion)
            - (n - nl) / n * _impureza_ref(cont(idx[~m]), criterion))


def comparar_arvores(meu, sk, X, y, criterion="gini"):
    """Devolve (n_empates, n_nós_comparados); falha com assert na primeira divergência real."""
    t = sk.tree_
    X32 = (X.toarray() if issparse(X) else np.asarray(X)).astype(np.float32)
    _, y_cod = np.unique(y, return_inverse=True)
    K = int(y_cod.max()) + 1
    empates, comparados = 0, 0
    pilha = [(0, 0, np.arange(X32.shape[0]))]          # (nó meu, nó sklearn, amostras do nó)
    while pilha:
        a, b, idx = pilha.pop()
        comparados += 1
        assert meu.n_node_samples_[a] == t.n_node_samples[b], f"n_node_samples no nó {a}"
        assert np.isclose(meu.impurity_[a], t.impurity[b]), f"impurity no nó {a}"
        assert np.allclose(meu.value_[a], t.value[b, 0]), f"value no nó {a}"

        folha_a, folha_b = meu.children_left_[a] == -1, t.children_left[b] == -1
        assert folha_a == folha_b, f"nó {a}: {'seu é folha' if folha_a else 'sklearn é folha'}, o outro dividiu"
        if folha_a:
            continue

        fa, ta = meu.feature_[a], meu.threshold_[a]
        fb, tb = t.feature[b], t.threshold[b]
        if fa == fb and not np.isclose(ta, tb):
            mesma_particao = np.array_equal(X32[idx, fa] <= ta, X32[idx, fb] <= tb)
            assert not mesma_particao, f"limiar no nó {a}: {ta:.6g} × {tb:.6g} (mesma partição: use o ponto médio)"
        if fa != fb or not np.isclose(ta, tb):
            ga = _ganho_ref(X32, y_cod, idx, fa, ta, criterion, K)
            gb = _ganho_ref(X32, y_cod, idx, fb, tb, criterion, K)
            assert np.isclose(ga, gb), f"nó {a}: seu (x{fa} <= {ta:.4g}, ganho {ga:.4g}) × sklearn (x{fb} <= {tb:.4g}, ganho {gb:.4g})"
            empates += 1                                # empate legítimo: subárvore não comparável
            continue

        m = X32[idx, fa] <= ta
        pilha.append((meu.children_right_[a], t.children_right[b], idx[~m]))
        pilha.append((meu.children_left_[a], t.children_left[b], idx[m]))
    return empates, comparados


def validar(X, y, X_te, **hp):
    meu = DecisionTree(**hp).fit(X, y)
    sk = DecisionTreeClassifier(random_state=0, **hp).fit(X, y)
    empates, _ = comparar_arvores(meu, sk, X, y, hp.get("criterion", "gini"))
    if empates == 0:
        np.testing.assert_allclose(meu.predict_proba(X_te), sk.predict_proba(X_te))
        np.testing.assert_array_equal(meu.predict(X_te), sk.predict(X_te))
    return meu, sk


GRADE = [
    dict(),
    dict(criterion="entropy"),
    dict(max_depth=3),
    dict(min_samples_split=20),
    dict(min_samples_leaf=7),
    dict(min_impurity_decrease=0.01),
    dict(criterion="entropy", max_depth=5, min_samples_leaf=3),
]


def test_brinquedo(brinquedo):
    X, y, X_te = brinquedo
    validar(X, y, X_te)


@pytest.mark.parametrize("hp", GRADE, ids=str)
def test_binario(continuo, hp):
    validar(*continuo, **hp)


@pytest.mark.parametrize("hp", GRADE[:3], ids=str)
def test_tres_classes(hp):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6))
    y3 = np.digitize(X[:, 2] + rng.normal(scale=0.5, size=300), [-0.5, 0.5])
    validar(X, y3, rng.normal(size=(100, 6)), **hp)


def test_rotulos_texto(continuo):
    X, y, X_te = continuo
    validar(X, np.where(y == 1, "depressão", "controle"), X_te, max_depth=4)


@pytest.mark.parametrize("hp", [dict(), dict(max_depth=4, min_samples_leaf=3)], ids=str)
def test_esparso_igual_ao_denso(continuo, hp):
    X, y, X_te = continuo
    X = np.where(np.abs(X) < 0.5, 0, X)                 # muitos zeros, inclusive valores negativos
    denso = DecisionTree(**hp).fit(X, y)
    esparso = DecisionTree(**hp).fit(csr_matrix(X), y)
    for attr in ["feature_", "threshold_", "children_left_", "children_right_", "value_", "n_node_samples_"]:
        np.testing.assert_array_equal(getattr(denso, attr), getattr(esparso, attr), err_msg=attr)
    np.testing.assert_array_equal(denso.predict_proba(X_te), esparso.predict_proba(csr_matrix(X_te)))
    validar(csr_matrix(X), y, csr_matrix(X_te), **hp)


def test_tfidf(tfidf_esparso):
    validar(*tfidf_esparso)
