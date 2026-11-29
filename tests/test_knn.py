import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances
from sklearn.neighbors import KNeighborsClassifier

from scratch import KNN

REFERENCIA = {"euclidean": euclidean_distances, "cosine": cosine_distances}


def _casos_distancia(brinquedo, tfidf_esparso):
    X_tr, _, X_te = brinquedo
    rng = np.random.default_rng(0)
    A_tr, A_te = rng.normal(size=(50, 8)), rng.normal(size=(7, 8))
    T_tr, _, T_te = tfidf_esparso
    return {
        "brinquedo": (X_tr, X_te),                                  # não normalizado
        "aleatório": (A_tr, A_te),                                  # tamanhos diferentes
        "duplicatas": (A_tr, A_tr[:10]),                            # distância esperada 0
        "vetor nulo": (A_tr, np.vstack([np.zeros(8), A_te])),       # cosseno: sklearn dá 1
        "TF-IDF esparso": (T_tr, T_te),                             # último doc de teste é nulo
        "TF-IDF denso": (T_tr.toarray(), T_te.toarray()),
    }


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_distancias(brinquedo, tfidf_esparso, metric):
    for nome, (Xtr, Xte) in _casos_distancia(brinquedo, tfidf_esparso).items():
        knn = KNN(metric=metric).fit(Xtr, np.zeros(Xtr.shape[0]))
        D = knn._distances(Xte)
        assert np.isfinite(D).all(), nome
        np.testing.assert_allclose(D, REFERENCIA[metric](Xte, Xtr), atol=1e-6, err_msg=nome)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("n_neighbors", [1, 3, 7])
@pytest.mark.parametrize("esparso", [False, True])
def test_igual_ao_sklearn_sem_empates(continuo, metric, weights, n_neighbors, esparso):
    X, y, X_te = continuo
    if esparso:
        X, X_te = csr_matrix(X), csr_matrix(X_te)
    meu = KNN(n_neighbors=n_neighbors, metric=metric, weights=weights).fit(X, y)
    sk = KNeighborsClassifier(n_neighbors=n_neighbors, metric=metric, weights=weights, algorithm="brute").fit(X, y)
    np.testing.assert_allclose(meu.predict_proba(X_te), sk.predict_proba(X_te))
    np.testing.assert_array_equal(meu.predict(X_te), sk.predict(X_te))


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_tfidf(tfidf_esparso, weights):
    X, y, X_te = tfidf_esparso
    meu = KNN(n_neighbors=3, metric="cosine", weights=weights).fit(X, y)
    sk = KNeighborsClassifier(n_neighbors=3, metric="cosine", weights=weights, algorithm="brute").fit(X, y)
    np.testing.assert_array_equal(meu.predict(X_te[:2]), sk.predict(X_te[:2]))


def test_tamanho_do_lote_nao_muda_o_resultado(continuo):
    X, y, X_te = continuo
    a = KNN(n_neighbors=5, batch_size=1).fit(X, y).predict_proba(X_te)
    b = KNN(n_neighbors=5, batch_size=1000).fit(X, y).predict_proba(X_te)
    np.testing.assert_array_equal(a, b)


def test_desempate_pelo_menor_indice_de_treino():
    # três pontos de treino à mesma distância do ponto de teste, com rótulos diferentes
    X = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    y = np.array([1, 0, 0])
    knn = KNN(n_neighbors=1).fit(X, y)
    vizinhos, _ = knn._kneighbors(np.zeros((1, 2)))
    assert vizinhos[0, 0] == 0
    assert knn.predict(np.zeros((1, 2)))[0] == 1


def test_rotulos_texto(continuo):
    X, y, X_te = continuo
    y_txt = np.where(y == 1, "depressão", "controle")
    meu = KNN(n_neighbors=5).fit(X, y_txt)
    sk = KNeighborsClassifier(n_neighbors=5, algorithm="brute").fit(X, y_txt)
    np.testing.assert_array_equal(meu.predict(X_te), sk.predict(X_te))
