import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer as SkTfidf

TOKEN_PATTERN = r"(?u)\b\w+\b"

# corpus fictício dos notebooks (1 = depressão, 0 = controle); nada do SetembroBR entra nos testes
DOCS_TREINO = [
    "não consigo dormir e me sinto vazio",
    "estou cansado de tudo, nada faz sentido",
    "me sinto sozinho e sem energia",
    "ótimo dia na praia com os amigos",
    "o jogo de ontem foi incrível",
    "terminei o projeto e vou comemorar com os amigos",
]
Y_TREINO_TXT = np.array([1, 1, 1, 0, 0, 0])
DOCS_TESTE = ["me sinto cansado e sozinho", "vou ver o jogo na praia com os amigos", "xyzw qwerty"]


def ajustar(modelo, X, y):
    """`fit`, pulando o teste se a implementação ainda estiver pendente."""
    try:
        return modelo.fit(X, y)
    except NotImplementedError as e:
        pytest.skip(f"pendente: {e}")


@pytest.fixture
def brinquedo():
    """Duas features numéricas, saída binária (o exemplo dos notebooks)."""
    X_tr = np.array([[1, 4], [2, 3], [3, 4], [3, 2], [4, 3], [5, 1], [6, 2], [7, 0], [8, 1], [9, 0]], dtype=float)
    y_tr = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    X_te = np.array([[2.5, 3.0], [7.5, 0.5], [4.2, 2.6]])
    return X_tr, y_tr, X_te


@pytest.fixture
def continuo():
    """Dados contínuos sem empates de distância nem de valor (seed fixa)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6))
    y = (X[:, 0] + 0.5 * X[:, 1] ** 2 + rng.normal(scale=0.7, size=300) > 0.5).astype(int)
    X_te = rng.normal(size=(100, 6))
    return X, y, X_te


@pytest.fixture
def tfidf_esparso():
    vec = SkTfidf(token_pattern=TOKEN_PATTERN)
    return vec.fit_transform(DOCS_TREINO), Y_TREINO_TXT, vec.transform(DOCS_TESTE)
