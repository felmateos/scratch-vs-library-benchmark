import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer as SkTfidf

from conftest import DOCS_TESTE, DOCS_TREINO, TOKEN_PATTERN
from scratch import TfidfVectorizer

TREINO_EN = ["This is the first document.", "This document is the second document.", "And this is the third one."]
TESTE_EN = ["This is the first test document.", "This document is the second test document.",
            "And this is the third test one.", "And this is a new test document."]


@pytest.mark.parametrize("params", [
    {},
    {"smooth_idf": False},
    {"sublinear_tf": True},
    {"norm": None},
    {"lowercase": False},
])
@pytest.mark.parametrize("treino,teste", [(TREINO_EN, TESTE_EN), (DOCS_TREINO, DOCS_TESTE)])
def test_mesma_matriz_que_sklearn(treino, teste, params):
    meu = TfidfVectorizer(**params)
    sk = SkTfidf(token_pattern=TOKEN_PATTERN, **params)
    X_tr, X_te = meu.fit_transform(treino), meu.transform(teste)
    S_tr, S_te = sk.fit_transform(treino), sk.transform(teste)

    assert meu.vocabulary_ == sk.vocabulary_
    np.testing.assert_allclose(meu.idf_, sk.idf_)
    np.testing.assert_allclose(X_tr.toarray(), S_tr.toarray())
    np.testing.assert_allclose(X_te.toarray(), S_te.toarray())


def test_documento_sem_termos_conhecidos_vira_linha_nula():
    X = TfidfVectorizer().fit(DOCS_TREINO).transform(["xyzw qwerty", ""])
    assert X.shape == (2, len(TfidfVectorizer().fit(DOCS_TREINO).vocabulary_))
    assert X.nnz == 0


def test_saida_esparsa_csr():
    X = TfidfVectorizer().fit_transform(DOCS_TREINO)
    assert X.format == "csr"


@pytest.mark.parametrize("min_df", [2, 3])
def test_min_df(min_df):
    meu = TfidfVectorizer(min_df=min_df)
    try:
        X_tr = meu.fit_transform(DOCS_TREINO)
    except NotImplementedError as e:
        pytest.skip(f"pendente: {e}")
    sk = SkTfidf(token_pattern=TOKEN_PATTERN, min_df=min_df)
    S_tr = sk.fit_transform(DOCS_TREINO)
    assert meu.vocabulary_ == sk.vocabulary_
    np.testing.assert_allclose(meu.idf_, sk.idf_)
    np.testing.assert_allclose(X_tr.toarray(), S_tr.toarray())
    np.testing.assert_allclose(meu.transform(DOCS_TESTE).toarray(), sk.transform(DOCS_TESTE).toarray())
