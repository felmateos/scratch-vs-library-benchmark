"""Os dois lados de cada método, com os parâmetros alinhados.

Os hiperparâmetros do grid (configs/grades.yaml) têm os mesmos nomes nos dois lados e passam direto.
Os ajustes que só a biblioteca precisa para ter o mesmo comportamento ficam aqui, e só aqui.
"""

import numpy as np
from scipy.sparse import issparse
from sklearn.feature_extraction.text import TfidfVectorizer as SkTfidf
from sklearn.naive_bayes import GaussianNB as SkGaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.tree import DecisionTreeClassifier

import scratch

METODOS = ["knn", "decision_tree", "logistic_regression", "mlp", "naive_bayes"]
LADOS = ["propria", "biblioteca"]

# o tokenizador próprio é re.findall(r"\w+"); o padrão do sklearn descarta tokens de uma letra
TOKEN_PATTERN = r"(?u)\b\w+\b"


class _MLPLoteCompleto(MLPClassifier):
    """`MLPClassifier` com gradiente em lote completo: batch_size = n do treino, definido no fit
    (passar um número maior que n gera aviso e é cortado; fixar no construtor dependeria do fold)."""

    def fit(self, X, y):
        self.batch_size = X.shape[0]
        return super().fit(X, y)


class _GaussianNBDenso(SkGaussianNB):
    """`GaussianNB` não aceita matriz esparsa: converte para densa (atenção à memória no TF-IDF)."""

    def fit(self, X, y, sample_weight=None):
        return super().fit(X.toarray() if issparse(X) else X, y, sample_weight)

    def predict_proba(self, X):
        return super().predict_proba(X.toarray() if issparse(X) else X)

    def predict(self, X):
        return super().predict(X.toarray() if issparse(X) else X)


def biblioteca(metodo: str, semente: int, lote: int, **params):
    if metodo == "knn":
        return KNeighborsClassifier(algorithm="brute", **params)
    if metodo == "decision_tree":
        # o sklearn sorteia a ordem dos atributos a cada nó (só importa nos empates)
        return DecisionTreeClassifier(random_state=semente, **params)
    if metodo == "logistic_regression":
        return SkLogisticRegression(solver="lbfgs", **params)
    if metodo == "mlp":
        params = {**params, "hidden_layer_sizes": tuple(params.get("hidden_layer_sizes", (100,)))}
        return _MLPLoteCompleto(solver="sgd", activation="logistic", learning_rate="constant",
                                momentum=0.0, nesterovs_momentum=False, early_stopping=False,
                                shuffle=False, random_state=semente, **params)
    if metodo == "naive_bayes":
        return _GaussianNBDenso(**params)
    raise ValueError(f"método desconhecido: {metodo!r}")


def propria(metodo: str, semente: int, lote: int, **params):
    if metodo == "knn":
        return scratch.KNN(batch_size=lote, **params)
    if metodo == "decision_tree":
        return scratch.DecisionTree(**params)
    if metodo == "logistic_regression":
        return scratch.LogisticRegression(**params)
    if metodo == "mlp":
        return scratch.MLP(random_state=semente, **params)
    if metodo == "naive_bayes":
        return scratch.GaussianNB(**params)
    raise ValueError(f"método desconhecido: {metodo!r}")


def construir(metodo: str, lado: str, semente: int, lote: int, **params):
    """Instancia o classificador de um dos lados com os hiperparâmetros dados."""
    if lado == "propria":
        return propria(metodo, semente, lote, **params)
    if lado == "biblioteca":
        return biblioteca(metodo, semente, lote, **params)
    raise ValueError(f"lado desconhecido: {lado!r} (use {LADOS})")


def tfidf(lado: str, lowercase=True, smooth_idf=True, sublinear_tf=False, norm="l2", min_df=1):
    if lado == "propria":
        return scratch.TfidfVectorizer(lowercase=lowercase, smooth_idf=smooth_idf,
                                       sublinear_tf=sublinear_tf, norm=norm, min_df=min_df)
    if lado == "biblioteca":
        return SkTfidf(token_pattern=TOKEN_PATTERN, lowercase=lowercase, smooth_idf=smooth_idf,
                       sublinear_tf=sublinear_tf, norm=norm, min_df=min_df, dtype=np.float64)
    raise ValueError(f"lado desconhecido: {lado!r} (use {LADOS})")
