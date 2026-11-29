"""TF-IDF próprio, com as mesmas fórmulas do `TfidfVectorizer` do scikit-learn.

- `fit` só no treino: aprende vocabulário e IDF
- `transform` em qualquer conjunto: usa o vocabulário e o IDF do treino, ignora termos novos
- saída: matriz esparsa (n_docs, n_termos), pronta para os classificadores

Contraparte: `TfidfVectorizer(token_pattern=r"(?u)\\b\\w+\\b")` (ver `bench/library.py`); o padrão do
sklearn descarta tokens de uma letra, este aceita.
"""

import math
import re
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, diags


class TfidfVectorizer:
    def __init__(self, lowercase: bool = True, smooth_idf: bool = True,
                 sublinear_tf: bool = False, norm: str | None = "l2", min_df: int = 1) -> None:
        self.lowercase = lowercase
        self.smooth_idf = smooth_idf
        self.sublinear_tf = sublinear_tf
        self.norm = norm
        self.min_df = min_df   

        self.vocabulary_ = {}
        self.idf_ = None

    def _tokenize(self, text: str) -> list:
        if self.lowercase:
            text = text.lower()

        return re.findall(r"\w+", text)

    def _term_frequency(self, tokens: list) -> dict:
        tf = Counter(tokens)

        if self.sublinear_tf:
            tf = {word: 1 + math.log(count) for word, count in tf.items()}

        return tf

    def _document_frequency(self, corpus_tok: list) -> dict:
        df = Counter()

        for doc in corpus_tok:
            df.update(set(doc))

        return df

    def fit(self, corpus: list) -> "TfidfVectorizer":
        corpus_tok = [self._tokenize(doc) for doc in corpus]
        N = len(corpus_tok)

        df = self._document_frequency(corpus_tok)

        terms = sorted(word for word, freq in df.items() if freq >= self.min_df)
        self.vocabulary_ = {word: j for j, word in enumerate(terms)}

        df_array = np.array([df[word] for word in terms])

        if self.smooth_idf:
            self.idf_ = np.log((1 + N) / (1 + df_array)) + 1
        else:
            self.idf_ = np.log(N / df_array) + 1

        return self

    def transform(self, corpus: list) -> csr_matrix:
        rows, cols, vals = [], [], []

        for i, doc in enumerate(corpus):
            tf = self._term_frequency(self._tokenize(doc))

            for word, freq in tf.items():
                j = self.vocabulary_.get(word)

                if j is None:
                    continue

                rows.append(i)
                cols.append(j)
                vals.append(freq * self.idf_[j])

        X = csr_matrix((vals, (rows, cols)), shape=(len(corpus), len(self.vocabulary_)))

        if self.norm == "l2":
            norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())

            norms[norms == 0] = 1

            X = diags(1 / norms) @ X
        elif self.norm is not None:
            raise ValueError(f"norm não suportada: {self.norm}")

        return csr_matrix(X)

    def fit_transform(self, corpus: list) -> csr_matrix:
        return self.fit(corpus).transform(corpus)
