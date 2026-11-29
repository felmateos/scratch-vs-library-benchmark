"""Representações de texto.

- TF-IDF: ajustado DENTRO de cada fold (no treino do fold, aplicado na validação). Cada lado usa o
  seu TF-IDF; a etapa 03 confere que os dois dão a mesma matriz.
- Embeddings: um vetor por usuário (média dos vetores das postagens), gerados uma vez por um modelo
  pré-treinado rodando localmente, e usados pelos dois lados. Ficam em cache em data/processed/.
"""

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bench import library


def tfidf(lado: str, docs_treino: list[str], docs_aplicar: list[str], **params):
    """Ajusta no treino e aplica nos dois conjuntos. Devolve (X_treino, X_aplicar, tempos)."""
    vec = library.tfidf(lado, **params)
    t0 = time.perf_counter()
    X_tr = vec.fit_transform(docs_treino)
    t1 = time.perf_counter()
    X_ap = vec.transform(docs_aplicar)
    t2 = time.perf_counter()
    return X_tr, X_ap, {"fit_transform": t1 - t0, "transform": t2 - t1, "n_termos": X_tr.shape[1]}


def _arquivo_cache(dir_proc: Path, modelo: str, divisao: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", modelo)
    return dir_proc / f"embeddings_{slug}_{divisao}.npz"


def gerar_embeddings(postagens: pd.DataFrame, ids, modelo: str, lote: int, dispositivo: str,
                     dir_proc: Path, divisao: str) -> np.ndarray:
    """Média dos embeddings das postagens de cada usuário, na ordem de `ids`. Usa o cache se existir."""
    arq = _arquivo_cache(dir_proc, modelo, divisao)
    ids = np.asarray(ids, dtype=str)
    if arq.exists():
        z = np.load(arq)
        if np.array_equal(z["user_id"], ids):
            return z["X"]

    from sentence_transformers import SentenceTransformer   # importado só aqui: é pesado

    st = SentenceTransformer(modelo, device=dispositivo)
    vetores = st.encode(postagens["texto"].tolist(), batch_size=lote, show_progress_bar=False,
                        convert_to_numpy=True)
    por_usuario = pd.DataFrame(vetores).groupby(postagens["user_id"].to_numpy()).mean()
    X = por_usuario.reindex(ids).to_numpy(dtype=np.float64)
    if np.isnan(X).any():
        raise ValueError("há usuários sem nenhuma postagem selecionada")
    np.savez(arq, X=X, user_id=ids)
    return X


def carregar_embeddings(dir_proc: Path, modelo: str, divisao: str, ids) -> np.ndarray:
    arq = _arquivo_cache(dir_proc, modelo, divisao)
    if not arq.exists():
        raise FileNotFoundError(f"{arq.name} não existe: rode a etapa 02 (treino) ou a 05 (teste)")
    z = np.load(arq)
    if not np.array_equal(z["user_id"], np.asarray(ids, dtype=str)):
        raise ValueError(f"{arq.name} foi gerado para outro conjunto de usuários: apague e gere de novo")
    return z["X"]
