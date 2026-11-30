"""Leitura do corpus, seleção das N postagens de cada usuário (sorteadas ou as mais recentes) e folds.

Formato intermediário (o resto do pipeline só conhece este):
- postagens: DataFrame com `user_id` (str), `ordem` (int, posição cronológica da postagem no histórico
  do usuário: maior = mais recente), `texto` (str); uma linha por postagem
- usuários:  DataFrame com `user_id` (str), `rotulo` (0 = controle, 1 = diagnosticado), `divisao`
  ("treino" | "teste", a divisão oficial)

O único ponto que depende do formato dos arquivos do SetembroBR é `ler_corpus_bruto`.

Regras: nada aqui imprime texto de postagem; o teste só é lido com `permitir_teste=True` (etapa 05).
"""

import csv
import hashlib
import logging
import re
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ARQ_POSTAGENS = "postagens_{divisao}.parquet"
ARQ_USUARIOS = "usuarios.parquet"
ARQ_FOLDS = "folds.npz"

log = logging.getLogger(__name__)

# arquivos do SetembroBR v6: {train,test}_D_SetembroBR_v6.csv (diagnosticados) e
# {train,test}_D_c_SetembroBR_v6.csv (controles)
PADRAO_ARQUIVO = re.compile(r"^(train|test)_D(_c)?_SetembroBR_v\d+\.csv$")
SEPARADOR_POSTAGENS = " # "
DIVISOES = {"train": "treino", "test": "teste"}
ROTULOS = {"yes": 1, "no": 0}


SELECOES = ("aleatoria", "recentes")


def _sorteio(semente: int, user_id: str, n_validas: int, n: int) -> np.ndarray:
    """Posições (em ordem crescente) de `n` postagens sorteadas sem reposição. A semente de cada
    usuário depende só da global e do user_id: o sorteio não muda com a ordem dos arquivos, com as
    divisões lidas nem com os outros usuários."""
    rng = np.random.default_rng([semente, zlib.crc32(user_id.encode())])
    return np.sort(rng.choice(n_validas, size=n, replace=False))


def ler_corpus_bruto(dir_raw: Path, n_max: int | None = None, divisoes=("treino", "teste"),
                     selecao: str = "recentes", semente: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lê os CSVs do SetembroBR e devolve (postagens, usuários) no formato acima.

    Cada CSV (separador `;`, UTF-8 com BOM) tem uma linha por usuário: `User_ID`, `Diagnosed_YN`
    (yes/no) e `Text`, com o histórico inteiro de postagens separado por " # ", em ordem cronológica
    (a última é a mais recente). Não há datas: `ordem` é a posição no histórico.

    `n_max`: guarda só `n_max` postagens de cada usuário já na leitura (o histórico completo tem ~14
    milhões de postagens no treino); quem tem menos fica com todas. Postagens vazias são descartadas.
    `selecao`: "recentes" (as `n_max` últimas) ou "aleatoria" (`n_max` sorteadas entre as não vazias,
    sem reposição, com `semente`; mantidas em ordem cronológica).
    `divisoes`: quais divisões ler (o piloto lê só o treino).
    """
    if selecao not in SELECOES:
        raise ValueError(f"selecao deve ser uma de {SELECOES}")
    if selecao == "aleatoria" and n_max is not None and semente is None:
        raise ValueError("selecao='aleatoria' precisa de semente")
    csv.field_size_limit(sys.maxsize)          # um usuário inteiro cabe num campo só
    arquivos = sorted(p for p in Path(dir_raw).iterdir() if PADRAO_ARQUIVO.match(p.name)
                      and DIVISOES[PADRAO_ARQUIVO.match(p.name).group(1)] in divisoes)
    if not arquivos:
        raise FileNotFoundError(f"nenhum CSV do SetembroBR em {dir_raw}")

    postagens, usuarios = [], []
    total_postagens, vazias = 0, 0
    hashes = Counter()
    for arq in arquivos:
        divisao_arq, controle = PADRAO_ARQUIVO.match(arq.name).group(1, 2)
        rotulo_arq = 0 if controle else 1
        with open(arq, encoding="utf-8-sig", newline="") as f:
            leitor = csv.reader(f, delimiter=";")
            cabecalho = next(leitor)
            if cabecalho != ["User_ID", "Diagnosed_YN", "Text"]:
                raise ValueError(f"{arq.name}: cabeçalho inesperado {cabecalho}")
            for linha in leitor:
                if not linha:                       # linhas em branco entre os usuários
                    continue
                user_id, diag, texto = linha
                rotulo = ROTULOS[diag.strip().lower()]
                if rotulo != rotulo_arq:
                    raise ValueError(f"{arq.name}: rótulo {diag!r} não confere com o arquivo")
                hashes[hashlib.sha1(texto.encode()).hexdigest()] += 1
                historico = texto.split(SEPARADOR_POSTAGENS)
                total_postagens += len(historico)
                if selecao == "recentes":
                    inicio = 0 if n_max is None else max(0, len(historico) - n_max)
                    candidatas = [(pos, historico[pos].strip()) for pos in range(inicio, len(historico))]
                    vazias += sum(1 for _, p in candidatas if not p)
                    escolhidas = [(pos, p) for pos, p in candidatas if p]
                else:
                    validas = [(pos, p.strip()) for pos, p in enumerate(historico) if p.strip()]
                    vazias += len(historico) - len(validas)
                    escolhidas = validas
                    if n_max is not None and len(validas) > n_max:
                        escolhidas = [validas[i] for i in _sorteio(semente, user_id, len(validas), n_max)]
                postagens += [(user_id, pos, p) for pos, p in escolhidas]
                usuarios.append((user_id, rotulo, DIVISOES[divisao_arq]))

    log.info("SetembroBR: %d arquivos, %d usuários, %d postagens no histórico completo; seleção: %s",
             len(arquivos), len(usuarios), total_postagens, selecao)
    if vazias:
        log.info("postagens vazias descartadas: %d", vazias)
    repetidos = sum(c - 1 for c in hashes.values() if c > 1)
    if repetidos:
        log.warning("%d usuários com histórico idêntico ao de outro usuário (mantidos, como na divisão oficial)",
                    repetidos)
    return (pd.DataFrame(postagens, columns=["user_id", "ordem", "texto"]),
            pd.DataFrame(usuarios, columns=["user_id", "rotulo", "divisao"]))


def validar(postagens: pd.DataFrame, usuarios: pd.DataFrame) -> None:
    faltando = {"user_id", "ordem", "texto"} - set(postagens.columns)
    faltando |= {"user_id", "rotulo", "divisao"} - set(usuarios.columns)
    if faltando:
        raise ValueError(f"colunas faltando no formato intermediário: {sorted(faltando)}")
    if usuarios["user_id"].duplicated().any():
        raise ValueError("user_id repetido na tabela de usuários")
    if not set(usuarios["divisao"]) <= {"treino", "teste"}:
        raise ValueError("divisao deve ser 'treino' ou 'teste'")
    if not set(usuarios["rotulo"]) <= {0, 1}:
        raise ValueError("rotulo deve ser 0 ou 1")
    sem_usuario = ~postagens["user_id"].isin(usuarios["user_id"])
    if sem_usuario.any():
        raise ValueError(f"{int(sem_usuario.sum())} postagens de usuários fora da tabela de usuários")


def selecionar_postagens(postagens: pd.DataFrame, n: int) -> pd.DataFrame:
    """As `n` postagens mais recentes (maior `ordem`) de cada usuário, em ordem cronológica.
    Determinístico, sem sorteio (ordenação estável). Depois de `ler_corpus_bruto(n_max=n)` não descarta
    nada (cada usuário já tem no máximo `n`); serve para usar um N menor que o lido (piloto)."""
    ordenadas = postagens.reset_index(drop=True)
    ordenadas = ordenadas.sort_values(["user_id", "ordem"], ascending=[True, False], kind="stable")
    selecionadas = ordenadas.groupby("user_id", sort=False).head(n)
    return selecionadas.sort_values(["user_id", "ordem"], kind="stable").reset_index(drop=True)


def documentos(postagens: pd.DataFrame, ids, separador: str = "\n") -> list[str]:
    """Um documento por usuário (as postagens selecionadas juntas), na ordem de `ids`."""
    por_usuario = postagens.groupby("user_id", sort=False)["texto"].agg(separador.join)
    return por_usuario.reindex(list(ids)).fillna("").tolist()


def salvar_processado(dir_proc: Path, selecionadas: pd.DataFrame, usuarios: pd.DataFrame) -> None:
    usuarios.to_parquet(dir_proc / ARQ_USUARIOS, index=False)
    for divisao in ("treino", "teste"):
        ids = usuarios.loc[usuarios["divisao"] == divisao, "user_id"]
        selecionadas[selecionadas["user_id"].isin(ids)].to_parquet(
            dir_proc / ARQ_POSTAGENS.format(divisao=divisao), index=False)


def carregar(dir_proc: Path, divisao: str = "treino", permitir_teste: bool = False):
    """(usuários, postagens) de uma divisão. Usuários em ordem de user_id: é a ordem das linhas de X."""
    if divisao == "teste" and not permitir_teste:
        raise PermissionError("o conjunto de teste oficial só é lido na etapa 05")
    usuarios = pd.read_parquet(dir_proc / ARQ_USUARIOS)
    usuarios = usuarios[usuarios["divisao"] == divisao].sort_values("user_id").reset_index(drop=True)
    postagens = pd.read_parquet(dir_proc / ARQ_POSTAGENS.format(divisao=divisao))
    return usuarios, postagens


def gerar_folds(y: np.ndarray, n_folds: int, semente: int) -> list[tuple[np.ndarray, np.ndarray]]:
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=semente)
    return list(skf.split(np.zeros(len(y)), y))


def salvar_folds(dir_proc: Path, folds, ids) -> None:
    arrays = {"user_id": np.asarray(ids, dtype=str)}
    for k, (tr, va) in enumerate(folds):
        arrays[f"treino_{k}"] = tr
        arrays[f"validacao_{k}"] = va
    np.savez(dir_proc / ARQ_FOLDS, **arrays)


def carregar_folds(dir_proc: Path, ids) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds gravados pela etapa 01, os mesmos para os dois lados. Confere que a ordem dos usuários
    é a mesma de quando foram gerados (os índices se referem a ela)."""
    z = np.load(dir_proc / ARQ_FOLDS)
    if not np.array_equal(z["user_id"], np.asarray(ids, dtype=str)):
        raise ValueError("a ordem dos usuários de treino mudou desde que os folds foram gerados: rode a etapa 01")
    n_folds = sum(1 for k in z.files if k.startswith("treino_"))
    return [(z[f"treino_{k}"], z[f"validacao_{k}"]) for k in range(n_folds)]
