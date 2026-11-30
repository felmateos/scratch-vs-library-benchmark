"""Etapa 02: um vetor por usuário de TREINO (média dos embeddings das postagens selecionadas), em cache.
Os embeddings do teste são gerados na etapa 05, a única que lê o teste. O modelo roda localmente:
nenhum texto sai da máquina."""

from bench import caminho, exigir, iniciar

cfg = iniciar()

import logging  # noqa: E402

from bench import data, representations  # noqa: E402

log = logging.getLogger("02")


def main():
    modelo = exigir(cfg, "embeddings.modelo")
    proc = caminho(cfg, "processed")
    usuarios, postagens = data.carregar(proc, "treino")
    X = representations.gerar_embeddings(postagens, usuarios["user_id"], modelo, cfg["embeddings"]["lote"],
                                         cfg["embeddings"]["dispositivo"], proc, "treino",
                                         prompt_name=cfg["embeddings"]["prompt_name"],
                                         threads=cfg["embeddings"]["threads"])
    log.info("embeddings de treino: %d usuários × %d dimensões (%s)", X.shape[0], X.shape[1], modelo)


if __name__ == "__main__":
    main()
