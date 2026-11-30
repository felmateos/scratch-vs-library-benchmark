"""Etapa 01: lê o SetembroBR em data/raw/, seleciona N postagens de cada usuário
(sorteadas ou as mais recentes, conforme `dados.selecao`) e
grava os folds estratificados do treino (lidos pelos dois lados nas etapas seguintes)."""

from bench import caminho, exigir, iniciar, semente

cfg = iniciar()

import logging  # noqa: E402

from bench import data  # noqa: E402

log = logging.getLogger("01")


def main():
    n = exigir(cfg, "dados.n_postagens")
    raw, proc = caminho(cfg, "raw"), caminho(cfg, "processed")

    postagens, usuarios = data.ler_corpus_bruto(raw, n_max=n, selecao=cfg["dados"]["selecao"],
                                                semente=semente(cfg, "postagens"))
    data.validar(postagens, usuarios)
    for divisao, grupo in usuarios.groupby("divisao"):
        log.info("%s: %d usuários, %.1f%% positivos", divisao, len(grupo), 100 * grupo["rotulo"].mean())

    selecionadas = data.selecionar_postagens(postagens, n)
    por_usuario = selecionadas.groupby("user_id").size()
    log.info("N = %d (%s): %d postagens selecionadas; por usuário: mediana %d, mínimo %d",
             n, cfg["dados"]["selecao"], len(selecionadas), por_usuario.median(), por_usuario.min())
    sem_postagem = (~usuarios["user_id"].isin(por_usuario.index)).sum()
    if sem_postagem:
        log.warning("%d usuários sem nenhuma postagem", sem_postagem)

    data.salvar_processado(proc, selecionadas, usuarios)

    treino = usuarios[usuarios["divisao"] == "treino"].sort_values("user_id")
    folds = data.gerar_folds(treino["rotulo"].to_numpy(), cfg["validacao"]["n_folds"], semente(cfg, "folds"))
    data.salvar_folds(proc, folds, treino["user_id"])
    for k, (tr, va) in enumerate(folds):
        log.info("fold %d: %d treino, %d validação, %.1f%% positivos na validação",
                 k, len(tr), len(va), 100 * treino["rotulo"].to_numpy()[va].mean())


if __name__ == "__main__":
    main()
