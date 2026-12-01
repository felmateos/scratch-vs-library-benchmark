"""Maquinário do experimento: estatística, busca, dados e fábricas dos dois lados."""

import numpy as np
import pandas as pd
import pytest

from bench import data, library, search, statistics


# --- estatística -----------------------------------------------------------------------------------

def test_holm_valores_conhecidos():
    np.testing.assert_allclose(statistics.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])


def test_holm_nunca_passa_de_um():
    assert statistics.holm([0.6, 0.9]).max() <= 1


def test_bootstrap_lados_iguais_da_diferenca_zero():
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    r = statistics.bootstrap_pareado_f1(y, p, p, n_bootstrap=500, semente=0)
    assert r["diferenca"] == 0
    assert np.all(r["bootstrap"] == 0)


def test_bootstrap_diferenca_observada_e_reprodutivel():
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(1)
    y, a, b = rng.integers(0, 2, 300), rng.integers(0, 2, 300), rng.integers(0, 2, 300)
    r1 = statistics.bootstrap_pareado_f1(y, a, b, n_bootstrap=1000, semente=7)
    r2 = statistics.bootstrap_pareado_f1(y, a, b, n_bootstrap=1000, semente=7)
    assert r1["diferenca"] == pytest.approx(f1_score(y, a) - f1_score(y, b))
    np.testing.assert_array_equal(r1["bootstrap"], r2["bootstrap"])


def test_tost_consistente_com_ic_de_90():
    rng = np.random.default_rng(2)
    for centro in [0.0, 0.01, 0.03]:
        difs = rng.normal(centro, 0.01, 20_000)
        lo, hi = statistics.ic_percentil(difs, 0.90)
        dentro = (lo > -0.02) and (hi < 0.02)
        assert (statistics.tost_bootstrap(difs, 0.02)["p"] < 0.05) == dentro


def test_mcnemar():
    y = np.array([1, 1, 1, 1, 0, 0])
    a = np.array([1, 1, 1, 1, 0, 0])        # acerta tudo
    b = np.array([0, 0, 0, 1, 0, 0])        # erra 3
    r = statistics.mcnemar(y, a, b)
    assert (r["so_propria_acerta"], r["so_biblioteca_acerta"]) == (3, 0)
    assert r["p"] == pytest.approx(0.25)
    assert r["concordancia"] == pytest.approx(0.5)


def test_razao_de_tempos():
    r = statistics.bootstrap_razao_tempos([2.0, 2.1, 1.9], [1.0, 1.05, 0.95], 1000, 0, 0.9)
    assert r["razao"] == pytest.approx(2.0)
    assert r["ic_inf"] <= 2.0 <= r["ic_sup"]


def test_padronizar_usa_so_o_treino():
    from bench import representations
    rng = np.random.default_rng(0)
    X_tr, X_ap = rng.normal(5, 0.01, (50, 3)), rng.normal(5, 0.01, (10, 3))
    X_tr[:, 2] = 1.0                                                   # dimensão constante
    A, B = representations.padronizar(X_tr, X_ap)
    np.testing.assert_allclose(A[:, :2].mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(A[:, :2].std(0), 1)
    np.testing.assert_array_equal(A[:, 2], 0)
    np.testing.assert_allclose(B, (X_ap - X_tr.mean(0)) / np.where(X_tr.std(0) == 0, 1, X_tr.std(0)))


# --- busca -----------------------------------------------------------------------------------------

def test_configuracoes_na_ordem_do_grid():
    cfgs = search.configuracoes({"a": [1, 2], "b": ["x", "y"]})
    assert cfgs == [{"a": 1, "b": "x"}, {"a": 1, "b": "y"}, {"a": 2, "b": "x"}, {"a": 2, "b": "y"}]


def test_melhor_configuracao_desempata_pela_primeira():
    df = pd.DataFrame({"config_id": [0, 0, 1, 1, 2, 2], "fold": [0, 1] * 3,
                       "f1": [0.5, 0.7, 0.6, 0.6, 0.4, 0.4],
                       "params": ['{"k": 1}'] * 2 + ['{"k": 2}'] * 2 + ['{"k": 3}'] * 2})
    cid, params, f1 = search.melhor_configuracao(df)
    assert (cid, params, f1) == (0, {"k": 1}, pytest.approx(0.6))


@pytest.mark.parametrize("metodo", ["knn", "decision_tree"])
def test_busca_mesmo_resultado_nos_dois_lados(continuo, metodo):
    X, y, _ = continuo
    folds = data.gerar_folds(y, 3, semente=0)
    dados = [(X[tr], y[tr], X[va], y[va]) for tr, va in folds]
    grade = {"knn": {"n_neighbors": [3, 7]}, "decision_tree": {"max_depth": [2, 4]}}[metodo]
    r = {lado: search.busca_em_grade(metodo, lado, grade, {}, dados, semente=0, lote=100) for lado in library.LADOS}
    assert len(r["propria"]) == 2 * 3
    # dados contínuos: sem empates no K-NN; na árvore, rasa, também não aparecem
    np.testing.assert_allclose(r["propria"]["f1"], r["biblioteca"]["f1"])


def test_busca_em_paralelo_igual_a_sequencial(continuo):
    X, y, _ = continuo
    dados = [(X[tr], y[tr], X[va], y[va]) for tr, va in data.gerar_folds(y, 3, semente=0)]
    grade = {"max_depth": [2, 4]}
    seq = search.busca_em_grade("decision_tree", "propria", grade, {}, dados, semente=0, lote=100)
    par = search.busca_em_grade("decision_tree", "propria", grade, {}, dados, semente=0, lote=100, n_jobs=2)
    cols = ["config_id", "fold", "f1", "auc_roc"]
    pd.testing.assert_frame_equal(seq[cols], par[cols])


def test_lado_desconhecido():
    with pytest.raises(ValueError):
        library.construir("knn", "outro", 0, 100)


# --- dados -----------------------------------------------------------------------------------------

@pytest.fixture
def corpus_sintetico():
    postagens = pd.DataFrame({
        "user_id": ["u1"] * 4 + ["u2"] * 2,
        "ordem": [0, 3, 1, 2, 1, 0],
        "texto": ["a", "b", "c", "d", "e", "f"],
    })
    usuarios = pd.DataFrame({"user_id": ["u1", "u2"], "rotulo": [1, 0], "divisao": ["treino", "teste"]})
    return postagens, usuarios


def test_selecao_das_n_mais_recentes(corpus_sintetico):
    postagens, usuarios = corpus_sintetico
    data.validar(postagens, usuarios)
    sel = data.selecionar_postagens(postagens, 2)
    # as duas de maior `ordem`, em ordem cronológica
    assert sel[sel["user_id"] == "u1"]["texto"].tolist() == ["d", "b"]
    assert sel[sel["user_id"] == "u2"]["texto"].tolist() == ["f", "e"]


def test_documentos_na_ordem_dos_ids(corpus_sintetico):
    postagens, _ = corpus_sintetico
    sel = data.selecionar_postagens(postagens, 2)
    assert data.documentos(sel, ["u2", "u1", "u3"], " ") == ["f e", "d b", ""]


def _csv_setembro(caminho, linhas):
    # mesmo formato do SetembroBR v6: BOM, `;`, linha em branco entre usuários, Text entre aspas
    corpo = "User_ID;Diagnosed_YN;Text\n\n" + "\n\n".join(f'{u};{d};"{t}"' for u, d, t in linhas) + "\n"
    caminho.write_text(corpo, encoding="utf-8-sig")


def test_leitor_do_setembro(tmp_path):
    _csv_setembro(tmp_path / "train_D_SetembroBR_v6.csv", [("D_1", "yes", "p1 # p2; com ponto e vírgula # p3")])
    _csv_setembro(tmp_path / "train_D_c_SetembroBR_v6.csv", [("CD_1", "no", "q1 #  # q2")])
    _csv_setembro(tmp_path / "test_D_c_SetembroBR_v6.csv", [("CD_2", "no", "r1")])
    (tmp_path / "outro.csv").write_text("ignorado")

    postagens, usuarios = data.ler_corpus_bruto(tmp_path)
    data.validar(postagens, usuarios)
    assert usuarios.set_index("user_id").to_dict("index") == {
        "D_1": {"rotulo": 1, "divisao": "treino"}, "CD_1": {"rotulo": 0, "divisao": "treino"},
        "CD_2": {"rotulo": 0, "divisao": "teste"}}
    d1 = postagens[postagens["user_id"] == "D_1"]
    assert d1["texto"].tolist() == ["p1", "p2; com ponto e vírgula", "p3"]
    assert d1["ordem"].tolist() == [0, 1, 2]
    assert postagens[postagens["user_id"] == "CD_1"]["texto"].tolist() == ["q1", "q2"]   # vazia descartada

    # só as divisões pedidas (o piloto lê só o treino)
    _, so_treino = data.ler_corpus_bruto(tmp_path, divisoes=("treino",))
    assert set(so_treino["divisao"]) == {"treino"}

    # n_max corta já na leitura, ficando com as últimas
    postagens, _ = data.ler_corpus_bruto(tmp_path, n_max=2)
    assert postagens[postagens["user_id"] == "D_1"]["texto"].tolist() == ["p2; com ponto e vírgula", "p3"]


def test_leitor_com_sorteio(tmp_path):
    hist = " # ".join(f"p{i}" for i in range(30))
    _csv_setembro(tmp_path / "train_D_SetembroBR_v6.csv", [("D_1", "yes", hist), ("D_2", "yes", hist)])
    _csv_setembro(tmp_path / "train_D_c_SetembroBR_v6.csv", [("CD_1", "no", "q1 #  # q2")])
    ler = lambda **kw: data.ler_corpus_bruto(tmp_path, n_max=5, selecao="aleatoria", **kw)[0]  # noqa: E731
    a, b = ler(semente=1), ler(semente=1)
    pd.testing.assert_frame_equal(a, b)                                     # reproduzível
    d1, d2 = (a[a["user_id"] == u] for u in ("D_1", "D_2"))
    assert len(d1) == 5 and d1["ordem"].is_monotonic_increasing             # N, em ordem cronológica
    assert d1["texto"].tolist() == [f"p{i}" for i in d1["ordem"]]
    assert d1["ordem"].tolist() != d2["ordem"].tolist()                     # sorteio por usuário
    assert a[a["user_id"] == "CD_1"]["texto"].tolist() == ["q1", "q2"]      # menos que N: todas, sem vazias
    # o sorteio de um usuário não depende dos outros arquivos
    (tmp_path / "train_D_c_SetembroBR_v6.csv").unlink()
    so_d = ler(semente=1)
    assert so_d[so_d["user_id"] == "D_1"]["ordem"].tolist() == d1["ordem"].tolist()
    with pytest.raises(ValueError):
        data.ler_corpus_bruto(tmp_path, n_max=5, selecao="aleatoria")       # sem semente


def test_leitor_rejeita_rotulo_trocado(tmp_path):
    _csv_setembro(tmp_path / "train_D_c_SetembroBR_v6.csv", [("CD_1", "yes", "q1")])
    with pytest.raises(ValueError):
        data.ler_corpus_bruto(tmp_path)


def test_teste_so_com_permissao(tmp_path, corpus_sintetico):
    postagens, usuarios = corpus_sintetico
    data.salvar_processado(tmp_path, postagens, usuarios)
    with pytest.raises(PermissionError):
        data.carregar(tmp_path, "teste")
    usu, _ = data.carregar(tmp_path, "teste", permitir_teste=True)
    assert usu["user_id"].tolist() == ["u2"]


def test_folds_gravados_e_lidos(tmp_path):
    y = np.array([0, 1] * 10)
    ids = [f"u{i:02d}" for i in range(20)]
    folds = data.gerar_folds(y, 4, semente=0)
    data.salvar_folds(tmp_path, folds, ids)
    lidos = data.carregar_folds(tmp_path, ids)
    for (a, b), (c, d) in zip(folds, lidos):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)
    with pytest.raises(ValueError):
        data.carregar_folds(tmp_path, ids[::-1])
