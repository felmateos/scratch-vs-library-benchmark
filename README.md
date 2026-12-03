<a name="readme-top"></a>

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![MIT License][license-shield]][license-url]
[![LinkedIn][linkedin-shield]][linkedin-url]

<br />
<div align="center">
    <a href="https://github.com/felmateos/scratch-vs-library-benchmark">
        <img src="images/performance.png" alt="Logo" width="80" height="80">
    </a>
  <h3 align="center">Scratch vs. Library: métodos clássicos de AM do zero contra o scikit-learn</h3>

  <p align="center">
    Implementações próprias de TF-IDF, K-NN, árvore de decisão, regressão logística, MLP e Naive Bayes, comparadas com o scikit-learn em desempenho (equivalência estatística) e em tempo, na detecção de depressão no SetembroBR
    <br />
    <br />
    <a href="https://github.com/felmateos/scratch-vs-library-benchmark/issues">Report Bug</a>
    ·
    <a href="https://github.com/felmateos/scratch-vs-library-benchmark/issues">Request Feature</a>
  </p>
</div>

---

## 📌 Contexto Geral

Este repositório é um trabalho da disciplina de Aprendizado de Máquina. Ele implementa do zero, só com NumPy e SciPy, os métodos clássicos vistos em aula e compara cada um com a contraparte do [scikit-learn](https://scikit-learn.org/). O objetivo é exercitar o conteúdo, não propor um método novo. Para cada método e cada representação de texto, a pergunta é:

> A implementação própria tem desempenho equivalente ao da biblioteca, e quanto ela custa a mais em tempo?

| | Implementação própria | Contraparte da biblioteca |
|---|---|---|
| Representação | TF-IDF | `TfidfVectorizer` |
| Classificador | K-NN | `KNeighborsClassifier(algorithm="brute")` |
| Classificador | Árvore de decisão (CART) | `DecisionTreeClassifier` |
| Classificador | Regressão logística (L2) | `LogisticRegression(solver="lbfgs")` |
| Classificador | MLP (uma camada oculta) | `MLPClassifier(solver="sgd")`, em lote completo |
| Classificador | Naive Bayes gaussiano | `GaussianNB` |

Os classificadores são avaliados sobre duas representações: **TF-IDF** e ***sentence embeddings***. Os embeddings vêm de um modelo pré-treinado. São gerados uma vez e usados pelos dois lados, então não entram na comparação.

Para a comparação ser justa, o protocolo é idêntico dos dois lados: os mesmos dados, os mesmos folds, o mesmo grid de hiperparâmetros, o mesmo procedimento de busca, a mesma semente e a mesma regra de decisão (argmax de `predict_proba`).

---

## 🗃️ Hierarquia do Projeto

```bash
scratch-vs-library-benchmark/
├── configs/
│   ├── experimento.yaml        # semente, N, min_df, folds, embeddings, margem δ, repetições, threads
│   └── grades.yaml             # grid de cada método (o mesmo para as duas implementações)
│
├── src/
│   ├── scratch/                # implementações próprias (só NumPy/SciPy, nada de scikit-learn)
│   │   ├── tfidf.py
│   │   ├── knn.py
│   │   ├── decision_tree.py
│   │   ├── logistic_regression.py
│   │   ├── mlp.py
│   │   └── naive_bayes.py
│   └── bench/                  # maquinário do experimento, compartilhado pelos dois lados
│       ├── library.py          # contraparte da biblioteca de cada método, com os parâmetros alinhados
│       ├── data.py             # leitura do SetembroBR, seleção das N postagens e folds
│       ├── representations.py  # TF-IDF ajustado no fold; embeddings em cache e padronização
│       ├── search.py           # busca em grade (uma função para os dois lados, com --jobs)
│       ├── timing.py           # medição de tempo e registro do ambiente
│       ├── metrics.py          # F1, precisão, revocação, acurácia, AUC-ROC
│       └── statistics.py       # bootstrap pareado, TOST, McNemar, Holm
│
├── scripts/                    # uma etapa do pipeline por script
│   ├── 00_piloto_tempo.py      # tempo da árvore por N e min_df
│   ├── 01_preparar_dados.py
│   ├── 02_gerar_embeddings.py
│   ├── 03_verificar_tfidf.py
│   ├── 04_busca_em_grade.py
│   ├── 05_avaliacao_final.py
│   ├── 06_analise.py
│   └── 07_curva_de_escala.py
│
├── notebooks/                  # desenvolvimento das implementações (sem saídas, só dados de brinquedo)
├── tests/                      # testes de paridade de cada componente com o scikit-learn
├── data/                       # fora do git
│   ├── raw/                    # arquivos do SetembroBR, como recebidos
│   └── processed/              # postagens selecionadas, folds, embeddings
├── results/                    # fora do git: buscas, predições, tempos, tabelas, figuras
├── LICENSE
├── README.md
└── pyproject.toml              # dependências com versões fixadas
```

**Por que separar `scratch/` de `bench/`.** `scratch/` é o objeto da comparação e não pode importar o scikit-learn; um teste verifica isso. `bench/` é o protocolo e é comum aos dois lados. Assim, nenhuma diferença de procedimento consegue entrar pelo código do experimento.

**Interface comum.** As classes de `scratch/` expõem `fit(X, y)`, `predict_proba(X)` e `predict(X)`, e aceitam matriz densa (`numpy`) e esparsa (`scipy.sparse.csr_matrix`). Os hiperparâmetros usam os **mesmos nomes** da biblioteca (`n_neighbors`, `max_depth`, `C`...), para que `grades.yaml` sirva aos dois lados sem tradução. Os ajustes de que só a biblioteca precisa para ter o mesmo comportamento ficam em `bench/library.py`. São eles: `algorithm="brute"` no K-NN, e SGD em lote completo, sem momento e sem embaralhar no MLP.

---

## ⚡ Conjuntos de Dados

Nenhum dado é distribuído neste repositório. O SetembroBR contém dados de saúde mental e é usado sob os termos de seus autores.

| Corpus | Tarefa | Conteúdo | Acesso |
|---|---|---|---|
| **SetembroBR** v6 (Santos, de Oliveira e Paraboni, 2023) | classificação binária por usuário: diagnóstico de depressão autorrelatado × controle | histórico de publicações do Twitter, em português | solicitar aos autores |

O experimento usa a divisão oficial. O treino tem 10.776 usuários, dos quais 12,5% têm diagnóstico. O teste tem 2.696 usuários, 337 deles com diagnóstico. Cada usuário traz o histórico inteiro, com mediana de cerca de 1.300 publicações e 19,4 milhões no total. Para o experimento caber no tempo disponível, cada usuário é representado pelas suas **200 publicações mais recentes**.

Os arquivos ficam em `data/raw/`:

```bash
data/raw/
└── {train,test}_D{,_c}_SetembroBR_v6.csv    # _D: diagnosticados; _D_c: controles
```

---

## ⚙️ Projeto do Experimento

### Representações

- **TF-IDF:** unigramas, com `min_df = 20` (cerca de 25 mil termos) e normalização L2 por documento. É ajustado **dentro de cada fold** e é ele mesmo um dos objetos da comparação. A etapa 03 verifica se as duas implementações dão a mesma matriz (tolerância de 1e-10).
- **Embeddings:** [`tardellirs/colibri-embed-ptbr`](https://huggingface.co/tardellirs/colibri-embed-ptbr), uma destilação do EmbeddingGemma-300m para o português, com 768 dimensões. Usa o prompt `Classification`, roda localmente na GPU e representa cada usuário pela média dos vetores das suas publicações. Os vetores são **padronizados** por dimensão, com média e desvio estimados só no treino de cada fold. Sem isso, o MLP e a regressão logística por gradiente ficam presos no platô da prevalência, porque os vetores médios variam cerca de 0,007 por dimensão.

### Busca de hiperparâmetros

Validação cruzada estratificada em 5 folds, com os índices gravados em disco e lidos pelos dois lados. A busca escolhe a configuração de maior F1 médio; em caso de empate, vale a primeira na ordem do grid.

| Método | Grid |
|---|---|
| K-NN | `n_neighbors` ∈ {1, 5, 11, 21, 51} × `metric` ∈ {cosseno, euclidiana} × `weights` ∈ {uniforme, distância} |
| Árvore | `criterion` = gini × `max_depth` ∈ {5, 10, 20, ∞} × `min_samples_leaf` ∈ {1, 5, 20} |
| Regressão logística | `C` ∈ {0,01; 0,1; 1; 10; 100}, `max_iter` = 100.000 |
| MLP | `hidden_layer_sizes` ∈ {50, 100} × `alpha` ∈ {1e-4, 1e-2} × `learning_rate_init` ∈ {1, 5}, 2.000 épocas |
| Naive Bayes | `var_smoothing` ∈ {1e-9, 1e-7, 1e-5, 1e-3} |

O piloto de tempo (etapa 00) fixou *N* e `min_df` e levou o grid da árvore a usar só o critério gini, pelo custo da árvore própria no TF-IDF. O grid do MLP saiu de um diagnóstico na validação cruzada. Com `tol = 1e-4` e taxas de aprendizado ≤ 0,1, as duas redes paravam em menos de 130 épocas, no platô da prevalência, e previam a mesma probabilidade para todo usuário. Por isso o MLP treina um número fixo de épocas, com taxas maiores.

### Pipeline

| Etapa | Entrada | Saída |
|---|---|---|
| `00_piloto_tempo` | `data/raw/` (só treino) | vocabulário e tempo do TF-IDF e da árvore para cada (*N*, `min_df`) |
| `01_preparar_dados` | `data/raw/` | as *N* publicações mais recentes de cada usuário e os folds estratificados |
| `02_gerar_embeddings` | publicações selecionadas | um vetor por usuário de treino, em cache |
| `03_verificar_tfidf` | publicações selecionadas | confirmação de que os dois TF-IDFs dão a mesma matriz |
| `04_busca_em_grade` | folds e representações | métricas e tempos de cada (método, lado, configuração, fold) |
| `05_avaliacao_final` | melhor configuração de cada lado | retreino no treino inteiro; predições e tempos no teste, com *R* = 5 repetições |
| `06_analise` | saídas das etapas 04 e 05 | testes estatísticos, tabelas e figuras |
| `07_curva_de_escala` | melhor configuração | tempos em 10%, 25%, 50% e 100% do treino |

O conjunto de teste oficial é lido **uma única vez**, na etapa 05.

### Avaliação de desempenho

O que se pode exigir de cada método depende da natureza dele:

| Natureza | Métodos | O que se espera |
|---|---|---|
| Determinístico, sem empates | TF-IDF, Naive Bayes | resultado numericamente idêntico |
| Determinístico, com empates | K-NN, árvore | idêntico, exceto nos empates (vizinhos à mesma distância; divisões com o mesmo ganho, que a biblioteca desempata numa ordem sorteada) |
| Otimização iterativa | regressão logística, MLP | o mesmo objetivo; na regressão logística o otimizador é outro (gradiente com passo fixo × L-BFGS); no MLP, o mesmo SGD a partir dos mesmos pesos iniciais |

- **Principal: equivalência no teste.** É a diferença de F1 da classe positiva (própria − biblioteca), com intervalo de confiança por *bootstrap* pareado sobre os usuários de teste (10.000 reamostras). O par é **equivalente** se o IC de 90% couber em ±δ, com **δ = 0,02**. Isso corresponde ao TOST a 5%. A margem foi fixada antes da etapa 05: é menor que o erro de amostragem do próprio F1 no teste (337 positivos) e alcançável quando as implementações discordam em poucos usuários.
- **Comparações múltiplas:** correção de Holm sobre os p-valores do TOST (5 métodos × 2 representações).
- **Diagnósticos:** McNemar exato sobre as predições no teste e taxa de concordância; F1 das duas implementações em cada par (configuração, fold) da busca.
- **Métricas reportadas:** F1 da classe positiva (a principal, usada também na seleção), precisão, revocação, acurácia e AUC-ROC.

### Avaliação de tempo

- **O que se mede:** o `fit` e o `predict_proba`, separadamente; o TF-IDF à parte; e, na regressão logística e no MLP, o número de iterações.
- **Como:** com `time.perf_counter()`, uma execução de aquecimento descartada, 5 repetições e a mediana. Usa-se **uma única thread** em todas as bibliotecas numéricas (`threadpoolctl` e variáveis de ambiente), para comparar implementações, não paralelismo. As etapas 05 e 07 rodam sozinhas na máquina.
- **Como se compara:** pela razão `tempo_própria / tempo_biblioteca`, com IC por bootstrap sobre as repetições, em escala logarítmica. A curva de escala mostra se a diferença é um fator constante ou de complexidade.
- **Ambiente:** o processador, a memória e as versões de Python, NumPy, SciPy, scikit-learn e da BLAS ficam em `results/final/ambiente.json`.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## 📊 Resultados

### Validação cruzada (etapa 04)

F1 e AUC-ROC médios nos 5 folds, na melhor configuração de cada lado.

| Representação | Método | F1 própria | F1 biblioteca | AUC própria | AUC biblioteca |
|---|---|---|---|---|---|
| TF-IDF | K-NN | 0,200 | 0,200 | 0,537 | 0,537 |
| TF-IDF | Árvore | 0,244 | 0,244 | 0,543 | 0,580 |
| TF-IDF | Regressão logística | 0,127 | 0,323 | 0,800 | 0,792 |
| TF-IDF | MLP | 0,220 | 0,285 | 0,800 | 0,799 |
| TF-IDF | Naive Bayes | 0,277 | 0,277 | 0,627 | 0,626 |
| Embeddings | K-NN | 0,264 | 0,264 | 0,579 | 0,579 |
| Embeddings | Árvore | 0,250 | 0,247 | 0,585 | 0,588 |
| Embeddings | Regressão logística | 0,377 | 0,380 | 0,802 | 0,800 |
| Embeddings | MLP | 0,411 | 0,410 | 0,799 | 0,799 |
| Embeddings | Naive Bayes | 0,272 | 0,272 | 0,646 | 0,641 |

### Teste (etapas 05 e 06)

Diferença de F1 (própria − biblioteca) no teste oficial (2.696 usuários, 337 positivos), com IC de 90% por bootstrap pareado. O par é equivalente se o IC couber em ±0,02.

| Representação | Método | F1 própria | F1 biblioteca | ΔF1 [IC 90%] | AUC própria / bibl. | Conclusão |
|---|---|---|---|---|---|---|
| Embeddings | K-NN | 0,291 | 0,291 | 0,000 [0,000; 0,000] | 0,593 / 0,593 | equivalente |
| Embeddings | Naive Bayes | 0,274 | 0,274 | 0,000 [0,000; 0,000] | 0,639 / 0,640 | equivalente |
| Embeddings | Árvore | 0,267 | 0,273 | −0,006 [−0,032; 0,020] | 0,578 / 0,610 | inconclusivo |
| Embeddings | Regressão logística | 0,368 | 0,378 | −0,010 [−0,029; 0,007] | 0,800 / 0,797 | inconclusivo |
| Embeddings | MLP | 0,377 | 0,390 | −0,013 [−0,041; 0,014] | 0,783 / 0,784 | inconclusivo |
| TF-IDF | K-NN | 0,236 | 0,236 | 0,000 [0,000; 0,000] | 0,562 / 0,562 | equivalente |
| TF-IDF | Naive Bayes | 0,275 | 0,275 | 0,000 [0,000; 0,000] | 0,626 / 0,624 | equivalente |
| TF-IDF | Árvore | 0,233 | 0,273 | −0,040 [−0,075; −0,005] | 0,569 / 0,595 | diferente |
| TF-IDF | Regressão logística | 0,155 | 0,377 | −0,221 [−0,269; −0,172] | 0,806 / 0,809 | diferente |
| TF-IDF | MLP | 0,029 | 0,353 | −0,324 [−0,369; −0,278] | 0,804 / 0,802 | diferente |

Tempo do `fit` no treino inteiro e razão própria/biblioteca (uma medição por modelo, uma thread; Intel Core i9-14900KF):

| Representação | Método | `fit` própria | `fit` biblioteca | Razão `fit` | Razão `predict_proba` |
|---|---|---|---|---|---|
| TF-IDF | vetorizador | 3,8 s | 5,5 s | 0,69 | 1,03 (`transform`) |
| TF-IDF | K-NN | — | — | — | 1,47 |
| TF-IDF | Árvore | 182 s | 23 s | 7,8 | 3,3 |
| TF-IDF | Regressão logística | 1.038 s | 1,3 s | 776 | 0,40 |
| TF-IDF | MLP | 1.003 s | 957 s | 1,05 | 1,23 |
| TF-IDF | Naive Bayes | 2,4 s | 2,7 s | 0,88 | 1,16 |
| Embeddings | K-NN | — | — | — | 2,44 |
| Embeddings | Árvore | 18 s | 5,7 s | 3,2 | 0,91 |
| Embeddings | Regressão logística | 185 s | 4,5 s | 41 | 0,44 |
| Embeddings | MLP | 71 s | 64 s | 1,12 | 1,08 |
| Embeddings | Naive Bayes | 0,06 s | 0,06 s | 0,93 | 1,26 |

---

## 🔎 Análise dos Resultados

Na validação cruzada, K-NN, Naive Bayes e TF-IDF são idênticos dos dois lados. A árvore fica no mesmo F1, com configurações vencedoras diferentes por causa dos empates. Nos embeddings, a regressão logística e o MLP também empatam.

As duas discrepâncias de F1, a regressão logística e o MLP no TF-IDF, não aparecem no AUC, que é de 0,79 a 0,80 nos dois lados. As implementações ordenam os usuários da mesma forma, mas a regra de decisão com limiar 0,5, numa classe com 12,5% de positivos, converte pequenas diferenças na escala das probabilidades em grandes diferenças de F1:

- **Regressão logística própria:** atinge o limite de 100.000 iterações no TF-IDF. As probabilidades ficam comprimidas perto da prevalência, o que dá precisão de 0,73 e revocação de 0,07.
- **MLP:** com taxa de aprendizado 5, as probabilidades ficam em torno de 0,5. O F1 varia muito entre folds (desvio de 0,14 a 0,19), embora as duas redes partam dos mesmos pesos e façam o mesmo SGD.

No teste, **K-NN e Naive Bayes são equivalentes** nas duas representações, com predições idênticas às da biblioteca, e o TF-IDF próprio dá a mesma matriz. Os demais pares não têm erro de implementação, e o AUC é o mesmo dos dois lados em todos os métodos iterativos:

- **Inconclusivos (embeddings):** árvore, regressão logística e MLP ficam a menos de 0,014 da biblioteca, sem assimetria no McNemar (p ≥ 0,81). Mas o IC é mais largo que a margem: os dados não mostram diferença, e também não permitem afirmar equivalência a 0,02.
- **Árvore no TF-IDF:** as duas empataram na validação cruzada com configurações diferentes (profundidade 20 contra ilimitada). A própria prevê menos positivos, com F1 menor e acurácia maior. A diferença vem da seleção sob empates, não do algoritmo.
- **Regressão logística no TF-IDF:** a própria para no limite de 100.000 iterações, contra 84 do L-BFGS. Por iteração ela é até mais barata (10 ms contra 16 ms); a razão de 776× no tempo é o número de iterações.
- **MLP no TF-IDF:** mesma configuração, mesmos pesos iniciais e mesmo AUC, mas com taxa de aprendizado 5 o treino é instável e diferenças de arredondamento se amplificam. A rede própria prevê 0,2% de positivos e a da biblioteca, 6%.

Em tempo, as implementações custam o mesmo que a biblioteca quando o algoritmo é o mesmo (MLP, Naive Bayes, TF-IDF: 0,7× a 1,3×), de 1,5× a 8× quando dependem de laços em Python (árvore, inferência do K-NN) e até 776× quando o otimizador é mais ingênuo (regressão logística).

### Limitações

1. **Limiar fixo em 0,5:** com classes desbalanceadas, o F1 mede também a calibração. Um limiar escolhido na validação cruzada separaria discriminação de calibração, mas não foi adotado.
2. **Otimizador da regressão logística:** a implementação própria usa gradiente com passo fixo e não converge no TF-IDF com C = 100. A comparação mede o par (objetivo, otimizador), não só o modelo.
3. **Uma thread:** os tempos comparam implementações em condições iguais, não o desempenho que cada biblioteca alcançaria com paralelismo.
4. **Recorte do histórico:** 200 publicações mais recentes por usuário e `min_df = 20`, escolhidos por custo. As conclusões valem para esse recorte.
5. **Tempos de uma medição:** por prazo, cada modelo foi medido uma vez, sem aquecimento nem repetições, com sete processos simultâneos, e a curva de escala (etapa 07) não foi executada. Razões perto de 1× estão dentro do ruído; as de 3× ou mais são robustas a ele.
6. **Margem de equivalência:** com 337 positivos no teste, os intervalos ficaram mais largos que δ = 0,02 nos pares iterativos dos embeddings.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## 🚀 Como Reproduzir

### Git Clone

```bash
git clone https://github.com/felmateos/scratch-vs-library-benchmark.git
cd scratch-vs-library-benchmark
```

### Instalação das bibliotecas

Python 3.11 ou mais recente. As versões estão fixadas em `pyproject.toml`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pytest tests/
```

Para gerar os embeddings numa GPU com driver CUDA 12.x, troque o `torch` do PyPI, que é compilado para CUDA 13, pelo build `cu126`:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

### Acesso aos dados

Obtenha o SetembroBR com os autores e coloque os quatro CSVs em `data/raw/`, na estrutura indicada em **Conjuntos de Dados**.

### Execução

Todos os comandos partem da raiz do repositório. Os parâmetros ficam em `configs/`.

```bash
# 00 · piloto de tempo (opcional): escolhe N e min_df
python scripts/00_piloto_tempo.py --n 50 100 200 500 --min-df 50 20 10 5

# 01 a 03 · dados, embeddings e verificação do TF-IDF
python scripts/01_preparar_dados.py
python scripts/02_gerar_embeddings.py       # usa a GPU se houver (embeddings.dispositivo: auto)
python scripts/03_verificar_tfidf.py

# 04 · busca em grade, em paralelo (o F1 é o mesmo do sequencial; os tempos da busca ficam ruidosos)
python scripts/04_busca_em_grade.py --jobs 8

# 05 e 07 · avaliação final e curva de escala: sozinhas na máquina, pois os tempos entram na comparação
python scripts/05_avaliacao_final.py
python scripts/07_curva_de_escala.py

# 06 · análise
python scripts/06_analise.py
```

A etapa 04 aceita `--representacoes`, `--metodos` e `--lados` para refazer só uma parte da busca.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## 🛡️ Ética

O corpus foi usado sem redistribuição e sem envio a serviços externos: o modelo de embeddings roda localmente. Nenhum dado, CSV ou parquet é versionado, nenhum script imprime ou registra trechos de publicações (os logs trazem só contagens e métricas), e nenhuma publicação do SetembroBR é reproduzida neste repositório. Os modelos aqui descritos são instrumentos de pesquisa, não ferramentas de diagnóstico.

## 📚 Referências

- SANTOS, W. R. dos; DE OLIVEIRA, R. L.; PARABONI, I. SetembroBR: a social media corpus for depression and anxiety disorder prediction. *Language Resources and Evaluation*, 2023. DOI: [10.1007/s10579-022-09633-0](https://doi.org/10.1007/s10579-022-09633-0).
- PEDREGOSA, F. et al. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, v. 12, p. 2825–2830, 2011.
- VERA, H. S. et al. EmbeddingGemma: powerful and lightweight text representations. *arXiv*, 2025. [arXiv:2509.20354](https://arxiv.org/abs/2509.20354).
- SCHUIRMANN, D. J. A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics*, v. 15, n. 6, p. 657–680, 1987.
- HOLM, S. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, v. 6, n. 2, p. 65–70, 1979.
- MCNEMAR, Q. Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, v. 12, n. 2, p. 153–157, 1947.
- EFRON, B.; TIBSHIRANI, R. J. *An Introduction to the Bootstrap*. Chapman & Hall, 1993.

## 🤝 Contribuição

Contribuições são bem-vindas!
Sinta-se à vontade para propor melhorias, relatar problemas ou abrir pull requests.

## 📜 Licença

O código é licenciado sob a Licença MIT (ver `LICENSE`). O SetembroBR tem termos de uso próprios e não é distribuído aqui.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

[contributors-shield]: https://img.shields.io/github/contributors/felmateos/scratch-vs-library-benchmark.svg?style=for-the-badge
[contributors-url]: https://github.com/felmateos/scratch-vs-library-benchmark/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/felmateos/scratch-vs-library-benchmark.svg?style=for-the-badge
[forks-url]: https://github.com/felmateos/scratch-vs-library-benchmark/network/members
[stars-shield]: https://img.shields.io/github/stars/felmateos/scratch-vs-library-benchmark.svg?style=for-the-badge
[stars-url]: https://github.com/felmateos/scratch-vs-library-benchmark/stargazers
[issues-shield]: https://img.shields.io/github/issues/felmateos/scratch-vs-library-benchmark.svg?style=for-the-badge
[issues-url]: https://github.com/felmateos/scratch-vs-library-benchmark/issues
[license-shield]: https://img.shields.io/github/license/felmateos/scratch-vs-library-benchmark.svg?style=for-the-badge
[license-url]: https://github.com/felmateos/scratch-vs-library-benchmark/blob/main/LICENSE
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555
[linkedin-url]: https://linkedin.com/in/felmateos
