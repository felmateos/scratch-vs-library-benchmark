# scratch-vs-library-benchmark

Implementações próprias, escritas do zero, de métodos clássicos de aprendizado de máquina, comparadas com as contrapartes do [scikit-learn](https://scikit-learn.org/) em **desempenho** (as implementações se equiparam?) e em **tempo** (de treino e de inferência). Trabalho da disciplina de Aprendizado de Máquina; o objetivo é exercitar o conteúdo visto em aula, não propor um método novo.

## Propósito

Para cada método e cada representação de texto, a pergunta é:

> A implementação própria tem desempenho equivalente ao da implementação da biblioteca, e quanto ela custa a mais em tempo?

| | Implementação própria | Contraparte da biblioteca |
|---|---|---|
| Representação | TF-IDF | `TfidfVectorizer` |
| Classificador | K-NN | `KNeighborsClassifier(algorithm="brute")` |
| Classificador | Árvore de decisão (CART) | `DecisionTreeClassifier` |
| Classificador | Regressão logística (L2) | `LogisticRegression` |
| Classificador | MLP (uma camada oculta) | `MLPClassifier(solver="sgd")` |
| Classificador | Naive Bayes gaussiano | `GaussianNB` |

Os classificadores são avaliados sobre duas representações: **TF-IDF** e ***sentence embeddings***. Os embeddings vêm de um modelo pré-treinado, são gerados uma vez e usados pelos dois lados, então não entram na comparação.

Para a comparação ser justa, o protocolo é idêntico dos dois lados: os mesmos dados, os mesmos folds, o mesmo grid de hiperparâmetros, o mesmo procedimento de busca e a mesma semente.

## Dados

Tarefa: classificação binária, no nível do usuário, entre diagnosticados com depressão e controles, no **SetembroBR** ([Santos, de Oliveira e Paraboni, 2023](https://doi.org/10.1007/s10579-022-09633-0)), um corpus de postagens em português do Twitter. Usa-se a divisão oficial de treino (10.776 usuários, 12,5% positivos) e teste (2694 usuários).

**O corpus não está neste repositório.** O acesso é por solicitação aos autores. Os arquivos recebidos vão em `data/raw/` (ver [Como rodar](#como-rodar)).

Cada usuário traz o histórico inteiro de postagens (mediana de cerca de 1300). Para o experimento caber no tempo disponível, cada usuário é representado pelas suas *N* postagens mais recentes (`dados.selecao: aleatoria` sorteia *N* do histórico inteiro, com semente fixa), e o vocabulário do TF-IDF é limitado por `min_df` (frequência mínima de documento). Os valores ficam em `configs/experimento.yaml`.

## Estrutura do repositório

```
scratch-vs-library-benchmark/
├── README.md
├── LICENSE
├── pyproject.toml              dependências com versões fixadas
├── configs/
│   ├── experimento.yaml        semente, N, min_df, folds, margem δ, repetições de tempo, threads
│   └── grades.yaml             grid de cada método (o mesmo para as duas implementações)
├── src/
│   ├── scratch/                implementações próprias (só NumPy/SciPy, nada de scikit-learn)
│   │   ├── tfidf.py
│   │   ├── knn.py
│   │   ├── decision_tree.py
│   │   ├── logistic_regression.py
│   │   ├── mlp.py
│   │   └── naive_bayes.py
│   └── bench/                  maquinário do experimento, compartilhado pelos dois lados
│       ├── library.py          contraparte da biblioteca de cada método, com os parâmetros alinhados
│       ├── data.py             leitura do corpus e seleção das N postagens
│       ├── representations.py  TF-IDF ajustado dentro do fold; embeddings com cache
│       ├── search.py           busca em grade (uma função para os dois lados)
│       ├── timing.py           medição de tempo
│       ├── metrics.py          F1, precisão, revocação, acurácia, AUC-ROC
│       └── statistics.py       bootstrap pareado, TOST, McNemar, Holm
├── scripts/                    uma etapa do pipeline por script
│   ├── 00_piloto_tempo.py      (antes de tudo) tempo da árvore por N e min_df
│   ├── 01_preparar_dados.py
│   ├── 02_gerar_embeddings.py
│   ├── 03_verificar_tfidf.py
│   ├── 04_busca_em_grade.py
│   ├── 05_avaliacao_final.py
│   ├── 06_analise.py
│   └── 07_curva_de_escala.py   (opcional)
├── tests/                      testes de paridade de cada componente
├── data/                       (ignorado pelo git)
│   ├── raw/                    arquivos do SetembroBR, como recebidos
│   └── processed/              postagens selecionadas, folds, embeddings
└── results/                    (ignorado pelo git) escores, predições, tempos, tabelas, figuras
```

**Por que separar `scratch/` de `bench/`:** `scratch/` é o objeto da comparação e não pode importar o scikit-learn. `bench/` é o protocolo e é comum aos dois lados. Assim, nenhuma diferença de procedimento consegue entrar pelo código do experimento.

**Interface comum.** As classes de `scratch/` expõem `fit(X, y)`, `predict_proba(X)` e `predict(X)`, e aceitam matriz densa (`numpy`) e esparsa (`scipy.sparse.csr_matrix`). Os hiperparâmetros usam os **mesmos nomes** da biblioteca (`n_neighbors`, `max_depth`, `C`…), para que `grades.yaml` sirva aos dois lados sem tradução. Onde a biblioteca exige um ajuste para ter o mesmo comportamento (por exemplo, `algorithm="brute"` no K-NN, `solver="sgd"` com lote completo no MLP), o ajuste fica em `bench/library.py`.

## Pipeline

| Etapa | Entrada | Saída |
|---|---|---|
| `00_piloto_tempo` | `data/raw/` (só treino) | vocabulário, tempo do TF-IDF e do `fit` das árvores para cada (*N*, `min_df`), com a estimativa de tempo da busca em grade; serve para fixar *N* e `min_df` |
| `01_preparar_dados` | `data/raw/` as *N* postagens mais recentes de cada usuário; os índices dos folds estratificados (gravados em disco e lidos pelos dois lados) |
| `02_gerar_embeddings` | postagens selecionadas | um vetor por usuário (média dos vetores das postagens), em cache |
| `03_verificar_tfidf` | postagens selecionadas | confirmação de que o TF-IDF próprio e o da biblioteca dão a mesma matriz |
| `04_busca_em_grade` | folds e representações | F1 e tempos de cada (método, implementação, configuração, fold) |
| `05_avaliacao_final` | melhor configuração de cada lado | retreino no treino inteiro; predições e tempos no teste oficial, com *R* repetições |
| `06_analise` | saídas das etapas 04 e 05 | testes estatísticos, tabelas e figuras |
| `07_curva_de_escala` | melhor configuração | tempos em frações do treino (10%, 25%, 50%, 100%) |

O TF-IDF é ajustado **dentro de cada fold**: no treino do fold, e aplicado na validação. O conjunto de teste oficial é usado **uma única vez**, na etapa 05.

## Avaliação de desempenho

O que se pode exigir de cada método depende da natureza dele:

| Natureza | Métodos | O que se espera |
|---|---|---|
| Determinístico, sem empates | TF-IDF, Naive Bayes | resultado numericamente idêntico, verificado diretamente (`allclose`) |
| Determinístico, com empates | K-NN, árvore | idêntico, exceto onde há empate (vizinhos à mesma distância; divisões com o mesmo ganho, que a biblioteca desempata numa ordem sorteada) |
| Otimização iterativa | regressão logística, MLP | o mesmo objetivo, mas otimizadores e geradores aleatórios diferentes; a equivalência só pode ser avaliada pelo desempenho |

Comparações, para cada par (implementação própria × biblioteca) em cada representação:

- **Principal: equivalência no teste.** Diferença de F1 da classe positiva (própria − biblioteca), com intervalo de confiança por *bootstrap* pareado sobre os usuários de teste. O par é **equivalente** se o IC de 90% couber dentro de ±δ, o que corresponde ao TOST (dois testes unilaterais) a 5%. A margem δ é fixada em `configs/experimento.yaml` antes de rodar.
- **Correção para comparações múltiplas:** Holm sobre os p-valores do TOST (5 métodos × 2 representações).
- **Diagnóstico: McNemar** sobre as predições no teste (as discordâncias pendem para um lado?), mais a taxa de concordância.
- **Diagnóstico: escores da validação cruzada.** F1 das duas implementações em cada par (configuração, fold) da busca em grade, para ver se concordam em todo o grid.

Métricas reportadas: F1 da classe positiva (a principal, usada também na seleção de hiperparâmetros), precisão, revocação, acurácia e AUC-ROC.

## Avaliação de tempo

- **O que se mede:** o tempo de `fit` (treino) e o de `predict_proba` (inferência: total e por usuário), medidos separadamente; o TF-IDF à parte; e, na regressão logística e no MLP, o número de iterações até a parada.
- **Como:** `time.perf_counter()`, com uma execução de aquecimento descartada, *R* repetições e a mediana. **Uma única thread** em todas as bibliotecas numéricas (`threadpoolctl`), para comparar implementações, não paralelismo.
- **Como se compara:** a razão `tempo_própria / tempo_biblioteca`, com IC por bootstrap sobre as repetições, em gráficos com escala logarítmica. A curva de escala (etapa 07) mostra se a diferença é um fator constante ou de complexidade.
- **Ambiente:** o processador, a memória e as versões de Python, NumPy, SciPy, scikit-learn e da biblioteca BLAS são gravados junto com os resultados.

## Reprodutibilidade

- Uma semente global em `configs/experimento.yaml`, da qual derivam as sementes dos folds, da seleção de postagens e da inicialização do MLP.
- Os índices dos folds ficam gravados em disco, e os dois lados leem o mesmo arquivo.
- As versões das dependências estão fixadas em `pyproject.toml`.
- O tamanho do lote nas operações em blocos é fixo no config: lotes de tamanhos diferentes mudam a ordem das somas em ponto flutuante.
- Desempate determinístico nas implementações próprias: no K-NN, o menor índice de treino (ordenação estável); na árvore, o menor índice de atributo.

## Regras do repositório

- Nenhum dado, CSV ou parquet é versionado (ver `.gitignore`). Os textos do corpus são de pessoas reais.
- Os notebooks de `notebooks/` (desenvolvimento das implementações) são versionados sem saídas e só com dados de brinquedo.
- Nenhum script imprime ou registra trechos de postagens; os logs trazem só contagens e métricas.
- O conjunto de teste oficial só é lido na etapa 05.
- Nenhum texto do corpus é enviado a serviços externos: o modelo de embeddings roda localmente.

## Como rodar

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
# GPU com driver CUDA 12.x (o torch 2.14.1 do PyPI é CUDA 13): trocar pelo build cu126
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pytest tests/
# colocar os arquivos do SetembroBR em data/raw/
python scripts/00_piloto_tempo.py           # opcional: escolher N e min_df e preenchê-los no config
python scripts/01_preparar_dados.py
python scripts/02_gerar_embeddings.py       # usa a GPU se houver (embeddings.dispositivo: auto)
python scripts/03_verificar_tfidf.py
python scripts/04_busca_em_grade.py --jobs 8   # F1 igual ao sequencial; tempos da busca ficam ruidosos
python scripts/05_avaliacao_final.py        # sozinho na máquina: é o tempo que entra na comparação
python scripts/07_curva_de_escala.py        # sozinho na máquina
python scripts/06_analise.py
```

## Situação

- [x] K-NN e árvore de decisão implementados e validados contra a biblioteca (distâncias, vizinhos, probabilidades; estrutura da árvore nó a nó, com tratamento de empates; entrada densa e esparsa)
- [x] TF-IDF: acrescentar `min_df` (contagem absoluta, como o sklearn)
- [x] Regressão logística: acrescentar regularização L2 (gradiente descendente; validada contra a biblioteca, denso e esparso)
- [x] MLP: alinhar com `MLPClassifier` (ativação logística, log-loss, gradiente em lote completo, critério de parada; também inicialização Glorot e L2 com `alpha`)
- [x] Naive Bayes: replicar o `var_smoothing` (parâmetros e probabilidades idênticos aos da biblioteca)
- [ ] Definir *N*, `min_df` (por um piloto de tempo da árvore), δ e o modelo de embeddings
- [x] Portar as implementações para `src/scratch/` e os testes para `tests/` (todos os métodos, com testes de paridade)
- [x] Pipeline (`bench/` e `scripts/`), testado de ponta a ponta com um corpus sintético
- [x] Leitor do SetembroBR (`ler_corpus_bruto` em `src/bench/data.py`): os CSVs não têm datas; as postagens de cada usuário vêm em ordem cronológica, separadas por ` # `, e as *N* mais recentes são as *N* últimas (`dados.selecao: aleatoria` troca por um sorteio reproduzível)

## Licença

Código sob licença MIT (ver `LICENSE`). O SetembroBR tem termos de uso próprios e não é distribuído aqui.
