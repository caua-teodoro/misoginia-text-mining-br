<div align="center">
  <h1>🔍 Detecção de Misoginia e Modelagem de Tópicos em Textos em Português Brasileiro (MISO-BR)</h1>
  <p>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
    <img src="https://img.shields.io/badge/Dataset-MISO--BR%20v1.0-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="Dataset" />
    <img src="https://img.shields.io/badge/NLP-Hate%20Speech%20%26%20Topic%20Modeling-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="Task" />
    <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License" />
  </p>
  <p>
    <b>Avaliação sistemática de 5 famílias de modelos de PLN, análise de erros e atalhos de fonte (<i>Shortcut Learning</i>), explicabilidade e modelagem de tópicos no corpus MISO-BR v1.0.</b>
  </p>
  <p>
    <a href="#visão-geral"><b>Visão Geral</b></a> &nbsp;•&nbsp;
    <a href="#status-das-etapas"><b>Status das Etapas</b></a> &nbsp;•&nbsp;
    <a href="#estrutura-do-repositório"><b>Estrutura do Repositório</b></a> &nbsp;•&nbsp;
    <a href="#como-executar"><b>Como Executar</b></a> &nbsp;•&nbsp;
    <a href="#referências-principais"><b>Referências</b></a>
  </p>
</div>

---

## Visão Geral
Este projeto investiga a **classificação automática de misoginia em textos curtos de redes sociais em português brasileiro** (`label_misoginia`: `1` = misógino, `0` = não misógino) a partir do corpus **MISO-BR v1.0** (`fabiopassos/miso-br`), com o objetivo de identificar o **melhor classificador absoluto** e o **melhor modelo de baixo custo** para posterior aplicação em base própria de comentários.

Em vez de reproduzir o pipeline ou as configurações da dissertação original (cujos resultados — RF `0,676` e BERTimbau `0,833` de F1-macro — servem apenas como referência indicativa), o projeto adota um protocolo próprio, simples e reprodutível, iniciando na **Fase 0** com checagem de duplicatas entre treino e teste e verificação de **atalho pela fonte** (*shortcut learning* entre `source`: Twitter/X vs. OLID-BR).

Sob isolamento estrito do conjunto de teste — split estratificado fixo em **572 treino / 144 validação / 180 teste** (com o teste usado uma única vez na Fase 5), além de validação cruzada estratificada repetida **5 × 3** para os modelos leves —, são avaliadas cinco famílias de modelos (priorizando o **núcleo obrigatório** antes dos itens **opcionais**):

1. **(A) Modelos Clássicos**: Grade de **7 classificadores** (`MultinomialNB`, `BernoulliNB`, `LogisticRegression`, `LinearSVC`, `RandomForest`, `XGBoost` ou `LightGBM`, `NB-SVM`) × **4 representações** (`BoW`, `TF-IDF de palavras`, `TF-IDF de caracteres 3–5`, `TF-IDF palavras + caracteres`), totalizando **26 combinações** sobre o texto como publicado (sem lematização). *Opcional*: léxico **HurtLex-PT** e lematização no melhor clássico.
2. **(B) Embeddings Congelados e Poucos Dados**: `multilingual-E5` acoplado à Regressão Logística e **SetFit**. *Opcional*: `BGE-M3`.
3. **(C) Encoders Pré-treinados via Fine-Tuning**: **BERTimbau** (Base e Large), **BERTabaporu** (pré-treinado em tweets brasileiros), **Albertina PT-BR 100M** e **XLM-RoBERTa base** (3 *seeds* cada no split fixo, *early stopping* e busca de *learning rate* `2e-5`, `3e-5`, `5e-5` na validação). *Opcional*: `Albertina 900M`, `XLM-R large` e `mDeBERTa-v3`.
4. **(D) Large Language Models (LLMs)**: *(plano; executados 2 LLMs e sem controle de temperatura — ver [Status das Etapas](#status-das-etapas))* Avaliação de **3 LLMs** (ex.: `Sabiá` e `GPT` ou `Claude`) em configurações *zero-shot* e *few-shot* com temperatura `0`, prompt fixo baseado no guia de anotação do MISO-BR e cache de respostas. *(Nota: o Gemini fica fora desta família pois o `gemini-2.5-flash` realizou a triagem original do MISO-BR, o que lhe daria vantagem injusta).* *Opcional*: ajuste fino via **QLoRA** em decoder aberto de 7–8B.
5. **(E) Melhorias nos 2 Melhores Modelos** *(fora do escopo: a Fase 4 não será executada, por decisão do projeto)*: Continuação do pré-treino (**TAPT**) do melhor encoder na base não rotulada própria seguida de novo *fine-tuning*, e **Ensemble** por média de probabilidades dos 2 melhores modelos. *Opcional*: transferência a partir de outros corpora (`ToLD-Br`, `HateBR`, `TuPy-E`) e aumento de dados restrito ao treino.

Além da avaliação quantitativa e de custo (**F1-Macro** como métrica principal; precisão, recall e F1 da classe misógina; **PR-AUC** e **ROC-AUC**; tempo de treino, latência de inferência e custo de API por 1.000 textos; intervalos de confiança de 95% via **bootstrap** e comparação entre finalistas via **bootstrap pareado** ou **McNemar** com **correção de Holm**), o trabalho responde às seguintes análises (RQ2 e RQ3):
* **Desempenho por Subgrupo e Análise Qualitativa de Erros (RQ2)**: Métricas estratificadas por origem (`source`: `twitter` vs. `olid-br`) e por concordância dos anotadores (`confidence_label`: `unanimous` vs. `majority`), leitura dos falsos positivos e falsos negativos dos 2–3 melhores modelos segundo as quatro categorias da dissertação (*sexualização/assédio, desqualificação intelectual, estereótipo de gênero, ameaça*) e insulto explícito vs. sutil/ironia, além de explicabilidade dos termos mais influentes. *Opcional*: avaliação cruzada em recortes de misoginia/sexismo (`ToLD-Br`, `HateBR`) e no **Multilingual HateCheck** em português.
* **Modelagem de Tópicos (RQ3 — Extensão Opcional)**: Comparação entre **LDA** e **BERTopic** nas 448 instâncias misóginas para identificar temas latentes e relacioná-los às categorias da dissertação e aos erros da RQ2.


A lista acima descreve o **plano** do projeto. O que foi de fato executado, o que foi feito com desvio do plano e o que ficou de fora está na seção seguinte.

---

## Status das Etapas

### Realizadas
| Etapa | O que foi feito | Onde |
|---|---|---|
| Fase 0 — Dados | Cópia do MISO-BR v1.0, duplicatas e quase-duplicatas, atalho de fonte, splits 572/144/180 e folds da CV 5 × 3 | `00_dados.ipynb`, `src/data.py` |
| Fase 1 — Família A | 26 combinações; hiperparâmetros na validação fixa; CV 5 × 3; **CV aninhada** (seleção refeita dentro de cada fold, sem a validação fixa) | `01_classicos.ipynb`, `src/features.py`, `src/nested_cv.py` |
| Fase 2 — Família B | `multilingual-E5 + RL` (validação, CV 5 × 3 e **CV aninhada**) e `SetFit` (validação, 3 seeds, CV 5 × 3 e **CV aninhada** em GPU) | `02_encoders.ipynb`, `src/train_encoder.py` |
| Fase 2 — Família C | 5 encoders (BERTimbau Base e Large, BERTabaporu, Albertina PT-BR 100M, XLM-R base), busca de *learning rate* e 3 seeds na validação fixa | `02_encoders.ipynb` |
| Fase 5 — Teste | Avaliação única no teste; IC por bootstrap; testes **confirmatórios** entre campeões de família pré-especificados e **exploratórios** contra o líder no teste (bootstrap pareado + McNemar, Holm); subgrupos; explicabilidade dos modelos lineares | `05_avaliacao.ipynb`, `src/evaluate.py` |

### Realizadas com desvio do plano
| Etapa | Desvio | Consequência |
|---|---|---|
| Fase 3 — Família D | **2 LLMs** (`Sabiá S5`, `GPT-6.1 Sol`) em vez de 3 | As conclusões sobre "LLMs" valem só para esses dois modelos |
| Fase 3 — Família D | **Temperatura não controlada**: o plano previa `0`, mas os dois provedores recusaram o parâmetro e nenhuma chamada o enviou (`temperature_sent` vazio); 1 execução por configuração | Variação entre execuções não medida; repetir as chamadas pode mudar rótulos |
| Fase 3 — Família D | Respostas inválidas (5 do Sabiá no teste, 2 na validação zero-shot) | Ficam **sem rótulo** nas predições; contam como erro no F1-macro principal; o F1 só nas válidas é reportado ao lado |
| Fase 3 — Custos | Custo do Sabiá calculado com o preço do Sabiá-4; o modelo chamado foi o `S5-free` | Custo superestimado em cerca de 8× |
| Fase 2 — SetFit | **Implementação própria**, curta (2 pares por exemplo em vez de 20, camada de *embeddings* congelada, 1 época, 160 tokens) | Resultado vale para esta configuração, não para o método em geral |
| Fase 5 — Ensemble | Reportado à parte o *ensemble* das 3 seeds do `BERTimbau Large` (o que a Fase 4 faria); fora do ranking, com custo e latência somados | O ranking compara só modelos individuais (seed 42) |
| Fase 5 — Erros (RQ2) | Triagem por palavras-chave + **pré-codificação por leitura feita por IA (Claude)** das 66 instâncias erradas | Revisada depois pela equipe, que confirmou os 66 casos (`human_review = ok` em `phase5_error_manual_coding.csv`) |

### Complementar (executada)
| Etapa | O que faz | Onde |
|---|---|---|
| Fase 6 | Avalia, como candidatos extras no mesmo protocolo (572 → 144 → 180), a configuração dos modelos aplicados à base própria: `BERTabaporu` e `BERTimbau Large` com texto em minúsculas e sem `url`, **4 épocas fixas** (sem *early stopping*) e *ensemble* das 3 seeds. Inclui a ablação do *ensemble* do `BERTabaporu` com a receita original. Compara com as linhas da Fase 5 por bootstrap pareado + McNemar (Holm), tudo **exploratório**: o teste já foi usado na Fase 5 e não se reabre a escolha | `src/application_recipe.py`, `outputs/metrics/phase6_*` |

Resultados da Fase 6 no teste (180), todos **exploratórios**. *Ensemble* = média das probabilidades das 3 seeds, limiar 0,5:

| Modelo | Origem | F1-macro val. | F1-macro teste (IC 95%) | Média ± dp entre seeds (teste) |
|---|---|---|---|---|
| `BERTimbau Large` · receita de aplicação (minúsculas) | Fase 6 | 0,769 | 0,827 (0,769–0,878) | 0,807 ± 0,018 |
| `BERTabaporu` · receita de aplicação | Fase 6 | 0,750 | 0,811 (0,751–0,866) | 0,805 ± 0,030 |
| `BERTabaporu` · 3 seeds, receita original (ablação) | Fase 6 | 0,750 | 0,811 (0,750–0,866) | 0,816 ± 0,014 |
| `Ensemble BERTimbau Large` (3 seeds, texto original) | Fase 5 | 0,805 | 0,850 (0,794–0,900) | — |
| `BERTabaporu` (seed 42) | Fase 5 | 0,742 | 0,827 (0,768–0,878) | — |
| `BERTimbau Large` (seed 42) | Fase 5 | 0,776 | 0,805 (0,744–0,861) | — |

Nenhuma das 5 comparações pareadas é significativa (bootstrap pareado e McNemar, Holm: p = 1,0 em todas). As diferenças vão de −2,3 a +1,6 pontos, bem abaixo dos ~6 pontos que o teste de 180 consegue separar. Na prática, a receita de aplicação rende o mesmo que a receita original. O texto em minúsculas e sem `url`, que tira a pista de maiúsculas da fonte, não custou desempenho que se possa detectar. O *ensemble* do `BERTabaporu` não superou a seed 42, que foi a melhor das três nesse teste. Para a ablação, as seeds 100 e 2024 do `BERTabaporu` com a receita original foram treinadas agora, na GPU local, até a melhor época da Fase 2. Como o *fine-tuning* em GPU não é determinístico, esses pesos não são idênticos a um eventual treino anterior; os hashes estão no manifesto.

### Omitidas (núcleo do plano)
* **Fase 4 completa — fora do escopo por decisão do projeto (não será executada).** TAPT do melhor encoder na base não rotulada própria e *ensemble* dos 2 melhores modelos. O único *ensemble* reportado é o das 3 seeds do `BERTimbau Large`, à parte e fora do ranking (Fase 5).
* **Terceiro LLM** da Família D.
* **CV da Família C** (os encoders só têm a validação fixa; a estimativa independente deles é o teste).
* **Explicabilidade dos encoders e LLMs** (só os pesos dos modelos lineares foram analisados).

### Opcionais não executadas
HurtLex-PT e lematização no melhor clássico; `BGE-M3`; `Albertina 900M`, `XLM-R large` e `mDeBERTa-v3`; QLoRA em decoder 7–8B; transferência de `ToLD-Br`/`HateBR`/`TuPy-E` e aumento de dados; avaliação cruzada e Multilingual HateCheck; **RQ3** (LDA vs. BERTopic).

### Limitações de leitura dos resultados
* **CV e seleção.** Na Fase 1, a CV aninhada mostrou que usar a validação fixa para escolher hiperparâmetros quase não enviesa a média de cada combinação (otimismo médio `−0,002`, nenhum significativo), mas escolher o vencedor entre 26 pela própria CV infla a estimativa em cerca de `1,5` ponto: o procedimento completo rende `0,714 ± 0,034`, contra `0,729` reportado para o melhor clássico. No E5 (`0,741` nas duas) e no SetFit (`0,713` original, `0,714 ± 0,035` aninhada) o otimismo é nulo; no SetFit a configuração escolhida dentro dos folds varia muito (a da validação fixa vence em só 4 de 15), mas as alternativas rendem praticamente o mesmo.
* **Escolha do modelo no teste.** O líder no teste (`BERTabaporu`, `0,827`) foi escolhido olhando o próprio teste e seu F1 é otimista; ele não se distingue estatisticamente do `Sabiá S5 · few_shot`, do `BERTimbau Large`, do `BERTimbau Base` nem do `GPT-6.1 Sol`. A escolha a priori, só pela validação, seria o `Sabiá S5 · few_shot` (`0,811` no teste). Ver `model_selection` em `phase5_report.json`.
* **Tamanho do teste.** Com 180 exemplos, diferenças menores que cerca de 6 pontos de F1-macro não são distinguíveis.
* **Ruído de rótulo.** Na leitura dos erros (pré-codificação por IA confirmada na revisão humana), 16 dos 66 textos têm rótulo que parece discutível; parte dos "erros" dos melhores modelos pode ser divergência de anotação.
* **Maiúsculas e marcadores como pista da fonte.** Os clássicos recebem o texto em minúsculas, mas os encoders que diferenciam maiúsculas (`BERTimbau`, `Albertina`, `XLM-RoBERTa`, E5) recebem o texto original. No Twitter o marcador de usuário é sempre `USER` e nenhum texto tem outra maiúscula; no OLID-BR predomina `user` e 12,7% dos textos têm maiúsculas fora dos marcadores. Esses modelos podem usar a grafia para inferir a fonte, que está associada à classe; padronizar só os marcadores não bastaria, e o texto não foi posto em minúsculas para eles. O `BERTabaporu` (*uncased*) não vê maiúsculas, mas todos os modelos podem usar o vocabulário dos marcadores (`url`, `rt user`, `user user`), que prevê a fonte com F1-macro de `0,821` mesmo em minúsculas.
---

## Estrutura do Repositório
```text
misoginia-text-mining-br/
├── data/
│   ├── raw/
│   │   ├── miso_br/                     # Cópia do fabiopassos/miso-br (revisão v1.0), nunca editada
│   │   └── unlabeled/                   # Base não rotulada própria (para TAPT; fora do Git, não usada)
│   └── splits/                          # train.csv (572), val.csv (144), test.csv (180) e folds da CV 5 x 3
│
├── notebooks/
│   ├── 00_dados.ipynb                   # Fase 0: inspeção, duplicatas, checagem de source, splits
│   ├── 01_classicos.ipynb               # Fase 1: grade da Família A (26 combinações)
│   ├── 02_encoders.ipynb                # Fase 2: Famílias B (E5 + LR, SetFit) e C (Encoders fine-tunados)
│   ├── 03_llms.ipynb                    # Fase 3: Família D (LLMs zero-shot e few-shot)
│   ├── (04_melhorias.ipynb)             # Fase 4: fora do escopo, não será executada
│   ├── 05_avaliacao.ipynb               # Fase 5: teste final (1x), estatística, subgrupos, análise de erros
│   └── (06_topicos.ipynb)               # Opcional (RQ3): NÃO EXECUTADA (LDA vs. BERTopic)
│
├── src/
│   ├── config.py                        # Seeds, caminhos, hiperparâmetros
│   ├── data.py                          # Carregamento do dataset e dos splits
│   ├── features.py                      # BoW, TF-IDF de palavras e de caracteres (3-5), NB-SVM
│   ├── nested_cv.py                     # CV aninhada das Famílias A e B (seleção dentro de cada fold)
│   ├── train_encoder.py                 # Fine-tuning de encoders, SetFit e TAPT
│   ├── llm.py                           # Prompt, exemplos, chamadas de API com cache e registro de custo
│   ├── evaluate.py                      # Métricas, bootstrap, McNemar, Holm, resultados por subgrupo, Fase 5
│   ├── error_coding.py                  # Codificação por leitura dos erros da Fase 5 (pré-codificação, a revisar)
│   ├── application_recipe.py            # Fase 6 (complementar): receita dos modelos aplicados à base própria
│   └── reproducibility.py               # Manifesto: versões, hashes dos dados, checkpoints e respostas dos LLMs
│
├── tests/
│   └── test_protocol.py                 # Testes automatizados do protocolo (unittest, sem GPU nem API)
│
├── outputs/
│   ├── metrics/                         # Tabelas de resultados (CSV) e caches das execuções
│   ├── predictions/                     # y_pred e y_prob por modelo e seed
│   ├── llm_responses/                   # Prompts, respostas brutas e custo das chamadas
│   ├── figures/                         # Matrizes de confusão, curvas PR, gráficos de custo
│   └── reproducibility_manifest.json    # Ambiente, hashes dos dados e dos checkpoints
│
├── requirements.txt                     # Dependências com versões fixadas
└── README.md                            # Protocolo experimental e instruções de execução
```

---

## Como Executar
### 1. Configuração do Ambiente
```bash
# Clonar o repositório
git clone https://github.com/caua-teodoro/misoginia-text-mining-br.git
cd misoginia-text-mining-br

# Criar e ativar ambiente virtual
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

# Instalar dependências fixadas
pip install -r requirements.txt
```

### 2. Execução por Fase
Cada fase pode ser executada pelo notebook correspondente em `notebooks/` ou pela linha de comando, a partir da raiz do repositório. Os resultados das Fases 0, 1 e da Família B congelada são determinísticos (`SEED = 42`). O *fine-tuning* em GPU (SetFit e Família C) não é bit a bit determinístico mesmo com seed fixa: por isso as predições ficam em cache (`phase2_runs_cache.json`, `phase5_runs_cache.json`) e os checkpoints usados são identificados por SHA-256 em `outputs/reproducibility_manifest.json`. As respostas dos LLMs ficam em `outputs/llm_responses/` e não são refeitas.

```bash
# Fase 0 — dados, duplicatas, atalho de fonte e splits congelados (data/splits/)
python -m src.data

# Fase 1 — Família A: 26 combinações, validação fixa + CV 5 x 3 (~10 min em CPU)
python -m src.features

# Fase 1/2 — CV aninhada da Família A e do E5 (~40 min em CPU sem cache; segundos com o cache versionado)
python -m src.nested_cv
python -m src.nested_cv --setfit   # CV aninhada do SetFit (GPU, ~75 min sem cache; retomável)

# Fase 2 — Famílias B e C: E5 + Regressão Logística, SetFit e 5 encoders fine-tunados (requer GPU)
python -m src.train_encoder

# Fase 3 — Família D: LLMs em zero-shot e few-shot
python -m src.llm          # monta os prompts e estima o custo (nenhuma chamada de API)
python -m src.llm --run    # executa as chamadas dos modelos com chave configurada

# Fase 5 — Avaliação final no conjunto de teste (180), estatística, subgrupos e análise de erros
python -m src.evaluate
python -m src.error_coding     # tabela da codificação por leitura dos erros

# Fase 6 (complementar)
python -m src.application_recipe

# Reprodutibilidade — manifesto (versões, hashes) e testes automatizados
python -m src.reproducibility
python -m unittest discover -s tests -v
```

A Fase 1 grava em `outputs/metrics/` as tabelas `phase1_results.csv` (uma linha por combinação), `phase1_val_grid.csv` (todas as configurações avaliadas na validação), `phase1_cv_folds.csv` (métricas por fold) e `phase1_report.json` (melhor clássico e ambiente); em `outputs/predictions/`, as predições de validação e fora-do-fold; e em `outputs/figures/`, o mapa de calor e o ranking da grade. O conjunto de teste não é lido antes da Fase 5.

A Fase 2 grava `phase2_results.csv` (média ± desvio entre seeds e tempo de treino), `phase2_seeds_runs.csv` (uma linha por execução), `phase2_lr_search.csv` (busca de hiperparâmetros na validação), `phase2_family_b_cv_folds.csv` (CV 5 x 3 da Família B) e `phase2_report.json`; as predições de validação e fora-do-fold ficam em `outputs/predictions/`. As execuções já concluídas ficam em um cache local (`outputs/metrics/phase2_runs_cache.json`, versionado), então uma nova chamada só treina o que falta.

Os pesos dos encoders não são gravados por padrão. Para guardar o checkpoint da melhor época de cada modelo e seed (necessário para a avaliação no teste da Fase 5), informe o diretório de checkpoints:

```python
from src.config import ENCODER_CHECKPOINTS_DIR
from src.train_encoder import predict_with_saved_encoder, run_phase2_pipeline

run_phase2_pipeline(checkpoint_dir=ENCODER_CHECKPOINTS_DIR)  # treina de novo as execuções sem checkpoint em disco
saida = predict_with_saved_encoder(ENCODER_CHECKPOINTS_DIR / "bertimbau_large" / "seed_42", textos)
```

A Fase 3 precisa das chaves de API em um arquivo `.env` na raiz (copie `.env.example`); modelos sem chave são ignorados. Os modelos, preços e a quantidade de exemplos do few-shot ficam em `LLM_MODELS` e nas constantes `LLM_*` de `src/config.py`. Sem `--run`, o comando grava apenas o prompt e os exemplos (`outputs/llm_responses/phase3_prompts.json`) e a estimativa de custo (`outputs/metrics/phase3_cost_estimate.csv`). Com `--run`, cada resposta é gravada em `outputs/llm_responses/` assim que chega, então a execução pode ser interrompida e retomada sem repetir chamadas; ao final saem `phase3_results.csv` (métricas, respostas inválidas, custo por 1.000 textos e latência), `phase3_report.json` e as predições de validação.

A Fase 5 avalia os finalistas das Famílias A–D uma única vez no conjunto de teste (`data/splits/test.csv`, 180 exemplos) e grava em `outputs/metrics/` as tabelas `phase5_test_results.csv`, `phase5_test_seeds_runs.csv`, `phase5_pairwise_tests.csv` (bootstrap pareado e McNemar com correção de Holm), `phase5_test_subgroups.csv`, `phase5_error_analysis.csv`, `phase5_error_summary.csv`, `phase5_explainability_terms.csv` e `phase5_report.json`; as predições de teste ficam em `outputs/predictions/phase5_test_predictions.csv` e os gráficos finais em `outputs/figures/phase5_*.png`. Na tabela de resultados, a coluna `model_type` separa modelos individuais (os únicos com `rank_test`), o *ensemble* (treino e latência somados, `n_inference_passes = 3`) e a regra de referência; nas predições, respostas inválidas dos LLMs têm `y_pred` vazio e `valid = False` (`y_pred_scored` é a versão usada nas métricas, em que contam como erro). Em `phase5_pairwise_tests.csv`, a coluna `analysis` indica se a comparação é confirmatória (campeões de família definidos antes do teste) ou exploratória (líder escolhido no teste). A codificação dos erros por leitura fica em `phase5_error_manual_coding.csv` e `phase5_error_manual_coding_summary.csv`.

A Fase 6 (complementar, `python -m src.application_recipe`) não altera nenhum arquivo das fases anteriores. Ela grava em `outputs/metrics/` `phase6_app_recipe_results.csv` (*ensembles* da receita de aplicação lado a lado com `BERTabaporu`, `BERTimbau Large` e o *ensemble* da Fase 5, coluna `origem`), `phase6_app_recipe_seeds.csv` (validação e teste por seed), `phase6_app_recipe_pairwise.csv` (comparações exploratórias, Holm dentro do grupo), `phase6_app_recipe_report.json` (receita e ressalvas) e o cache `phase6_runs_cache.json`; as predições ficam em `outputs/predictions/phase6_app_recipe_test_predictions.csv` e os pesos em `models/encoders_aplicacao/` (fora do Git; hashes em `app_recipe_checkpoints` no manifesto de reprodutibilidade). Ressalvas: o teste já foi usado na Fase 5; as 4 épocas vêm da melhor época na validação da Fase 2, então o F1 de validação destes candidatos é levemente otimista; os modelos aplicados à base própria treinam com os 896 textos, e os daqui com 572.

A CV aninhada (`python -m src.nested_cv`) grava `phase1_nested_results.csv` (CV original × aninhada por combinação, otimismo e estabilidade dos hiperparâmetros), `phase1_nested_cv_folds.csv`, `phase1_nested_inner_scores.csv`, `phase1_nested_full_procedure.csv` (combinação escolhida em cada fold externo), `phase1_nested_report.json` (inclui o resumo do SetFit em `family_b_setfit`), `phase2_family_b_nested_cv.csv` (E5), `phase2_setfit_nested_cv.csv` e `phase2_setfit_nested_inner_scores.csv` (SetFit; cache por fold em `outputs/metrics/phase2_setfit_nested_cache/`). Os folds externos concluídos ficam em `outputs/metrics/phase1_nested_cache/`.


---

## Referências Principais
1. **MISO-BR**: Passos, F. A. S. (2025). *MISO-BR: Um Corpus Anotado para Detecção de Misoginia em Textos em Português Brasileiro*. Dissertação de Mestrado, CESAR School (`fabiopassos/miso-br` / `fabiopassos/misobr-bertimbau-base`).
2. **BERTimbau**: Souza, F., Nogueira, R., & Lotufo, R. (2020). *BERTimbau: Pretrained BERT Models for Brazilian Portuguese*. PROPOR 2020.
3. **BERTabaporu**: Costa, P. et al. (2023). *BERTabaporu: A Brazilian Portuguese BERT Model Pre-trained on Twitter Data*.
4. **Albertina PT-BR**: Rodrigues, J. et al. (2023). *Advancing Neural Encoding of Portuguese with Transformer Albertina PT-*.
5. **OLID-BR / HateBR / ToLD-Br / TuPy-E**: Corpora de referência para identificação de linguagem ofensiva e discurso de ódio em português brasileiro.
6. **Multilingual HateCheck**: Röttger, P. et al. (2022). *Multilingual HateCheck: Functional Tests for Multilingual Hate Speech Detection Models*.
