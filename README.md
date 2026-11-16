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
4. **(D) Large Language Models (LLMs)**: Avaliação de **3 LLMs** (ex.: `Sabiá` e `GPT` ou `Claude`) em configurações *zero-shot* e *few-shot* com temperatura `0`, prompt fixo baseado no guia de anotação do MISO-BR e cache de respostas. *(Nota: o Gemini fica fora desta família pois o `gemini-2.5-flash` realizou a triagem original do MISO-BR, o que lhe daria vantagem injusta).* *Opcional*: ajuste fino via **QLoRA** em decoder aberto de 7–8B.
5. **(E) Melhorias nos 2 Melhores Modelos**: Continuação do pré-treino (**TAPT**) do melhor encoder na base não rotulada própria seguida de novo *fine-tuning*, e **Ensemble** por média de probabilidades dos 2 melhores modelos. *Opcional*: transferência a partir de outros corpora (`ToLD-Br`, `HateBR`, `TuPy-E`) e aumento de dados restrito ao treino.

Além da avaliação quantitativa e de custo (**F1-Macro** como métrica principal; precisão, recall e F1 da classe misógina; **PR-AUC** e **ROC-AUC**; tempo de treino, latência de inferência e custo de API por 1.000 textos; intervalos de confiança de 95% via **bootstrap** e comparação entre finalistas via **bootstrap pareado** ou **McNemar** com **correção de Holm**), o trabalho responde às seguintes análises (RQ2 e RQ3):
* **Desempenho por Subgrupo e Análise Qualitativa de Erros (RQ2)**: Métricas estratificadas por origem (`source`: `twitter` vs. `olid-br`) e por concordância dos anotadores (`confidence_label`: `unanimous` vs. `majority`), leitura dos falsos positivos e falsos negativos dos 2–3 melhores modelos segundo as quatro categorias da dissertação (*sexualização/assédio, desqualificação intelectual, estereótipo de gênero, ameaça*) e insulto explícito vs. sutil/ironia, além de explicabilidade dos termos mais influentes. *Opcional*: avaliação cruzada em recortes de misoginia/sexismo (`ToLD-Br`, `HateBR`) e no **Multilingual HateCheck** em português.
* **Modelagem de Tópicos (RQ3 — Extensão Opcional)**: Comparação entre **LDA** e **BERTopic** nas 448 instâncias misóginas para identificar temas latentes e relacioná-los às categorias da dissertação e aos erros da RQ2.

---

## Estrutura do Repositório
```text
misoginia-text-mining-br/
├── data/
│   ├── raw/
│   │   ├── miso_br/                     # Cópia do fabiopassos/miso-br (revisão v1.0), nunca editada
│   │   └── unlabeled/                   # Base não rotulada própria (para TAPT)
│   └── splits/                          # train.csv (572), val.csv (144), test.csv (180) e folds da CV 5 x 3
│
├── notebooks/
│   ├── 00_dados.ipynb                   # Fase 0: inspeção, duplicatas, checagem de source, splits
│   ├── 01_classicos.ipynb               # Fase 1: grade da Família A (26 combinações)
│   ├── 02_encoders.ipynb                # Fase 2: Famílias B (E5 + LR, SetFit) e C (Encoders fine-tunados)
│   ├── 03_llms.ipynb                    # Fase 3: Família D (LLMs zero-shot e few-shot)
│   ├── 04_melhorias.ipynb               # Fase 4: Família E (TAPT e ensemble nos 2 melhores)
│   ├── 05_avaliacao.ipynb               # Fase 5: teste final (1x), estatística, subgrupos, análise de erros
│   └── 06_topicos.ipynb                 # Opcional (RQ3): modelagem de tópicos (LDA vs. BERTopic)
│
├── src/
│   ├── config.py                        # Seeds, caminhos, hiperparâmetros
│   ├── data.py                          # Carregamento do dataset e dos splits
│   ├── features.py                      # BoW, TF-IDF de palavras e de caracteres (3-5), NB-SVM
│   ├── train_encoder.py                 # Fine-tuning de encoders, SetFit e TAPT
│   ├── llm.py                           # Prompt, exemplos, chamadas de API com cache e registro de custo
│   └── evaluate.py                      # Métricas, bootstrap, McNemar, Holm, resultados por subgrupo
│
├── outputs/
│   ├── metrics/                         # Tabelas de resultados (CSV)
│   ├── predictions/                     # y_pred e y_prob por modelo e seed
│   ├── llm_responses/                   # Prompts, respostas brutas e custo das chamadas
│   ├── figures/                         # Matrizes de confusão, curvas PR, gráficos de custo
│   └── topics/                          # Opcional (RQ3): artefatos e visualizações de LDA e BERTopic
│
├── requirements.txt                     # Dependências com versões fixadas
└── README.md                            # Protocolo experimental e instruções de execução
```

---

## Como Executar
### 1. Configuração do Ambiente
```bash
# Clonar o repositório
git clone https://github.com/seu-usuario/misoginia-text-mining-br.git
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
Cada fase pode ser executada pelo notebook correspondente em `notebooks/` ou pela linha de comando, a partir da raiz do repositório. Os resultados são determinísticos (`SEED = 42`).

```bash
# Fase 0 — dados, duplicatas, atalho de fonte e splits congelados (data/splits/)
python -m src.data

# Fase 1 — Família A: 26 combinações, validação fixa + CV 5 x 3 (~10 min em CPU)
python -m src.features

# Fase 2 — Famílias B e C: E5 + Regressão Logística, SetFit e 5 encoders fine-tunados (requer GPU)
python -m src.train_encoder

# Fase 3 — Família D: LLMs em zero-shot e few-shot
python -m src.llm          # monta os prompts e estima o custo (nenhuma chamada de API)
python -m src.llm --run    # executa as chamadas dos modelos com chave configurada

# Fase 5 — Avaliação final no conjunto de teste (180), estatística, subgrupos e análise de erros
python -m src.evaluate
```

A Fase 1 grava em `outputs/metrics/` as tabelas `phase1_results.csv` (uma linha por combinação), `phase1_val_grid.csv` (todas as configurações avaliadas na validação), `phase1_cv_folds.csv` (métricas por fold) e `phase1_report.json` (melhor clássico e ambiente); em `outputs/predictions/`, as predições de validação e fora-do-fold; e em `outputs/figures/`, o mapa de calor e o ranking da grade. O conjunto de teste não é lido antes da Fase 5.

A Fase 2 grava `phase2_results.csv` (média ± desvio entre seeds e tempo de treino), `phase2_seeds_runs.csv` (uma linha por execução), `phase2_lr_search.csv` (busca de hiperparâmetros na validação), `phase2_family_b_cv_folds.csv` (CV 5 x 3 da Família B) e `phase2_report.json`; as predições de validação e fora-do-fold ficam em `outputs/predictions/`. As execuções já concluídas ficam em um cache local (`outputs/metrics/phase2_runs_cache.json`, fora do Git), então uma nova chamada só treina o que falta.

Os pesos dos encoders não são gravados por padrão. Para guardar o checkpoint da melhor época de cada modelo e seed (necessário para o ensemble da Fase 4 e para a avaliação no teste da Fase 5), informe o diretório de checkpoints:

```python
from src.config import ENCODER_CHECKPOINTS_DIR
from src.train_encoder import predict_with_saved_encoder, run_phase2_pipeline

run_phase2_pipeline(checkpoint_dir=ENCODER_CHECKPOINTS_DIR)  # treina de novo as execuções sem checkpoint em disco
saida = predict_with_saved_encoder(ENCODER_CHECKPOINTS_DIR / "bertimbau_large" / "seed_42", textos)
```

A Fase 3 precisa das chaves de API em um arquivo `.env` na raiz (copie `.env.example`); modelos sem chave são ignorados. Os modelos, preços e a quantidade de exemplos do few-shot ficam em `LLM_MODELS` e nas constantes `LLM_*` de `src/config.py`. Sem `--run`, o comando grava apenas o prompt e os exemplos (`outputs/llm_responses/phase3_prompts.json`) e a estimativa de custo (`outputs/metrics/phase3_cost_estimate.csv`). Com `--run`, cada resposta é gravada em `outputs/llm_responses/` assim que chega, então a execução pode ser interrompida e retomada sem repetir chamadas; ao final saem `phase3_results.csv` (métricas, respostas inválidas, custo por 1.000 textos e latência), `phase3_report.json` e as predições de validação.

A Fase 5 avalia os finalistas das Famílias A–D uma única vez no conjunto de teste (`data/splits/test.csv`, 180 exemplos) e grava em `outputs/metrics/` as tabelas `phase5_test_results.csv`, `phase5_test_seeds_runs.csv`, `phase5_pairwise_tests.csv` (bootstrap pareado e McNemar com correção de Holm), `phase5_test_subgroups.csv`, `phase5_error_analysis.csv`, `phase5_error_summary.csv`, `phase5_explainability_terms.csv` e `phase5_report.json`; as predições de teste ficam em `outputs/predictions/phase5_test_predictions.csv` e os gráficos finais em `outputs/figures/phase5_*.png`.


---

## Referências Principais
1. **MISO-BR**: Passos, F. A. S. (2025). *MISO-BR: Um Corpus Anotado para Detecção de Misoginia em Textos em Português Brasileiro*. Dissertação de Mestrado, CESAR School (`fabiopassos/miso-br` / `fabiopassos/misobr-bertimbau-base`).
2. **BERTimbau**: Souza, F., Nogueira, R., & Lotufo, R. (2020). *BERTimbau: Pretrained BERT Models for Brazilian Portuguese*. PROPOR 2020.
3. **BERTabaporu**: Costa, P. et al. (2023). *BERTabaporu: A Brazilian Portuguese BERT Model Pre-trained on Twitter Data*.
4. **Albertina PT-BR**: Rodrigues, J. et al. (2023). *Advancing Neural Encoding of Portuguese with Transformer Albertina PT-*.
5. **OLID-BR / HateBR / ToLD-Br / TuPy-E**: Corpora de referência para identificação de linguagem ofensiva e discurso de ódio em português brasileiro.
6. **Multilingual HateCheck**: Röttger, P. et al. (2022). *Multilingual HateCheck: Functional Tests for Multilingual Hate Speech Detection Models*.
