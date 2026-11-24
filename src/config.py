"""
Configurações globais do projeto MISO-BR:
- Seeds e reprodutibilidade
- Caminhos de diretórios e arquivos
- Metadados do dataset (fabiopassos/miso-br v1.0)
- Parâmetros de particionamento e de hiperparâmetros das Fases 0 a 5
"""

from pathlib import Path

# =============================================================================
# 1. Caminhos do Repositório
# =============================================================================
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_MISO_BR_DIR = RAW_DIR / "miso_br"
RAW_UNLABELED_DIR = RAW_DIR / "unlabeled"
SPLITS_DIR = DATA_DIR / "splits"

NOTEBOOKS_DIR = ROOT_DIR / "notebooks"

OUTPUTS_DIR = ROOT_DIR / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
LLM_RESPONSES_DIR = OUTPUTS_DIR / "llm_responses"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TOPICS_DIR = OUTPUTS_DIR / "topics"

# Arquivos brutos do MISO-BR v1.0
RAW_TRAIN_FILE = RAW_MISO_BR_DIR / "train_original.csv"
RAW_TEST_FILE = RAW_MISO_BR_DIR / "test_original.csv"
RAW_METADATA_FILE = RAW_MISO_BR_DIR / "metadata.json"

# Arquivos de splits congelados (Fase 0)
TRAIN_SPLIT_FILE = SPLITS_DIR / "train.csv"
VAL_SPLIT_FILE = SPLITS_DIR / "val.csv"
TEST_SPLIT_FILE = SPLITS_DIR / "test.csv"
CV_FOLDS_JSON_FILE = SPLITS_DIR / "cv_5x3_folds.json"
CV_FOLDS_CSV_FILE = SPLITS_DIR / "cv_5x3_folds.csv"

# =============================================================================
# 2. Dataset e Esquema de Colunas
# =============================================================================
HF_DATASET_ID = "fabiopassos/miso-br"
HF_REVISION = "v1.0"

ID_COL = "id"
TEXT_COL = "text"
LABEL_COL = "label_misoginia"
CONFIDENCE_COL = "confidence_label"
SOURCE_COL = "source"

EXPECTED_COLUMNS = [ID_COL, TEXT_COL, LABEL_COL, CONFIDENCE_COL, SOURCE_COL]

LABEL_NAMES = {
    0: "Não Misógino (0)",
    1: "Misógino (1)",
}

# Referências indicativas da dissertação original do MISO-BR
REFERENCE_BASELINES = {
    "RandomForest_Dissertacao_F1_Macro": 0.676,
    "BERTimbau_Dissertacao_F1_Macro": 0.833,
}

# =============================================================================
# 3. Reprodutibilidade e Protocolo de Particionamento
# =============================================================================
SEED = 42
TRANSFORMER_SEEDS = [42, 100, 2024]  # 3 seeds para encoders na Fase 2

# Tamanhos esperados no protocolo do MISO-BR
EXPECTED_ORIG_TRAIN_SIZE = 716
EXPECTED_TRAIN_SIZE = 572
EXPECTED_VAL_SIZE = 144
EXPECTED_TEST_SIZE = 180

# Validação Cruzada Estratificada Repetida (5 folds x 3 repetições) para Famílias A e B
CV_N_SPLITS = 5
CV_N_REPEATS = 3

# Limiar de similaridade de caracteres (TF-IDF char 3-5) para alerta de quase-duplicatas
NEAR_DUPLICATE_THRESHOLD = 0.90
# Comprimento mínimo do conteúdo para um par contar como quase-duplicata não trivial
NEAR_DUPLICATE_MIN_CHARS = 25

# Quebra de linha fixa nos CSVs versionados: os checksums SHA-256 registrados na Fase 0
# passam a valer em qualquer sistema operacional (ver também `.gitattributes`)
CSV_LINE_TERMINATOR = "\r\n"

# =============================================================================
# 4. Hiperparâmetros Base para Fases Posteriores
# =============================================================================
ENCODER_LR_GRID = [2e-5, 3e-5, 5e-5]
ENCODER_MAX_EPOCHS = 10
LLM_TEMPERATURE = 0.0
BOOTSTRAP_N_ITERATIONS = 2000
BOOTSTRAP_CI_LEVEL = 0.95


# =============================================================================
# 5. Família A — Clássicos (Fase 1)
# =============================================================================
# Representações: parâmetros fixos (não entram na busca). O texto entra como publicado,
# sem lematização; `lowercase=True` neutraliza o marcador `USER` (twitter) vs. `user`
# (olid-br), que a Fase 0 identificou como atalho de fonte.
CLASSIC_REPRESENTATIONS = ["bow", "tfidf_word", "tfidf_char", "tfidf_word_char"]
CLASSIC_LOWERCASE = True
CLASSIC_MIN_DF = 2
CLASSIC_WORD_NGRAM_RANGE = (1, 2)
CLASSIC_CHAR_NGRAM_RANGE = (3, 5)
CLASSIC_CHAR_ANALYZER = "char_wb"

CLASSIC_CLASSIFIERS = ["mnb", "bnb", "logreg", "linear_svc", "rf", "lgbm", "nbsvm"]

# Células da grade 7 x 4 que não geram combinação própria (28 - 2 = 26)
CLASSIC_EXCLUDED_COMBINATIONS = {
    ("bnb", "tfidf_word"): "igual ao BoW (o BernoulliNB binariza as features)",
    ("nbsvm", "tfidf_word"): "não se aplica (o NB-SVM de palavras usa BoW binário)",
}

# Hiperparâmetros fixos por classificador
CLASSIC_FIXED_PARAMS = {
    "mnb": {},
    "bnb": {},
    "logreg": {"max_iter": 5000},
    "linear_svc": {"max_iter": 20000},
    "rf": {"n_estimators": 500},
    "lgbm": {
        "learning_rate": 0.05,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.5,
        "reg_lambda": 1.0,
    },
    "nbsvm": {"alpha": 1.0, "max_iter": 20000},
}

# Grades pequenas, escolhidas na validação fixa. Em cada lista os valores vão do modelo
# mais simples/regularizado para o menos: em caso de empate, vence o primeiro.
CLASSIC_PARAM_GRIDS = {
    "mnb": {"alpha": [3.0, 1.0, 0.3, 0.1, 0.03, 0.01]},
    "bnb": {"alpha": [3.0, 1.0, 0.3, 0.1, 0.03, 0.01]},
    "logreg": {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "linear_svc": {"C": [0.01, 0.1, 1.0, 10.0]},
    "rf": {"max_features": ["log2", "sqrt"], "min_samples_leaf": [3, 1]},
    "lgbm": {"n_estimators": [100, 300], "num_leaves": [4, 15], "min_child_samples": [20, 5]},
    "nbsvm": {"beta": [0.25, 1.0], "C": [0.01, 0.1, 1.0, 10.0]},
}

CLASSIFIER_LABELS = {
    "mnb": "MultinomialNB",
    "bnb": "BernoulliNB",
    "logreg": "Regressão Logística",
    "linear_svc": "LinearSVC",
    "rf": "Random Forest",
    "lgbm": "LightGBM",
    "nbsvm": "NB-SVM",
}
REPRESENTATION_LABELS = {
    "bow": "BoW",
    "tfidf_word": "TF-IDF palavras",
    "tfidf_char": "TF-IDF caracteres (3–5)",
    "tfidf_word_char": "TF-IDF palavras + caracteres",
}

# Arquivos de saída da Fase 1
PHASE1_VAL_GRID_FILE = METRICS_DIR / "phase1_val_grid.csv"
PHASE1_RESULTS_FILE = METRICS_DIR / "phase1_results.csv"
PHASE1_CV_FOLDS_FILE = METRICS_DIR / "phase1_cv_folds.csv"
PHASE1_REPORT_FILE = METRICS_DIR / "phase1_report.json"
PHASE1_VAL_PREDICTIONS_FILE = PREDICTIONS_DIR / "phase1_val_predictions.csv"
PHASE1_CV_PREDICTIONS_FILE = PREDICTIONS_DIR / "phase1_cv_oof_predictions.csv"

# CV aninhada (src/nested_cv.py): os 15 folds externos são os da CV 5 x 3; dentro do treino de
# cada fold externo, uma CV interna de NESTED_INNER_SPLITS folds escolhe os hiperparâmetros, sem
# usar a validação fixa de 144 exemplos (Varma & Simon, 2006).
NESTED_INNER_SPLITS = 3
PHASE1_NESTED_CACHE_DIR = METRICS_DIR / "phase1_nested_cache"
PHASE1_NESTED_INNER_FILE = METRICS_DIR / "phase1_nested_inner_scores.csv"
PHASE1_NESTED_FOLDS_FILE = METRICS_DIR / "phase1_nested_cv_folds.csv"
PHASE1_NESTED_RESULTS_FILE = METRICS_DIR / "phase1_nested_results.csv"
PHASE1_NESTED_REPORT_FILE = METRICS_DIR / "phase1_nested_report.json"
PHASE2_NESTED_RESULTS_FILE = METRICS_DIR / "phase2_family_b_nested_cv.csv"
# SetFit: mesma CV aninhada, com o treino contrastivo refeito em cada fold interno (requer GPU)
PHASE2_SETFIT_NESTED_CACHE_DIR = METRICS_DIR / "phase2_setfit_nested_cache"
PHASE2_SETFIT_NESTED_FILE = METRICS_DIR / "phase2_setfit_nested_cv.csv"
PHASE2_SETFIT_NESTED_INNER_FILE = METRICS_DIR / "phase2_setfit_nested_inner_scores.csv"

# =============================================================================
# 6. Famílias B e C — Embeddings Congelados, SetFit e Encoders (Fase 2)
# =============================================================================
ENCODER_MAX_LENGTH = 160
ENCODER_PATIENCE = 3
ENCODER_WEIGHT_DECAY = 0.01
ENCODER_WARMUP_RATIO = 0.10
ENCODER_MAX_GRAD_NORM = 1.0

# Família B — Parte 1: Embeddings congelados + Regressão Logística
FAMILY_B_EMBEDDING_MODELS = {
    "e5_base": {
        "label": "multilingual-E5 + Regressão Logística",
        "hf_id": "intfloat/multilingual-e5-base",
        "query_prefix": "query: ",
        "batch_size": 32,
        "optional": False,
    },
    "bge_m3": {
        "label": "BGE-M3 + Regressão Logística",
        "hf_id": "BAAI/bge-m3",
        "query_prefix": "",
        "batch_size": 16,
        "optional": True,
    },
}
FAMILY_B_LOGREG_C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]

# Família B — Parte 2: SetFit (ajuste contrastivo de pares + cabeça linear)
SETFIT_CONFIG = {
    "key": "setfit_e5",
    "label": "SetFit (multilingual-E5)",
    "hf_id": "intfloat/multilingual-e5-base",
    "query_prefix": "query: ",
    "batch_size": 16,
    "grad_accum": 2,
    "num_epochs": 1,
    "body_learning_rate": 2e-5,
    "num_iterations_grid": [1, 2],
    "head_C_grid": [0.1, 1.0, 10.0],
}

# Família C: Encoders fine-tunados (5 obrigatórios no núcleo + 3 opcionais)
FAMILY_C_MODELS = {
    "bertimbau_base": {
        "label": "BERTimbau Base",
        "hf_id": "neuralmind/bert-base-portuguese-cased",
        "batch_size": 16,
        "grad_accum": 1,
        "gradient_checkpointing": False,
        "optional": False,
    },
    "bertimbau_large": {
        "label": "BERTimbau Large",
        "hf_id": "neuralmind/bert-large-portuguese-cased",
        "batch_size": 8,
        "grad_accum": 2,
        "gradient_checkpointing": True,
        "optional": False,
    },
    "bertabaporu": {
        "label": "BERTabaporu",
        "hf_id": "pablocosta/bertabaporu-base-uncased",
        "batch_size": 16,
        "grad_accum": 1,
        "gradient_checkpointing": False,
        "optional": False,
    },
    "albertina_100m": {
        "label": "Albertina PT-BR 100M",
        "hf_id": "PORTULAN/albertina-100m-portuguese-ptbr-encoder",
        "batch_size": 16,
        "grad_accum": 1,
        "gradient_checkpointing": False,
        "optional": False,
    },
    "xlm_roberta_base": {
        "label": "XLM-RoBERTa base",
        "hf_id": "FacebookAI/xlm-roberta-base",
        "batch_size": 8,
        "grad_accum": 2,
        "gradient_checkpointing": True,
        "optional": False,
    },
    "albertina_900m": {
        "label": "Albertina PT-BR 900M",
        "hf_id": "PORTULAN/albertina-900m-portuguese-ptbr-encoder",
        "batch_size": 4,
        "grad_accum": 4,
        "gradient_checkpointing": True,
        "optional": True,
    },
    "xlm_roberta_large": {
        "label": "XLM-RoBERTa large",
        "hf_id": "FacebookAI/xlm-roberta-large",
        "batch_size": 8,
        "grad_accum": 2,
        "gradient_checkpointing": True,
        "optional": True,
    },
    "mdeberta_v3": {
        "label": "mDeBERTa-v3 base",
        "hf_id": "microsoft/mdeberta-v3-base",
        "batch_size": 8,
        "grad_accum": 2,
        "gradient_checkpointing": False,
        "optional": True,
    },
}

# Arquivos de saída da Fase 2
PHASE2_LR_GRID_FILE = METRICS_DIR / "phase2_lr_search.csv"
PHASE2_SEEDS_FILE = METRICS_DIR / "phase2_seeds_runs.csv"
PHASE2_CV_FOLDS_FILE = METRICS_DIR / "phase2_family_b_cv_folds.csv"
PHASE2_RESULTS_FILE = METRICS_DIR / "phase2_results.csv"
PHASE2_REPORT_FILE = METRICS_DIR / "phase2_report.json"
PHASE2_CACHE_FILE = METRICS_DIR / "phase2_runs_cache.json"
PHASE2_VAL_PREDICTIONS_FILE = PREDICTIONS_DIR / "phase2_val_predictions.csv"
PHASE2_CV_PREDICTIONS_FILE = PREDICTIONS_DIR / "phase2_family_b_cv_oof_predictions.csv"

# Checkpoints dos encoders fine-tunados (pesos da melhor época por modelo e seed). Ficam fora
# do Git (`models/` está no .gitignore) e são usados no ensemble (Fase 4) e no teste (Fase 5).
ENCODER_CHECKPOINTS_DIR = ROOT_DIR / "models" / "encoders"

# =============================================================================
# 7. Família D — LLMs (Fase 3)
# =============================================================================
# Dois LLMs (Sabiá e GPT), em zero-shot e few-shot.
#
# `price_in` / `price_out`: preço por 1 milhão de tokens, na moeda `currency`.
# `est_output_tokens`: tokens de saída por texto usados na estimativa prévia de custo
#   (a resposta tem ~10 tokens; modelos com raciocínio cobram o raciocínio como saída).
# `temperature`: valor PEDIDO (0.0). Se o provedor rejeita o parâmetro, a chamada é refeita sem
#   ele e o valor efetivamente enviado fica em `temperature_sent` de cada resposta salva. Nas
#   execuções registradas, os dois provedores rejeitaram o parâmetro: nenhuma chamada o enviou,
#   então a temperatura NÃO foi controlada (vale a padrão de cada API).
# O plano previa 3 LLMs; só estes 2 foram executados (ver README, "Etapas omitidas").
LLM_MODELS = {
    "sabia": {
        "label": "Sabiá S5 (Maritaca)",
        "provider": "maritaca",
        "model": "S5-free",
        "api_key_env": "MARITACA_API_KEY",
        "base_url": "https://chat.maritaca.ai/api",
        # ATENÇÃO: os preços abaixo são os do Sabiá-4 (R$ 5 / R$ 20), não os do modelo chamado.
        # O `S5-free` é uma oferta gratuita e temporária; o S5 pago custa R$ 0,50 / R$ 2,50.
        # Os custos do Sabiá nas Fases 3 e 5 estão, portanto, superestimados em cerca de 8 vezes.
        "price_in": 5.00,
        "price_out": 20.00,
        "currency": "BRL",
        "temperature": 0.0,
        "est_output_tokens": 50,
    },
    "gpt": {
        "label": "GPT-6.1 Sol (OpenAI)",
        "provider": "openai",
        "model": "gpt-6.1-sol",
        "api_key_env": "OPENAI_API_KEY",
        "base_url": None,
        "price_in": 2.00,
        "price_out": 10.00,
        "currency": "USD",
        "temperature": 0.0,
        "est_output_tokens": 200,
    },
}
LLM_SETTINGS = ["zero_shot", "few_shot"]
LLM_FEW_SHOT_K = 8                 # exemplos fixos, 2 por combinação classe x fonte, tirados do treino (572)
LLM_MAX_OUTPUT_TOKENS = 8192       # folga para o raciocínio interno dos modelos que raciocinam
LLM_MAX_WORKERS = 4                # chamadas simultâneas por modelo
LLM_MAX_RETRIES = 5
LLM_BRL_PER_USD = 5.14             # câmbio informado na página de preços da Maritaca (2026-11-15)
LLM_CHARS_PER_TOKEN = 3.0          # aproximação conservadora para a estimativa prévia (português)

PHASE3_PROMPTS_FILE = LLM_RESPONSES_DIR / "phase3_prompts.json"
PHASE3_COST_ESTIMATE_FILE = METRICS_DIR / "phase3_cost_estimate.csv"
PHASE3_RESULTS_FILE = METRICS_DIR / "phase3_results.csv"
PHASE3_REPORT_FILE = METRICS_DIR / "phase3_report.json"
PHASE3_VAL_PREDICTIONS_FILE = PREDICTIONS_DIR / "phase3_val_predictions.csv"

# =============================================================================
# 8. Avaliação Final e Escolha do Modelo (Fase 5)
# =============================================================================
PHASE5_TEST_RESULTS_FILE = METRICS_DIR / "phase5_test_results.csv"
PHASE5_TEST_SEEDS_FILE = METRICS_DIR / "phase5_test_seeds_runs.csv"
PHASE5_SUBGROUPS_FILE = METRICS_DIR / "phase5_test_subgroups.csv"
PHASE5_PAIRWISE_STATS_FILE = METRICS_DIR / "phase5_pairwise_tests.csv"
PHASE5_ERROR_ANALYSIS_FILE = METRICS_DIR / "phase5_error_analysis.csv"
PHASE5_ERROR_SUMMARY_FILE = METRICS_DIR / "phase5_error_summary.csv"
PHASE5_EXPLAINABILITY_FILE = METRICS_DIR / "phase5_explainability_terms.csv"
PHASE5_REPORT_FILE = METRICS_DIR / "phase5_report.json"
PHASE5_TEST_PREDICTIONS_FILE = PREDICTIONS_DIR / "phase5_test_predictions.csv"

# =============================================================================
# 9. Receita de Aplicação no Protocolo do MISO-BR (Fase 6, complementar)
# =============================================================================
# Configuração dos modelos aplicados à base própria:
# receita da Fase 2 com texto em minúsculas e sem `url`, 4 épocas fixas (mediana da melhor época
# na Fase 2) e ensemble das 3 seeds. Avaliada aqui como candidato extra (572 -> 144 -> 180)
APP_RECIPE_EPOCHS = 4
APP_RECIPE_LR = 2e-5
APP_RECIPE_CANDIDATES = {
    "bertabaporu_app": {"base": "bertabaporu", "label": "BERTabaporu · receita de aplicação"},
    "bertimbau_large_app": {"base": "bertimbau_large", "label": "BERTimbau Large · receita de aplicação (minúsculas)"},
}
APP_RECIPE_CHECKPOINTS_DIR = ROOT_DIR / "models" / "encoders_aplicacao"

PHASE6_RESULTS_FILE = METRICS_DIR / "phase6_app_recipe_results.csv"
PHASE6_SEEDS_FILE = METRICS_DIR / "phase6_app_recipe_seeds.csv"
PHASE6_PAIRWISE_FILE = METRICS_DIR / "phase6_app_recipe_pairwise.csv"
PHASE6_REPORT_FILE = METRICS_DIR / "phase6_app_recipe_report.json"
PHASE6_CACHE_FILE = METRICS_DIR / "phase6_runs_cache.json"
PHASE6_TEST_PREDICTIONS_FILE = PREDICTIONS_DIR / "phase6_app_recipe_test_predictions.csv"


def ensure_directories() -> None:
    """Garante que toda a árvore de diretórios do projeto exista."""
    for directory in [
        RAW_MISO_BR_DIR,
        RAW_UNLABELED_DIR,
        SPLITS_DIR,
        NOTEBOOKS_DIR,
        METRICS_DIR,
        PREDICTIONS_DIR,
        LLM_RESPONSES_DIR,
        FIGURES_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
