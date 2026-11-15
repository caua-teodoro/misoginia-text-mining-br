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
