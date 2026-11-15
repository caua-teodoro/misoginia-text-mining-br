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

# =============================================================================
# 4. Hiperparâmetros Base para Fases Posteriores
# =============================================================================
ENCODER_LR_GRID = [2e-5, 3e-5, 5e-5]
ENCODER_MAX_EPOCHS = 10
LLM_TEMPERATURE = 0.0
BOOTSTRAP_N_ITERATIONS = 2000
BOOTSTRAP_CI_LEVEL = 0.95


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
