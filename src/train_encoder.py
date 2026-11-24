"""
Módulo de embeddings congelados, SetFit, fine-tuning de encoders e TAPT
(Fase 2 — Famílias B e C; suporte à Fase 4 — Família E) do projeto MISO-BR:

- Família B (Embeddings congelados e aprendizado contrastivo):
  1. `multilingual-E5` (`intfloat/multilingual-e5-base`) + Regressão Logística:
     busca de `C` na validação fixa (572 -> 144) e avaliação na CV 5 x 3 (716).
  2. `SetFit` (`intfloat/multilingual-e5-base`): ajuste fino contrastivo com pares
     de sentenças + cabeça de Regressão Logística; busca na validação (seed 42),
     avaliação com 3 seeds no split fixo (572 -> 144) e na CV 5 x 3 (716).
  3. Opcional: `BGE-M3` (`BAAI/bge-m3`).

- Família C (Encoders fine-tunados):
  1. Núcleo obrigatório: `BERTimbau Base`, `BERTimbau Large`, `BERTabaporu`,
     `Albertina PT-BR 100M` e `XLM-RoBERTa base`.
  2. Opcionais parametrizados: `Albertina PT-BR 900M`, `XLM-RoBERTa large`, `mDeBERTa-v3`.
  3. Protocolo: busca pequena de learning rate (`2e-5`, `3e-5`, `5e-5`) na validação
     (até 10 épocas com early stopping monitorando F1-macro) e avaliação com 3 seeds
     (`42`, `100`, `2024`) no split fixo, reportando média ± desvio padrão e tempo de treino.

O conjunto de teste (`test.csv`, 180 exemplos) não é lido em nenhum ponto deste módulo.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import platform
import random
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    get_linear_schedule_with_warmup,
    logging as hf_logging,
)

from src.config import (
    CONFIDENCE_COL,
    ENCODER_LR_GRID,
    ENCODER_MAX_EPOCHS,
    ENCODER_MAX_GRAD_NORM,
    ENCODER_MAX_LENGTH,
    ENCODER_PATIENCE,
    ENCODER_WARMUP_RATIO,
    ENCODER_WEIGHT_DECAY,
    FAMILY_B_EMBEDDING_MODELS,
    FAMILY_B_LOGREG_C_GRID,
    FAMILY_C_MODELS,
    FIGURES_DIR,
    ID_COL,
    LABEL_COL,
    METRICS_DIR,
    PHASE1_REPORT_FILE,
    PHASE2_CACHE_FILE,
    PHASE2_CV_FOLDS_FILE,
    PHASE2_CV_PREDICTIONS_FILE,
    PHASE2_LR_GRID_FILE,
    PHASE2_REPORT_FILE,
    PHASE2_RESULTS_FILE,
    PHASE2_SEEDS_FILE,
    PHASE2_VAL_PREDICTIONS_FILE,
    PREDICTIONS_DIR,
    REFERENCE_BASELINES,
    SEED,
    SETFIT_CONFIG,
    SOURCE_COL,
    TEXT_COL,
    TRANSFORMER_SEEDS,
    ensure_directories,
)
from src.evaluate import METRIC_NAMES, compute_metrics, corrected_resampled_ttest
from src.features import SOURCE_KEYS, build_full_train

hf_logging.set_verbosity_error()
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

CONFIDENCE_KEYS = {"unanimous": "unanimous", "majority": "majority"}


# =============================================================================
# 1. Reprodutibilidade, Dispositivo e Utilitários de Memória
# =============================================================================
def set_all_seeds(seed: int = SEED) -> None:
    """Fixa seeds de Python, NumPy e PyTorch (CPU e CUDA) para reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Retorna o dispositivo de execução (`cuda` se disponível, caso contrário `cpu`)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_amp_config(device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """
    Configuração de precisão mista (AMP):
    Em GPUs Ampere+ (como a RTX 3050), `bfloat16` oferece a mesma faixa dinâmica do
    `float32` (evitando underflow/overflow em modelos como DeBERTa-v2 / Albertina e Large)
    sem necessidade de GradScaler.
    Retorna `(use_amp, amp_dtype, use_grad_scaler)`.
    """
    if device.type != "cuda":
        return False, torch.float32, False
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


def clear_gpu_memory() -> None:
    """Libera referências órfãs do coletor de lixo e esvazia o cache da GPU."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def subgroup_f1_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    df_meta: pd.DataFrame,
) -> dict[str, float]:
    """Calcula o F1-macro separado por `source` (twitter vs. olid-br) e `confidence_label`."""
    scores: dict[str, float] = {}
    sources = df_meta[SOURCE_COL].astype(str).to_numpy()
    for src_val, src_key in SOURCE_KEYS.items():
        mask = sources == src_val
        scores[f"f1_macro_{src_key}"] = (
            compute_metrics(y_true[mask], y_pred[mask])["f1_macro"] if mask.any() else float("nan")
        )

    if CONFIDENCE_COL in df_meta.columns:
        confs = df_meta[CONFIDENCE_COL].astype(str).to_numpy()
        for conf_val, conf_key in CONFIDENCE_KEYS.items():
            mask = confs == conf_val
            scores[f"f1_macro_{conf_key}"] = (
                compute_metrics(y_true[mask], y_pred[mask])["f1_macro"] if mask.any() else float("nan")
            )
    return scores


def _load_runs_cache() -> dict[str, Any]:
    if PHASE2_CACHE_FILE.exists():
        try:
            with open(PHASE2_CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_runs_cache(cache: dict[str, Any]) -> None:
    ensure_directories()
    with open(PHASE2_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)


# =============================================================================
# 2. Família B — Parte 1: Embeddings Congelados + Regressão Logística
# =============================================================================
def _mean_pooling_and_normalize(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean pooling ponderado pela máscara de atenção seguido de normalização L2."""
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    sum_embeddings = torch.sum(last_hidden_state.float() * mask_expanded, dim=1)
    sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    pooled = sum_embeddings / sum_mask
    return F.normalize(pooled, p=2, dim=1)


def extract_frozen_embeddings(
    model_key: str,
    texts: list[str],
    ids: list[str] | None = None,
    max_length: int = ENCODER_MAX_LENGTH,
    use_disk_cache: bool = True,
) -> tuple[np.ndarray, float]:
    """
    Extrai embeddings L2-normalizados com pesos congelados para uma lista de textos.
    Retorna `(embeddings_array, elapsed_seconds)`.
    """
    ensure_directories()
    cfg = FAMILY_B_EMBEDDING_MODELS[model_key]
    cache_path = PREDICTIONS_DIR / f"cache_frozen_emb_{model_key}_{len(texts)}.npz"

    if use_disk_cache and cache_path.exists() and ids is not None:
        data = np.load(cache_path, allow_pickle=True)
        if list(data["ids"]) == list(ids):
            return data["embeddings"].astype(np.float64), float(data["extract_time_s"])

    device = get_device()
    use_amp, amp_dtype, _ = get_amp_config(device)
    prefix = cfg.get("query_prefix", "")
    prefixed_texts = [f"{prefix}{t}" for t in texts]
    batch_size = int(cfg.get("batch_size", 32))

    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"])
    model = AutoModel.from_pretrained(cfg["hf_id"]).to(device)
    model.eval()

    t0 = time.perf_counter()
    all_vecs = []
    with torch.no_grad():
        for start in range(0, len(prefixed_texts), batch_size):
            batch_texts = prefixed_texts[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(**enc)
            emb = _mean_pooling_and_normalize(outputs.last_hidden_state, enc["attention_mask"])
            all_vecs.append(emb.cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    embeddings = np.vstack(all_vecs).astype(np.float64)

    del model, tokenizer
    clear_gpu_memory()

    if use_disk_cache and ids is not None:
        np.savez_compressed(
            cache_path,
            ids=np.asarray(ids, dtype=str),
            embeddings=embeddings,
            extract_time_s=np.float64(elapsed_s),
        )

    return embeddings, elapsed_s


def run_frozen_embeddings_experiment(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_full: pd.DataFrame,
    folds: list[dict[str, Any]],
    include_optional: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Executa a Parte 1 da Família B (`multilingual-E5 + Regressão Logística`, e `BGE-M3` se opcional):
    1. Extrai os embeddings congelados dos 716 exemplos (`df_full`), que já contêm os
       572 de `df_train` e os 144 de `df_val`.
    2. Escolhe o hiperparâmetro `C` na validação fixa (572 -> 144) por maior F1-macro.
    3. Avalia o melhor `C` na validação fixa (execução única: o modelo é determinístico)
       e nos 15 folds da CV 5 x 3.
    """
    lr_grid_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    cv_fold_rows: list[dict[str, Any]] = []
    val_pred_frames: list[pd.DataFrame] = []
    cv_oof_frames: list[pd.DataFrame] = []

    full_ids = df_full[ID_COL].astype(str).tolist()
    id_to_pos = {sid: idx for idx, sid in enumerate(full_ids)}
    train_pos = np.asarray([id_to_pos[sid] for sid in df_train[ID_COL].astype(str)], dtype=int)
    val_pos = np.asarray([id_to_pos[sid] for sid in df_val[ID_COL].astype(str)], dtype=int)

    y_train = df_train[LABEL_COL].to_numpy(dtype=int)
    y_val = df_val[LABEL_COL].to_numpy(dtype=int)
    y_full = df_full[LABEL_COL].to_numpy(dtype=int)
    val_ids = df_val[ID_COL].astype(str).to_numpy()

    for model_key, cfg in FAMILY_B_EMBEDDING_MODELS.items():
        if cfg.get("optional", False) and not include_optional:
            continue

        if verbose:
            print(f"[Família B · Congelado] Extraindo embeddings de {cfg['label']} ({cfg['hf_id']})...")

        X_full, extract_full_s = extract_frozen_embeddings(
            model_key=model_key,
            texts=df_full[TEXT_COL].astype(str).tolist(),
            ids=full_ids,
        )
        time_per_text_s = extract_full_s / len(df_full)
        X_train = X_full[train_pos]
        X_val = X_full[val_pos]

        # 1. Busca de C na validação fixa (572 -> 144)
        best_c = FAMILY_B_LOGREG_C_GRID[0]
        best_val_f1 = -1.0
        best_val_roc = -1.0
        best_fit_out: dict[str, Any] = {}

        for config_id, c_val in enumerate(FAMILY_B_LOGREG_C_GRID):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf = LogisticRegression(C=c_val, max_iter=5000, random_state=SEED)
                t0 = time.perf_counter()
                clf.fit(X_train, y_train)
                fit_s = time.perf_counter() - t0

                t0 = time.perf_counter()
                y_pred = clf.predict(X_val).astype(int)
                y_prob = clf.predict_proba(X_val)[:, 1]
                y_margin = clf.decision_function(X_val)
                pred_s = time.perf_counter() - t0

            metrics = compute_metrics(y_val, y_pred, y_prob)
            lr_grid_rows.append(
                {
                    "family": "B",
                    "model_key": model_key,
                    "model": cfg["label"],
                    "config_id": config_id,
                    "hyperparam_name": "C",
                    "hyperparam_value": c_val,
                    "params": json.dumps({"C": c_val}),
                    "best_epoch": 1,
                    "train_time_s": time_per_text_s * len(df_train) + fit_s,
                    **{f"val_{k}": v for k, v in metrics.items()},
                }
            )
            if (metrics["f1_macro"] > best_val_f1) or (
                math.isclose(metrics["f1_macro"], best_val_f1, rel_tol=1e-9, abs_tol=1e-9)
                and metrics["roc_auc"] > best_val_roc
            ):
                best_val_f1 = metrics["f1_macro"]
                best_val_roc = metrics["roc_auc"]
                best_c = c_val
                best_fit_out = {
                    "metrics": metrics,
                    "y_pred": y_pred,
                    "y_prob": y_prob,
                    "y_margin": y_margin,
                    "fit_s": fit_s,
                    "pred_s": pred_s,
                }

        if verbose:
            print(
                f"  -> Melhor C na validação: C={best_c} | "
                f"val F1-macro={best_val_f1:.4f} | ROC-AUC={best_val_roc:.4f}"
            )

        # 2. Registro no split fixo (tabela unificada com a Família C). O modelo é determinístico
        #    (extrator congelado + Regressão Logística convexa): há uma única execução, sem
        #    variação entre seeds, e por isso uma única linha (desvio padrão não se aplica).
        sub_scores_val = subgroup_f1_scores(y_val, best_fit_out["y_pred"], df_val)
        train_total_s = time_per_text_s * len(df_train) + best_fit_out["fit_s"]
        latency_ms_1k = (time_per_text_s * len(df_val) + best_fit_out["pred_s"]) / len(df_val) * 1e6

        for seed in [SEED]:
            seed_rows.append(
                {
                    "family": "B",
                    "model_key": model_key,
                    "model": cfg["label"],
                    "hf_id": cfg["hf_id"],
                    "seed": seed,
                    "params": json.dumps({"C": best_c}),
                    "best_epoch": 1,
                    **{f"val_{k}": v for k, v in best_fit_out["metrics"].items()},
                    **{f"val_{k}": v for k, v in sub_scores_val.items()},
                    "train_time_s": train_total_s,
                    "latency_ms_per_1k": latency_ms_1k,
                }
            )
            val_pred_frames.append(
                pd.DataFrame(
                    {
                        "family": "B",
                        "model_key": model_key,
                        "model": cfg["label"],
                        "seed": seed,
                        ID_COL: val_ids,
                        "y_true": y_val,
                        "y_pred": best_fit_out["y_pred"],
                        "y_prob": best_fit_out["y_prob"],
                        "y_score": best_fit_out["y_margin"],
                        "score_kind": "margin",
                    }
                )
            )

        # 3. Avaliação nos 15 folds da CV 5 x 3 sobre o treino original (716)
        for fold in folds:
            tr_idx = np.asarray(fold["train_indices"], dtype=int)
            va_idx = np.asarray(fold["val_indices"], dtype=int)
            clf_cv = LogisticRegression(C=best_c, max_iter=5000, random_state=SEED)
            t0 = time.perf_counter()
            clf_cv.fit(X_full[tr_idx], y_full[tr_idx])
            fit_cv_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            y_pred_cv = clf_cv.predict(X_full[va_idx]).astype(int)
            y_prob_cv = clf_cv.predict_proba(X_full[va_idx])[:, 1]
            pred_cv_s = time.perf_counter() - t0

            m_cv = compute_metrics(y_full[va_idx], y_pred_cv, y_prob_cv)
            sub_cv = subgroup_f1_scores(y_full[va_idx], y_pred_cv, df_full.iloc[va_idx])

            cv_fold_rows.append(
                {
                    "family": "B",
                    "model_key": model_key,
                    "model": cfg["label"],
                    "repeat": fold["repeat"],
                    "fold": fold["fold"],
                    "n_train": len(tr_idx),
                    "n_val": len(va_idx),
                    **m_cv,
                    **sub_cv,
                    "train_time_s": time_per_text_s * len(tr_idx) + fit_cv_s,
                    "latency_ms_per_1k": (time_per_text_s * len(va_idx) + pred_cv_s) / len(va_idx) * 1e6,
                }
            )
            cv_oof_frames.append(
                pd.DataFrame(
                    {
                        "family": "B",
                        "model_key": model_key,
                        "model": cfg["label"],
                        "repeat": fold["repeat"],
                        "fold": fold["fold"],
                        "row_index_in_716": va_idx,
                        ID_COL: np.asarray(full_ids)[va_idx],
                        "y_true": y_full[va_idx],
                        "y_pred": y_pred_cv,
                        "y_prob": y_prob_cv,
                        "y_score": y_prob_cv,
                        "score_kind": "proba",
                    }
                )
            )

        if verbose:
            cv_df_tmp = pd.DataFrame([r for r in cv_fold_rows if r["model_key"] == model_key])
            print(
                f"  -> CV 5x3 (15 folds): F1-macro = {cv_df_tmp['f1_macro'].mean():.4f} "
                f"± {cv_df_tmp['f1_macro'].std(ddof=1):.4f}"
            )

    return {
        "lr_grid_rows": lr_grid_rows,
        "seed_rows": seed_rows,
        "cv_fold_rows": cv_fold_rows,
        "val_pred_frames": val_pred_frames,
        "cv_oof_frames": cv_oof_frames,
    }


# =============================================================================
# 3. Família B — Parte 2: SetFit (Ajuste Contrastivo de Sentenças + LR)
# =============================================================================
class _ContrastivePairDataset(Dataset):
    """Dataset de pares de textos `(text_a, text_b, label_target)` para o estágio contrastivo do SetFit."""

    def __init__(self, pairs: list[tuple[str, str, float]]):
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[str, str, float]:
        return self.pairs[idx]


def _generate_setfit_pairs(
    texts: list[str],
    labels: np.ndarray,
    num_iterations: int,
    seed: int,
) -> list[tuple[str, str, float]]:
    """
    Gera pares contrastivos segundo Tunstall et al. (2022):
    Para cada exemplo `i` e cada iteração `1..num_iterations`, sorteia 1 exemplo positivo
    da mesma classe (`target = 1.0`) e 1 exemplo negativo da classe oposta (`target = 0.0`).
    """
    rng = random.Random(seed)
    pos_indices = np.where(labels == 1)[0].tolist()
    neg_indices = np.where(labels == 0)[0].tolist()
    pairs: list[tuple[str, str, float]] = []

    for _ in range(num_iterations):
        for idx, (text_i, label_i) in enumerate(zip(texts, labels)):
            same_pool = pos_indices if label_i == 1 else neg_indices
            diff_pool = neg_indices if label_i == 1 else pos_indices

            same_idx = rng.choice(same_pool)
            if len(same_pool) > 1 and same_idx == idx:
                same_idx = rng.choice([j for j in same_pool if j != idx])
            diff_idx = rng.choice(diff_pool)

            pairs.append((text_i, texts[same_idx], 1.0))
            pairs.append((text_i, texts[diff_idx], 0.0))

    rng.shuffle(pairs)
    return pairs


def _encode_texts_with_model(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    device: torch.device,
    batch_size: int = 32,
    max_length: int = ENCODER_MAX_LENGTH,
) -> np.ndarray:
    """Extrai embeddings normalizados de um encoder já carregado na memória."""
    model.eval()
    use_amp, amp_dtype, _ = get_amp_config(device)
    vecs = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(**enc)
            emb = _mean_pooling_and_normalize(out.last_hidden_state, enc["attention_mask"])
            vecs.append(emb.cpu().numpy())
    return np.vstack(vecs).astype(np.float64)


def fit_and_eval_setfit_single(
    texts_train: list[str],
    y_train: np.ndarray,
    texts_eval: list[str],
    y_eval: np.ndarray,
    num_iterations: int,
    head_C: float = 1.0,
    seed: int = SEED,
) -> dict[str, Any]:
    """
    Treina um modelo SetFit (Estágio 1: ajuste fino contrastivo com CosineSimilarityLoss;
    Estágio 2: cabeça LogisticRegression) e avalia em `texts_eval`.
    """
    set_all_seeds(seed)
    device = get_device()
    use_amp, amp_dtype, use_scaler = get_amp_config(device)

    hf_id = SETFIT_CONFIG["hf_id"]
    prefix = SETFIT_CONFIG.get("query_prefix", "")
    batch_size = int(SETFIT_CONFIG["batch_size"])
    grad_accum = int(SETFIT_CONFIG.get("grad_accum", 2))
    lr = float(SETFIT_CONFIG["body_learning_rate"])

    prefixed_train = [f"{prefix}{t}" for t in texts_train]
    prefixed_eval = [f"{prefix}{t}" for t in texts_eval]

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id)
    # Congela a tabela de embeddings de 250k tokens do XLM-R/E5 para evitar alocar
    # 1,5 GB de estados do AdamW em tokens de outros idiomas e focar nas 12 camadas Transformer
    if hasattr(model, "embeddings"):
        for param in model.embeddings.parameters():
            param.requires_grad = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.to(device)

    t0 = time.perf_counter()
    pairs = _generate_setfit_pairs(prefixed_train, y_train, num_iterations=num_iterations, seed=seed)

    def collate_pairs(batch: list[tuple[str, str, float]]):
        texts_a = [b[0] for b in batch]
        texts_b = [b[1] for b in batch]
        targets = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        enc_a = tokenizer(
            texts_a, padding=True, truncation=True, max_length=ENCODER_MAX_LENGTH, return_tensors="pt"
        )
        enc_b = tokenizer(
            texts_b, padding=True, truncation=True, max_length=ENCODER_MAX_LENGTH, return_tensors="pt"
        )
        return enc_a, enc_b, targets

    gen = torch.Generator()
    gen.manual_seed(seed)
    loader = DataLoader(
        _ContrastivePairDataset(pairs),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_pairs,
        generator=gen,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=lr, weight_decay=ENCODER_WEIGHT_DECAY, foreach=False
    )
    steps_per_epoch = math.ceil(len(loader) / grad_accum)
    total_steps = steps_per_epoch * int(SETFIT_CONFIG["num_epochs"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * ENCODER_WARMUP_RATIO)),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    model.train()
    for _ in range(int(SETFIT_CONFIG["num_epochs"])):
        optimizer.zero_grad(set_to_none=True)
        for step_idx, (enc_a, enc_b, targets) in enumerate(loader, start=1):
            enc_a = {k: v.to(device) for k, v in enc_a.items()}
            enc_b = {k: v.to(device) for k, v in enc_b.items()}
            targets = targets.to(device)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out_a = model(**enc_a)
                out_b = model(**enc_b)
                emb_a = _mean_pooling_and_normalize(out_a.last_hidden_state, enc_a["attention_mask"])
                emb_b = _mean_pooling_and_normalize(out_b.last_hidden_state, enc_b["attention_mask"])
                cos_sim = torch.sum(emb_a * emb_b, dim=1)
                loss = F.mse_loss(cos_sim, targets) / grad_accum

            scaler.scale(loss).backward()
            if step_idx % grad_accum == 0 or step_idx == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, ENCODER_MAX_GRAD_NORM, foreach=False)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

    X_tr_emb = _encode_texts_with_model(model, tokenizer, prefixed_train, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    body_time_s = time.perf_counter() - t0

    # Extração na avaliação (medida para latência)
    t_eval0 = time.perf_counter()
    X_ev_emb = _encode_texts_with_model(model, tokenizer, prefixed_eval, device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    eval_encode_s = time.perf_counter() - t_eval0

    del model, tokenizer, optimizer, scheduler, scaler
    clear_gpu_memory()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf = LogisticRegression(C=head_C, max_iter=5000, random_state=seed)
        t_head0 = time.perf_counter()
        clf.fit(X_tr_emb, y_train)
        head_fit_s = time.perf_counter() - t_head0

        t_pred0 = time.perf_counter()
        y_pred = clf.predict(X_ev_emb).astype(int)
        y_prob = clf.predict_proba(X_ev_emb)[:, 1]
        y_margin = clf.decision_function(X_ev_emb)
        head_pred_s = time.perf_counter() - t_pred0

    return {
        "metrics": compute_metrics(y_eval, y_pred, y_prob),
        "y_pred": y_pred,
        "y_prob": y_prob,
        "y_margin": y_margin,
        "X_tr_emb": X_tr_emb,
        "X_ev_emb": X_ev_emb,
        "body_time_s": body_time_s,
        "eval_encode_s": eval_encode_s,
        "train_time_s": body_time_s + head_fit_s,
        "latency_ms_per_1k": (eval_encode_s + head_pred_s) / len(y_eval) * 1e6,
    }


def run_setfit_experiment(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_full: pd.DataFrame,
    folds: list[dict[str, Any]],
    run_cv: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Executa o SetFit (Família B):
    1. Na `seed = 42`, escolhe `num_iterations` e `C` (grades em `SETFIT_CONFIG`)
       na validação fixa (572 -> 144).
    2. Avalia a melhor configuração nas 3 seeds (`42`, `100`, `2024`) no split fixo.
    3. Avalia também nos 15 folds da CV 5 x 3 (conforme protocolo da Família B).
    """
    cache = _load_runs_cache()
    setfit_cache = cache.setdefault("setfit", {})

    texts_train = df_train[TEXT_COL].astype(str).tolist()
    y_train = df_train[LABEL_COL].to_numpy(dtype=int)
    texts_val = df_val[TEXT_COL].astype(str).tolist()
    y_val = df_val[LABEL_COL].to_numpy(dtype=int)
    val_ids = df_val[ID_COL].astype(str).to_numpy()

    model_key = SETFIT_CONFIG["key"]
    model_label_str = SETFIT_CONFIG["label"]
    hf_id = SETFIT_CONFIG["hf_id"]

    lr_grid_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    cv_fold_rows: list[dict[str, Any]] = []
    val_pred_frames: list[pd.DataFrame] = []
    cv_oof_frames: list[pd.DataFrame] = []

    best_num_iter = SETFIT_CONFIG["num_iterations_grid"][0]
    best_head_c = SETFIT_CONFIG["head_C_grid"][0]
    best_val_f1 = -1.0
    best_val_roc = -1.0
    best_seed42_out: dict[str, Any] = {}

    if "grid_search" in setfit_cache:
        gs = setfit_cache["grid_search"]
        lr_grid_rows = gs["lr_grid_rows"]
        best_num_iter = int(gs["best_num_iter"])
        best_head_c = float(gs["best_head_c"])
        best_val_f1 = float(gs["best_val_f1"])
        best_seed42_out = gs["best_seed42_out"]
    else:
        config_id = 0
        for num_iter in SETFIT_CONFIG["num_iterations_grid"]:
            if verbose:
                print(f"[Família B · SetFit] Ajustando corpo contrastivo (seed={SEED}, num_iterations={num_iter})...")
            base_out = fit_and_eval_setfit_single(
                texts_train, y_train, texts_val, y_val, num_iterations=num_iter, head_C=1.0, seed=SEED
            )
            X_tr_emb, X_ev_emb = base_out["X_tr_emb"], base_out["X_ev_emb"]

            for head_c in SETFIT_CONFIG["head_C_grid"]:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    clf = LogisticRegression(C=head_c, max_iter=5000, random_state=SEED)
                    t0 = time.perf_counter()
                    clf.fit(X_tr_emb, y_train)
                    head_fit_s = time.perf_counter() - t0

                    t0 = time.perf_counter()
                    y_pred = clf.predict(X_ev_emb).astype(int)
                    y_prob = clf.predict_proba(X_ev_emb)[:, 1]
                    y_margin = clf.decision_function(X_ev_emb)
                    head_pred_s = time.perf_counter() - t0

                metrics = compute_metrics(y_val, y_pred, y_prob)
                train_s = base_out["body_time_s"] + head_fit_s
                lat_ms = (base_out["eval_encode_s"] + head_pred_s) / len(y_val) * 1e6

                lr_grid_rows.append(
                    {
                        "family": "B",
                        "model_key": model_key,
                        "model": model_label_str,
                        "config_id": config_id,
                        "hyperparam_name": "num_iterations,C",
                        "hyperparam_value": f"{num_iter},{head_c}",
                        "params": json.dumps({"num_iterations": num_iter, "C": head_c}),
                        "best_epoch": 1,
                        "train_time_s": train_s,
                        **{f"val_{k}": v for k, v in metrics.items()},
                    }
                )
                if (metrics["f1_macro"] > best_val_f1) or (
                    math.isclose(metrics["f1_macro"], best_val_f1, rel_tol=1e-9, abs_tol=1e-9)
                    and metrics["roc_auc"] > best_val_roc
                ):
                    best_val_f1 = metrics["f1_macro"]
                    best_val_roc = metrics["roc_auc"]
                    best_num_iter = num_iter
                    best_head_c = head_c
                    best_seed42_out = {
                        "metrics": metrics,
                        "y_pred": y_pred.tolist(),
                        "y_prob": y_prob.tolist(),
                        "y_margin": y_margin.tolist(),
                        "train_time_s": train_s,
                        "latency_ms_per_1k": lat_ms,
                    }
                config_id += 1

        setfit_cache["grid_search"] = {
            "lr_grid_rows": lr_grid_rows,
            "best_num_iter": best_num_iter,
            "best_head_c": best_head_c,
            "best_val_f1": best_val_f1,
            "best_seed42_out": best_seed42_out,
        }
        _save_runs_cache(cache)

    if verbose:
        print(
            f"  -> Melhor config SetFit na validação: num_iterations={best_num_iter}, C={best_head_c} | "
            f"val F1-macro={best_val_f1:.4f}"
        )

    # Avaliação nas 3 seeds no split fixo (572 -> 144)
    for seed in TRANSFORMER_SEEDS:
        cache_key = f"seed_{seed}_iter_{best_num_iter}_C_{best_head_c}"
        if seed == SEED:
            out_s = best_seed42_out
            setfit_cache[cache_key] = out_s
            _save_runs_cache(cache)
        elif cache_key in setfit_cache:
            out_s = setfit_cache[cache_key]
        else:
            if verbose:
                print(f"[Família B · SetFit] Rodando seed={seed} (num_iterations={best_num_iter}, C={best_head_c})...")
            raw_s = fit_and_eval_setfit_single(
                texts_train, y_train, texts_val, y_val, num_iterations=best_num_iter, head_C=best_head_c, seed=seed
            )
            out_s = {
                "metrics": raw_s["metrics"],
                "y_pred": raw_s["y_pred"].tolist(),
                "y_prob": raw_s["y_prob"].tolist(),
                "y_margin": raw_s["y_margin"].tolist(),
                "train_time_s": raw_s["train_time_s"],
                "latency_ms_per_1k": raw_s["latency_ms_per_1k"],
            }
            setfit_cache[cache_key] = out_s
            _save_runs_cache(cache)

        y_pred_arr = np.asarray(out_s["y_pred"], dtype=int)
        y_prob_arr = np.asarray(out_s["y_prob"], dtype=float)
        y_margin_arr = np.asarray(out_s["y_margin"], dtype=float)
        sub_scores = subgroup_f1_scores(y_val, y_pred_arr, df_val)

        seed_rows.append(
            {
                "family": "B",
                "model_key": model_key,
                "model": model_label_str,
                "hf_id": hf_id,
                "seed": seed,
                "params": json.dumps({"num_iterations": best_num_iter, "C": best_head_c}),
                "best_epoch": 1,
                **{f"val_{k}": v for k, v in out_s["metrics"].items()},
                **{f"val_{k}": v for k, v in sub_scores.items()},
                "train_time_s": out_s["train_time_s"],
                "latency_ms_per_1k": out_s["latency_ms_per_1k"],
            }
        )
        val_pred_frames.append(
            pd.DataFrame(
                {
                    "family": "B",
                    "model_key": model_key,
                    "model": model_label_str,
                    "seed": seed,
                    ID_COL: val_ids,
                    "y_true": y_val,
                    "y_pred": y_pred_arr,
                    "y_prob": y_prob_arr,
                    "y_score": y_margin_arr,
                    "score_kind": "margin",
                }
            )
        )

    # CV 5 x 3 para o SetFit (15 folds sobre os 716 exemplos)
    if run_cv:
        texts_full = df_full[TEXT_COL].astype(str).to_numpy()
        y_full = df_full[LABEL_COL].to_numpy(dtype=int)
        full_ids = df_full[ID_COL].astype(str).to_numpy()

        for fold in folds:
            fold_key = f"cv_r{fold['repeat']}_f{fold['fold']}_iter{best_num_iter}_C{best_head_c}"
            tr_idx = np.asarray(fold["train_indices"], dtype=int)
            va_idx = np.asarray(fold["val_indices"], dtype=int)

            if fold_key in setfit_cache:
                f_out = setfit_cache[fold_key]
            else:
                if verbose:
                    print(f"[Família B · SetFit CV 5x3] repetição {fold['repeat']} · fold {fold['fold']}...")
                raw_cv = fit_and_eval_setfit_single(
                    texts_full[tr_idx].tolist(),
                    y_full[tr_idx],
                    texts_full[va_idx].tolist(),
                    y_full[va_idx],
                    num_iterations=best_num_iter,
                    head_C=best_head_c,
                    seed=SEED + fold["fold_id"],
                )
                f_out = {
                    "metrics": raw_cv["metrics"],
                    "y_pred": raw_cv["y_pred"].tolist(),
                    "y_prob": raw_cv["y_prob"].tolist(),
                    "train_time_s": raw_cv["train_time_s"],
                    "latency_ms_per_1k": raw_cv["latency_ms_per_1k"],
                }
                setfit_cache[fold_key] = f_out
                _save_runs_cache(cache)

            y_pred_cv = np.asarray(f_out["y_pred"], dtype=int)
            y_prob_cv = np.asarray(f_out["y_prob"], dtype=float)
            sub_cv = subgroup_f1_scores(y_full[va_idx], y_pred_cv, df_full.iloc[va_idx])

            cv_fold_rows.append(
                {
                    "family": "B",
                    "model_key": model_key,
                    "model": model_label_str,
                    "repeat": fold["repeat"],
                    "fold": fold["fold"],
                    "n_train": len(tr_idx),
                    "n_val": len(va_idx),
                    **f_out["metrics"],
                    **sub_cv,
                    "train_time_s": f_out["train_time_s"],
                    "latency_ms_per_1k": f_out["latency_ms_per_1k"],
                }
            )
            cv_oof_frames.append(
                pd.DataFrame(
                    {
                        "family": "B",
                        "model_key": model_key,
                        "model": model_label_str,
                        "repeat": fold["repeat"],
                        "fold": fold["fold"],
                        "row_index_in_716": va_idx,
                        ID_COL: full_ids[va_idx],
                        "y_true": y_full[va_idx],
                        "y_pred": y_pred_cv,
                        "y_prob": y_prob_cv,
                        "y_score": y_prob_cv,
                        "score_kind": "proba",
                    }
                )
            )

    return {
        "lr_grid_rows": lr_grid_rows,
        "seed_rows": seed_rows,
        "cv_fold_rows": cv_fold_rows,
        "val_pred_frames": val_pred_frames,
        "cv_oof_frames": cv_oof_frames,
    }


# =============================================================================
# 4. Família C — Fine-Tuning de Encoders Pré-Treinados
# =============================================================================
class _RawTextLabelDataset(Dataset):
    """Dataset leve de pares `(text, label)` com padding dinâmico por batch no DataLoader."""

    def __init__(self, texts: list[str], labels: np.ndarray):
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[str, int]:
        return self.texts[idx], int(self.labels[idx])


def _evaluate_sequence_classifier(
    model: nn.Module,
    val_loader: DataLoader,
    y_val: np.ndarray,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> dict[str, Any]:
    """Avalia um `AutoModelForSequenceClassification` no `val_loader`."""
    model.eval()
    total_loss = 0.0
    total_count = 0
    logits_list = []

    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in val_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(**batch)
                loss = outputs.loss
                logits = outputs.logits

            bs = batch["labels"].size(0)
            total_loss += float(loss.item()) * bs
            total_count += bs
            logits_list.append(logits.float().cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_s = time.perf_counter() - t0

    all_logits = np.vstack(logits_list)
    probs = torch.softmax(torch.from_numpy(all_logits), dim=1).numpy()[:, 1]
    preds = (probs >= 0.5).astype(int)
    margins = all_logits[:, 1] - all_logits[:, 0]

    metrics = compute_metrics(y_val, preds, probs)
    return {
        "val_loss": total_loss / max(1, total_count),
        "metrics": metrics,
        "y_pred": preds,
        "y_prob": probs,
        "y_margin": margins,
        "infer_s": infer_s,
    }


def fine_tune_single_encoder(
    hf_id: str,
    texts_train: list[str],
    y_train: np.ndarray,
    texts_val: list[str],
    y_val: np.ndarray,
    learning_rate: float,
    seed: int = SEED,
    batch_size: int = 16,
    grad_accum: int = 1,
    gradient_checkpointing: bool = False,
    max_epochs: int = ENCODER_MAX_EPOCHS,
    patience: int = ENCODER_PATIENCE,
    max_length: int = ENCODER_MAX_LENGTH,
    save_dir: Path | None = None,
    stop_at_epoch: int | None = None,
    fixed_epochs: int | None = None,
) -> dict[str, Any]:
    """
    Ajusta um encoder Transformer para classificação binária no treino (572) com
    early stopping na validação (144) monitorando `val_f1_macro` (até `max_epochs` épocas).
    As métricas e predições retornadas são as da época de maior `val_f1_macro`.

    Com `fixed_epochs`, não há early stopping: treina exatamente
    `fixed_epochs` épocas (o escalonamento de LR continua planejado para `max_epochs`) e as
    métricas, predições e pesos retornados são os do fim da última época. A validação é só medida.

    Se `save_dir` for informado, os pesos dessa melhor época são guardados (cópia em CPU a
    cada melhora) e gravados em `save_dir` ao final, com o tokenizer, para uso posterior com
    `predict_with_saved_encoder` (ensemble da Fase 4 e avaliação no teste da Fase 5).
    Sem `save_dir`, nenhum peso é guardado.
    """
    if fixed_epochs is not None and not 1 <= fixed_epochs <= max_epochs:
        raise ValueError(f"fixed_epochs={fixed_epochs} precisa estar entre 1 e max_epochs={max_epochs}")

    set_all_seeds(seed)
    device = get_device()
    use_amp, amp_dtype, use_scaler = get_amp_config(device)

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    config = AutoConfig.from_pretrained(hf_id, num_labels=2)
    model = AutoModelForSequenceClassification.from_pretrained(hf_id, config=config)

    # Em arquiteturas DeBERTa v1/v2 (ex.: Albertina PT-BR, cujo checkpoint tem torch_dtype=bfloat16),
    # `modeling_deberta` mistura tensores float32 internos com pesos do modelo e aplica máscara
    # com `torch.finfo(query_layer.dtype).min` (-3.4e38 em float32), exigindo pesos e execução em float32.
    if getattr(config, "model_type", "") in ("deberta", "deberta-v2"):
        model = model.float()
        use_amp = False
        amp_dtype = torch.float32
        use_scaler = False

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    # Para modelos multilíngues com vocabulário > 100k tokens (ex.: XLM-RoBERTa, 250k tokens = 192M params
    # na tabela de embeddings), congela `word_embeddings` para evitar alocar >1,5 GB de estados do AdamW
    # em tokens de outros idiomas que nunca ocorrem no MISO-BR, mantendo todas as camadas Transformer ativas.
    if getattr(config, "vocab_size", 0) > 100000:
        for name, param in model.named_parameters():
            if "word_embeddings" in name:
                param.requires_grad = False

    model.to(device)

    def collate_batch(batch: list[tuple[str, int]]) -> dict[str, torch.Tensor]:
        b_texts = [x[0] for x in batch]
        b_labels = torch.tensor([x[1] for x in batch], dtype=torch.long)
        enc = tokenizer(
            b_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
        )
        enc["labels"] = b_labels
        return enc

    t0 = time.perf_counter()
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        _RawTextLabelDataset(texts_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        generator=gen,
    )
    val_loader = DataLoader(
        _RawTextLabelDataset(texts_val, y_val),
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=collate_batch,
    )

    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias", "layer_norm.weight"]
    trainable_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in trainable_named if not any(nd in n for nd in no_decay)],
            "weight_decay": ENCODER_WEIGHT_DECAY,
        },
        {
            "params": [p for n, p in trainable_named if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    trainable_params = [p for _, p in trainable_named]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=learning_rate, foreach=False)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * max_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * ENCODER_WARMUP_RATIO)),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_scaler)

    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = 1
    epochs_no_improve = 0
    best_eval_out: dict[str, Any] = {}
    best_state: dict[str, torch.Tensor] | None = None
    epoch_history: list[dict[str, Any]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_train_loss = 0.0
        n_seen = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(**batch)
                loss = outputs.loss / grad_accum

            scaler.scale(loss).backward()
            bs = batch["labels"].size(0)
            running_train_loss += float(outputs.loss.item()) * bs
            n_seen += bs

            if step_idx % grad_accum == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, ENCODER_MAX_GRAD_NORM, foreach=False)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        eval_out = _evaluate_sequence_classifier(
            model, val_loader, y_val, device=device, use_amp=use_amp, amp_dtype=amp_dtype
        )
        cur_f1 = eval_out["metrics"]["f1_macro"]
        cur_loss = eval_out["val_loss"]

        epoch_history.append(
            {
                "epoch": epoch,
                "train_loss": round(running_train_loss / max(1, n_seen), 5),
                "val_loss": round(cur_loss, 5),
                "val_f1_macro": round(cur_f1, 5),
                "val_roc_auc": round(eval_out["metrics"]["roc_auc"], 5),
            }
        )

        if fixed_epochs is not None:
            # Sem early stopping: o resultado é sempre o da época atual (a última, ao sair)
            best_f1, best_loss, best_epoch, best_eval_out = cur_f1, cur_loss, epoch, eval_out
            if epoch >= fixed_epochs:
                if save_dir is not None:
                    best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                break
            continue

        improved = (cur_f1 > best_f1 + 1e-6) or (
            math.isclose(cur_f1, best_f1, abs_tol=1e-6) and cur_loss < best_loss
        )
        if improved:
            best_f1 = cur_f1
            best_loss = cur_loss
            best_epoch = epoch
            best_eval_out = copy.deepcopy(eval_out)
            if save_dir is not None:
                best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            if stop_at_epoch is not None and epoch >= stop_at_epoch:
                break
        else:
            epochs_no_improve += 1
            if (stop_at_epoch is not None and epoch >= stop_at_epoch) or epochs_no_improve >= patience:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time_s = time.perf_counter() - t0
    latency_ms_per_1k = best_eval_out["infer_s"] / len(y_val) * 1e6

    checkpoint_path = None
    if save_dir is not None and best_state is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        model.load_state_dict(best_state)
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)
        with open(save_dir / "training_run.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "hf_id": hf_id,
                    "seed": seed,
                    "learning_rate": learning_rate,
                    "best_epoch": best_epoch,
                    "fixed_epochs": fixed_epochs,
                    "val_f1_macro": best_eval_out["metrics"]["f1_macro"],
                    "max_length": max_length,
                },
                f,
                indent=2,
            )
        checkpoint_path = str(save_dir)
    del best_state

    del model, tokenizer, optimizer, scheduler, scaler, train_loader, val_loader
    clear_gpu_memory()

    return {
        "best_epoch": best_epoch,
        "checkpoint_path": checkpoint_path,
        "epochs_trained": len(epoch_history),
        "epoch_history": epoch_history,
        "metrics": best_eval_out["metrics"],
        "y_pred": best_eval_out["y_pred"].tolist(),
        "y_prob": best_eval_out["y_prob"].tolist(),
        "y_margin": best_eval_out["y_margin"].tolist(),
        "train_time_s": train_time_s,
        "latency_ms_per_1k": latency_ms_per_1k,
    }


def predict_with_saved_encoder(
    checkpoint_dir: Path,
    texts: list[str],
    batch_size: int = 32,
    max_length: int = ENCODER_MAX_LENGTH,
) -> dict[str, Any]:
    """
    Carrega um checkpoint gravado por `fine_tune_single_encoder(save_dir=...)` e prediz `texts`.
    Retorna `y_pred` (limiar 0,5), `y_prob` (softmax da classe 1), `y_margin` (diferença de
    logits) e `infer_s`. Usa a mesma configuração de precisão do treino.
    """
    device = get_device()
    use_amp, amp_dtype, _ = get_amp_config(device)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    if getattr(model.config, "model_type", "") in ("deberta", "deberta-v2"):
        model = model.float()
        use_amp = False
        amp_dtype = torch.float32
    model.to(device)
    model.eval()

    logits_list = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(**enc).logits
            logits_list.append(logits.float().cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_s = time.perf_counter() - t0

    del model, tokenizer
    clear_gpu_memory()

    all_logits = np.vstack(logits_list)
    probs = torch.softmax(torch.from_numpy(all_logits), dim=1).numpy()[:, 1]
    return {
        "y_pred": (probs >= 0.5).astype(int),
        "y_prob": probs,
        "y_margin": all_logits[:, 1] - all_logits[:, 0],
        "infer_s": infer_s,
    }


def run_family_c_experiments(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    include_optional: bool = False,
    verbose: bool = True,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Executa a Família C completa:
    1. Para cada encoder, busca o melhor `learning_rate` em `[2e-5, 3e-5, 5e-5]`
       na validação fixa (`572 -> 144`) usando `SEED = 42` (até 10 épocas com early stopping).
    2. Com o `best_lr` escolhido, avalia as 3 seeds (`42`, `100`, `2024`) no split fixo
       e registra média ± desvio padrão, métricas por subgrupo e tempo de treino.

    Se `checkpoint_dir` for informado, as execuções das 3 seeds com o `best_lr` gravam os pesos
    da melhor época em `checkpoint_dir/<model_key>/seed_<seed>`. Uma execução que está no cache
    mas não tem checkpoint em disco é treinada de novo e substitui a entrada do cache, para que
    as predições reportadas sejam sempre as do checkpoint salvo (o retreino em GPU pode não
    reproduzir bit a bit a execução anterior).
    """
    cache = _load_runs_cache()
    enc_cache = cache.setdefault("family_c", {})

    texts_train = df_train[TEXT_COL].astype(str).tolist()
    y_train = df_train[LABEL_COL].to_numpy(dtype=int)
    texts_val = df_val[TEXT_COL].astype(str).tolist()
    y_val = df_val[LABEL_COL].to_numpy(dtype=int)
    val_ids = df_val[ID_COL].astype(str).to_numpy()

    lr_grid_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []
    val_pred_frames: list[pd.DataFrame] = []

    for model_key, cfg in FAMILY_C_MODELS.items():
        if cfg.get("optional", False) and not include_optional:
            continue

        model_label_str = cfg["label"]
        hf_id = cfg["hf_id"]

        # 1. Busca de learning rate na seed 42
        best_lr = ENCODER_LR_GRID[0]
        best_val_f1 = -1.0
        best_val_roc = -1.0
        best_seed42_run: dict[str, Any] = {}

        for config_id, lr in enumerate(ENCODER_LR_GRID):
            run_key = f"{model_key}_lr_{lr:.0e}_seed_{SEED}"
            if run_key in enc_cache:
                run_out = enc_cache[run_key]
                if verbose:
                    print(
                        f"[Família C · Cache] {model_label_str:22s} | lr={lr:.0e} | seed={SEED} | "
                        f"melhor época={run_out['best_epoch']} | val F1-macro={run_out['metrics']['f1_macro']:.4f}"
                    )
            else:
                if verbose:
                    print(f"[Família C · Busca LR] Treinando {model_label_str} ({hf_id}) | lr={lr:.0e} | seed={SEED}...")
                run_out = fine_tune_single_encoder(
                    hf_id=hf_id,
                    texts_train=texts_train,
                    y_train=y_train,
                    texts_val=texts_val,
                    y_val=y_val,
                    learning_rate=lr,
                    seed=SEED,
                    batch_size=int(cfg["batch_size"]),
                    grad_accum=int(cfg["grad_accum"]),
                    gradient_checkpointing=bool(cfg.get("gradient_checkpointing", False)),
                )
                enc_cache[run_key] = run_out
                _save_runs_cache(cache)
                if verbose:
                    print(
                        f"  -> Concluído em {run_out['train_time_s']:.1f}s (melhor época {run_out['best_epoch']}/{run_out['epochs_trained']}) | "
                        f"val F1-macro={run_out['metrics']['f1_macro']:.4f} | ROC-AUC={run_out['metrics']['roc_auc']:.4f}"
                    )

            m = run_out["metrics"]
            lr_grid_rows.append(
                {
                    "family": "C",
                    "model_key": model_key,
                    "model": model_label_str,
                    "config_id": config_id,
                    "hyperparam_name": "learning_rate",
                    "hyperparam_value": lr,
                    "params": json.dumps({"learning_rate": lr}),
                    "best_epoch": int(run_out["best_epoch"]),
                    "train_time_s": float(run_out["train_time_s"]),
                    **{f"val_{k}": v for k, v in m.items()},
                }
            )

            if (m["f1_macro"] > best_val_f1) or (
                math.isclose(m["f1_macro"], best_val_f1, rel_tol=1e-9, abs_tol=1e-9)
                and m["roc_auc"] > best_val_roc
            ):
                best_val_f1 = m["f1_macro"]
                best_val_roc = m["roc_auc"]
                best_lr = lr
                best_seed42_run = run_out

        if verbose:
            print(
                f"  ==> Melhor LR para {model_label_str}: lr={best_lr:.0e} "
                f"(val F1-macro={best_val_f1:.4f} na seed {SEED})"
            )

        # 2. Execução das 3 seeds (42, 100, 2024) com o best_lr escolhido
        for seed in TRANSFORMER_SEEDS:
            run_key = f"{model_key}_lr_{best_lr:.0e}_seed_{seed}"
            seed_ckpt_dir = None if checkpoint_dir is None else Path(checkpoint_dir) / model_key / f"seed_{seed}"
            needs_checkpoint = seed_ckpt_dir is not None and not (seed_ckpt_dir / "training_run.json").exists()
            if needs_checkpoint and verbose and (seed == SEED or run_key in enc_cache):
                print(f"[Família C · Checkpoint] {model_label_str} | seed={seed}: sem checkpoint em disco, treinando de novo...")
            if seed == SEED and not needs_checkpoint:
                s_out = best_seed42_run
            elif run_key in enc_cache and not needs_checkpoint:
                s_out = enc_cache[run_key]
                if verbose:
                    print(
                        f"[Família C · Cache] {model_label_str:22s} | lr={best_lr:.0e} | seed={seed} | "
                        f"melhor época={s_out['best_epoch']} | val F1-macro={s_out['metrics']['f1_macro']:.4f}"
                    )
            else:
                if verbose:
                    print(f"[Família C · 3 Seeds] Treinando {model_label_str} | lr={best_lr:.0e} | seed={seed}...")
                s_out = fine_tune_single_encoder(
                    hf_id=hf_id,
                    texts_train=texts_train,
                    y_train=y_train,
                    texts_val=texts_val,
                    y_val=y_val,
                    learning_rate=best_lr,
                    seed=seed,
                    batch_size=int(cfg["batch_size"]),
                    grad_accum=int(cfg["grad_accum"]),
                    gradient_checkpointing=bool(cfg.get("gradient_checkpointing", False)),
                    save_dir=seed_ckpt_dir,
                )
                enc_cache[run_key] = s_out
                if seed == SEED:
                    for row in lr_grid_rows:
                        if row["model_key"] == model_key and math.isclose(
                            float(row["hyperparam_value"]), best_lr, rel_tol=1e-9, abs_tol=1e-12
                        ):
                            row["best_epoch"] = int(s_out["best_epoch"])
                            row["train_time_s"] = float(s_out["train_time_s"])
                            for k, v in s_out["metrics"].items():
                                row[f"val_{k}"] = v
                _save_runs_cache(cache)
                if verbose:
                    print(
                        f"  -> Seed {seed} concluída em {s_out['train_time_s']:.1f}s "
                        f"(melhor época {s_out['best_epoch']}) | val F1-macro={s_out['metrics']['f1_macro']:.4f}"
                    )

            y_pred_arr = np.asarray(s_out["y_pred"], dtype=int)
            y_prob_arr = np.asarray(s_out["y_prob"], dtype=float)
            y_margin_arr = np.asarray(s_out["y_margin"], dtype=float)
            sub_scores = subgroup_f1_scores(y_val, y_pred_arr, df_val)

            seed_rows.append(
                {
                    "family": "C",
                    "model_key": model_key,
                    "model": model_label_str,
                    "hf_id": hf_id,
                    "seed": seed,
                    "params": json.dumps({"learning_rate": best_lr}),
                    "best_epoch": int(s_out["best_epoch"]),
                    **{f"val_{k}": v for k, v in s_out["metrics"].items()},
                    **{f"val_{k}": v for k, v in sub_scores.items()},
                    "train_time_s": float(s_out["train_time_s"]),
                    "latency_ms_per_1k": float(s_out["latency_ms_per_1k"]),
                }
            )
            val_pred_frames.append(
                pd.DataFrame(
                    {
                        "family": "C",
                        "model_key": model_key,
                        "model": model_label_str,
                        "seed": seed,
                        ID_COL: val_ids,
                        "y_true": y_val,
                        "y_pred": y_pred_arr,
                        "y_prob": y_prob_arr,
                        "y_score": y_margin_arr,
                        "score_kind": "proba",
                    }
                )
            )

    return {
        "lr_grid_rows": lr_grid_rows,
        "seed_rows": seed_rows,
        "val_pred_frames": val_pred_frames,
    }


# =============================================================================
# 5. Suporte a TAPT (Fase 4 — Continuação do Pré-Treino MLM)
# =============================================================================
def run_tapt_pretraining(
    hf_id: str,
    unlabeled_texts: list[str],
    output_dir: Path,
    num_epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 5e-5,
    mlm_probability: float = 0.15,
    seed: int = SEED,
) -> Path:
    """
    Executa Task-Adaptive Pre-Training (TAPT / MLM) de um encoder em textos
    não rotulados do domínio e salva o checkpoint adaptado em `output_dir` (Fase 4).
    """
    set_all_seeds(seed)
    device = get_device()
    use_fp16 = device.type == "cuda"

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    model = AutoModelForMaskedLM.from_pretrained(hf_id).to(device)

    encodings = tokenizer(
        unlabeled_texts,
        padding=True,
        truncation=True,
        max_length=ENCODER_MAX_LENGTH,
        return_tensors="pt",
    )

    class _MLMDataset(Dataset):
        def __init__(self, enc):
            self.enc = enc

        def __len__(self):
            return self.enc["input_ids"].size(0)

        def __getitem__(self, idx):
            return {k: v[idx] for k, v in self.enc.items()}

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=mlm_probability)
    loader = DataLoader(_MLMDataset(encodings), batch_size=batch_size, shuffle=True, collate_fn=collator)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=ENCODER_WEIGHT_DECAY)
    total_steps = len(loader) * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(total_steps * 0.1)), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_fp16)

    model.train()
    for _ in range(num_epochs):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_fp16):
                out = model(**batch)
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    del model, tokenizer, optimizer, scheduler, scaler
    clear_gpu_memory()
    return output_dir


# =============================================================================
# 6. Consolidação da Tabela de Resultados e Figuras da Fase 2
# =============================================================================
def summarize_phase2_results(
    df_seeds: pd.DataFrame,
    df_cv_folds: pd.DataFrame,
) -> pd.DataFrame:
    """
    Consolida os resultados da Fase 2 (Famílias B e C):
    - Média ± desvio padrão nas 3 seeds no split fixo (572 -> 144) para todas as métricas
      (`f1_macro`, `precision_pos`, `recall_pos`, `f1_pos`, `pr_auc`, `roc_auc`,
      subgrupos de `source` e `confidence_label`, `best_epoch`, `train_time_s`, `latency_ms_per_1k`).
    - Para os modelos da Família B, anexa também a média ± desvio padrão nos 15 folds da CV 5 x 3.
    """
    val_metric_cols = [
        f"val_{m}" for m in METRIC_NAMES
    ] + [
        "val_f1_macro_twitter",
        "val_f1_macro_olid",
        "val_f1_macro_unanimous",
        "val_f1_macro_majority",
    ]

    rows = []
    for model_key, grp in df_seeds.groupby("model_key", sort=False):
        first = grp.iloc[0]
        row: dict[str, Any] = {
            "family": first["family"],
            "model_key": model_key,
            "model": first["model"],
            "hf_id": first["hf_id"],
            "params": first["params"],
            "n_seeds": int(len(grp)),
            "best_epoch_mean": float(grp["best_epoch"].mean()),
        }
        for col in val_metric_cols:
            row[f"{col}_mean"] = float(grp[col].mean())
            # Execução única (modelo determinístico): o desvio padrão não se aplica (NaN, não 0).
            row[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else float("nan")

        row["train_time_s_mean"] = float(grp["train_time_s"].mean())
        row["train_time_s_std"] = float(grp["train_time_s"].std(ddof=1)) if len(grp) > 1 else float("nan")
        row["latency_ms_per_1k_mean"] = float(grp["latency_ms_per_1k"].mean())

        # Anexa CV 5x3 se disponível (Família B)
        cv_grp = df_cv_folds[df_cv_folds["model_key"] == model_key] if not df_cv_folds.empty else pd.DataFrame()
        if not cv_grp.empty:
            for m in METRIC_NAMES + ["f1_macro_twitter", "f1_macro_olid"]:
                row[f"cv_{m}_mean"] = float(cv_grp[m].mean())
                row[f"cv_{m}_std"] = float(cv_grp[m].std(ddof=1))
        else:
            for m in METRIC_NAMES + ["f1_macro_twitter", "f1_macro_olid"]:
                row[f"cv_{m}_mean"] = float("nan")
                row[f"cv_{m}_std"] = float("nan")

        rows.append(row)

    results = pd.DataFrame(rows)
    results = results.sort_values(
        ["val_f1_macro_mean", "val_roc_auc_mean"], ascending=[False, False]
    ).reset_index(drop=True)
    results.insert(0, "rank_val", np.arange(1, len(results) + 1))
    return results


_INK, _INK_2, _MUTED = "#0b0b0b", "#52514e", "#898781"
_SURFACE, _GRID, _AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"
_BLUE, _TEAL, _AMBER = "#2a78d6", "#1b8a6b", "#d97706"


def generate_phase2_figures(
    results: pd.DataFrame,
    df_seeds: pd.DataFrame,
    df_lr_grid: pd.DataFrame,
    best_classic_val_f1: float | None = None,
) -> dict[str, str]:
    """
    Gera as figuras diagnósticas da Fase 2 em `outputs/figures/`:
    1. `phase2_ranking_and_cost.png`: Ranking de F1-macro na validação (média ± dp nas 3 seeds
       e pontos individuais) + Fronteira F1-macro vs. Tempo de treino (s).
    2. `phase2_lr_search.png`: Curvas da busca de learning rate (`2e-5`, `3e-5`, `5e-5`)
       para os 5 encoders da Família C na validação.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "axes.edgecolor": _AXIS, "text.color": _INK})

    # --- Figura 1: Ranking (F1-macro média ± dp) e Custo (Tempo de treino) ---
    ranked = results.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(ranked))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.4), facecolor=_SURFACE, gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    for ax in (ax1, ax2):
        ax.set_facecolor(_SURFACE)

    for i, row in ranked.iterrows():
        color = _TEAL if row["family"] == "B" else _BLUE
        mean_val = row["val_f1_macro_mean"]
        has_std = bool(pd.notna(row["val_f1_macro_std"]))
        std_val = float(row["val_f1_macro_std"]) if has_std else 0.0

        ax1.hlines(
            i, mean_val - std_val, mean_val + std_val, color=color, linewidth=2.4, alpha=0.5, zorder=2
        )
        sub_seeds = df_seeds[df_seeds["model_key"] == row["model_key"]]["val_f1_macro"]
        ax1.scatter(
            sub_seeds,
            np.full(len(sub_seeds), i),
            s=28,
            facecolors="none",
            edgecolors=color,
            linewidths=1.1,
            alpha=0.75,
            zorder=3,
        )
        ax1.scatter(
            mean_val,
            i,
            s=70,
            color=color,
            edgecolors=_SURFACE,
            linewidths=1.5,
            zorder=4,
        )
        ax1.text(
            mean_val + std_val + 0.004,
            i,
            (f"{mean_val:.3f} ± {std_val:.3f}" if has_std else f"{mean_val:.3f} (execução única)").replace(".", ","),
            va="center",
            ha="left",
            fontsize=8.8,
            color=_INK,
            fontweight="bold" if i == len(ranked) - 1 else "normal",
        )

    if best_classic_val_f1 is not None:
        ax1.axvline(best_classic_val_f1, color=_MUTED, linestyle="--", linewidth=1.1, zorder=1)
        ax1.text(
            best_classic_val_f1,
            len(ranked) - 0.35,
            f"Melhor Clássico (val)\n({best_classic_val_f1:.3f})".replace(".", ","),
            ha="right",
            va="bottom",
            fontsize=8.2,
            color=_INK_2,
        )

    ref_bertimbau = REFERENCE_BASELINES["BERTimbau_Dissertacao_F1_Macro"]
    ax1.axvline(ref_bertimbau, color=_AMBER, linestyle=":", linewidth=1.2, zorder=1)
    ax1.text(
        ref_bertimbau,
        len(ranked) - 0.35,
        f"BERTimbau dissertação\n(teste: {ref_bertimbau:.3f})".replace(".", ","),
        ha="left",
        va="bottom",
        fontsize=8.2,
        color=_AMBER,
    )

    ax1.set_yticks(y_pos, [f"[{r['family']}] {r['model']}" for _, r in ranked.iterrows()])
    ax1.set_ylim(-0.6, len(ranked) - 0.15)
    x_min = min(0.64, float(df_seeds["val_f1_macro"].min()) - 0.02)
    x_max = max(0.88, float(df_seeds["val_f1_macro"].max()) + 0.05)
    ax1.set_xlim(x_min, x_max)
    ax1.xaxis.grid(True, color=_GRID, linewidth=1)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("F1-macro na Validação (média ± dp entre seeds)", color=_INK_2, fontsize=9.8)
    ax1.set_title("Famílias B e C — F1-macro na validação (144)", loc="left", fontsize=11.5, pad=28)
    for name, spine in ax1.spines.items():
        spine.set_visible(name == "bottom")
    ax1.tick_params(axis="y", length=0, labelsize=9.5)
    ax1.tick_params(axis="x", length=0, labelsize=9.0, colors=_INK_2)

    # Painel direito: F1-macro vs. Tempo de treino (s)
    label_offsets: dict[str, tuple[tuple[int, int], str]] = {
        "bertabaporu": ((-7, -9), "right"),
        "albertina_100m": ((-7, -3), "right"),
        "bertimbau_large": ((-7, 5), "right"),
    }
    for _, row in results.iterrows():
        color = _TEAL if row["family"] == "B" else _BLUE
        ax2.errorbar(
            row["train_time_s_mean"],
            row["val_f1_macro_mean"],
            yerr=row["val_f1_macro_std"] if pd.notna(row["val_f1_macro_std"]) else 0.0,
            fmt="o",
            markersize=8,
            color=color,
            ecolor=color,
            elinewidth=1.5,
            capsize=3,
            alpha=0.9,
        )
        offset_xy, align_h = label_offsets.get(row["model_key"], ((7, 4), "left"))
        ax2.annotate(
            row["model"].replace(" + Regressão Logística", " + LR").replace(" (multilingual-E5)", ""),
            (row["train_time_s_mean"], row["val_f1_macro_mean"]),
            xytext=offset_xy,
            textcoords="offset points",
            ha=align_h,
            fontsize=8.5,
            color=_INK,
        )

    ax2.set_xscale("log")
    ax2.grid(True, color=_GRID, linewidth=1)
    ax2.set_axisbelow(True)
    ax2.set_xlabel("Tempo médio de treino por seed (s, escala log)", color=_INK_2, fontsize=9.8)
    ax2.set_ylabel("F1-macro na Validação", color=_INK_2, fontsize=9.8)
    ax2.set_title("Desempenho vs. Tempo de Treino", loc="left", fontsize=11.5, pad=28)
    for name, spine in ax2.spines.items():
        spine.set_visible(name in ("bottom", "left"))
    ax2.tick_params(length=0, labelsize=9.0, colors=_INK_2)

    fig.tight_layout()
    ranking_path = FIGURES_DIR / "phase2_ranking_and_cost.png"
    fig.savefig(ranking_path, dpi=150, bbox_inches="tight", facecolor=_SURFACE)
    plt.close(fig)

    # --- Figura 2: Busca de Learning Rate na Família C ---
    df_c_lr = df_lr_grid[df_lr_grid["family"] == "C"].copy()
    fig2, ax_lr = plt.subplots(figsize=(8.6, 4.6), facecolor=_SURFACE)
    ax_lr.set_facecolor(_SURFACE)

    palette = ["#2a78d6", "#d97706", "#1b8a6b", "#9333ea", "#e11d48", "#475569"]
    for idx, (m_key, grp) in enumerate(df_c_lr.groupby("model_key", sort=False)):
        grp_sorted = grp.sort_values("hyperparam_value")
        lrs = [f"{float(v):.0e}" for v in grp_sorted["hyperparam_value"]]
        f1s = grp_sorted["val_f1_macro"].to_numpy()
        color = palette[idx % len(palette)]
        ax_lr.plot(lrs, f1s, marker="o", linewidth=2.0, markersize=7, label=grp_sorted["model"].iloc[0], color=color)
        best_i = int(np.argmax(f1s))
        ax_lr.scatter([lrs[best_i]], [f1s[best_i]], s=110, facecolors="none", edgecolors=color, linewidths=2.0)

    ax_lr.grid(True, color=_GRID, linewidth=1)
    ax_lr.set_axisbelow(True)
    ax_lr.set_xlabel("Learning Rate (busca na validação, seed = 42)", color=_INK_2, fontsize=10)
    ax_lr.set_ylabel("F1-macro na Validação (144)", color=_INK_2, fontsize=10)
    ax_lr.set_title(
        "Família C — Busca de Learning Rate na Validação (círculo duplo = LR escolhido)",
        loc="left",
        fontsize=11.5,
        pad=16,
    )
    ax_lr.legend(frameon=False, fontsize=9.0, loc="best")
    for name, spine in ax_lr.spines.items():
        spine.set_visible(name in ("bottom", "left"))
    ax_lr.tick_params(length=0, labelsize=9.5, colors=_INK_2)

    fig2.tight_layout()
    lr_fig_path = FIGURES_DIR / "phase2_lr_search.png"
    fig2.savefig(lr_fig_path, dpi=150, bbox_inches="tight", facecolor=_SURFACE)
    plt.close(fig2)

    return {
        "ranking_and_cost_figure": str(ranking_path.relative_to(ranking_path.parents[2])),
        "lr_search_figure": str(lr_fig_path.relative_to(lr_fig_path.parents[2])),
    }


# =============================================================================
# 7. Pipeline Principal da Fase 2
# =============================================================================
def _environment() -> dict[str, str]:
    import sklearn
    import transformers

    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": str(torch.cuda.is_available()),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "transformers": transformers.__version__,
        "scikit-learn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    return env


def _round_or_none(value: Any, ndigits: int) -> float | None:
    """Arredonda para o relatório JSON; valores ausentes (NaN) viram `null`."""
    return None if pd.isna(value) else round(float(value), ndigits)


def save_phase2_outputs(
    df_lr_grid: pd.DataFrame,
    df_seeds: pd.DataFrame,
    df_cv_folds: pd.DataFrame,
    results: pd.DataFrame,
    df_val_preds: pd.DataFrame,
    df_cv_oof: pd.DataFrame,
    figures: dict[str, str],
    train_size: int = 572,
    val_size: int = 144,
) -> dict[str, Any]:
    """Salva todos os CSVs e o JSON de relatório consolidado da Fase 2 em `outputs/`."""
    ensure_directories()

    best_classic_info = None
    if PHASE1_REPORT_FILE.exists():
        with open(PHASE1_REPORT_FILE, "r", encoding="utf-8") as f:
            p1 = json.load(f)
            best_classic_info = p1.get("best_classic")

    df_lr_grid.to_csv(PHASE2_LR_GRID_FILE, index=False, encoding="utf-8", float_format="%.6f")
    df_seeds.to_csv(PHASE2_SEEDS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    results.to_csv(PHASE2_RESULTS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    df_val_preds.to_csv(PHASE2_VAL_PREDICTIONS_FILE, index=False, encoding="utf-8", float_format="%.6g")
    if not df_cv_folds.empty:
        df_cv_folds.to_csv(PHASE2_CV_FOLDS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    if not df_cv_oof.empty:
        df_cv_oof.to_csv(PHASE2_CV_PREDICTIONS_FILE, index=False, encoding="utf-8", float_format="%.6g")

    best_overall = results.iloc[0]
    best_b = results[results["family"] == "B"].iloc[0]
    best_c = results[results["family"] == "C"].iloc[0]

    report = {
        "phase": "Fase 2 — Embeddings Congelados e Encoders Fine-Tunados (Famílias B e C)",
        "environment": _environment(),
        "protocol": {
            "train_size": int(train_size),
            "val_size": int(val_size),
            "test_set_used": False,
            "transformer_seeds": TRANSFORMER_SEEDS,
            "encoder_lr_grid": ENCODER_LR_GRID,
            "encoder_max_epochs": ENCODER_MAX_EPOCHS,
            "encoder_early_stopping_patience": ENCODER_PATIENCE,
            "encoder_max_length": ENCODER_MAX_LENGTH,
        },
        "best_overall_phase2": {
            "family": str(best_overall["family"]),
            "model_key": str(best_overall["model_key"]),
            "model": str(best_overall["model"]),
            "hf_id": str(best_overall["hf_id"]),
            "params": json.loads(best_overall["params"]),
            "val_f1_macro_mean": round(float(best_overall["val_f1_macro_mean"]), 4),
            "val_f1_macro_std": _round_or_none(best_overall["val_f1_macro_std"], 4),
            "val_roc_auc_mean": round(float(best_overall["val_roc_auc_mean"]), 4),
            "val_pr_auc_mean": round(float(best_overall["val_pr_auc_mean"]), 4),
            "val_f1_macro_twitter_mean": round(float(best_overall["val_f1_macro_twitter_mean"]), 4),
            "val_f1_macro_olid_mean": round(float(best_overall["val_f1_macro_olid_mean"]), 4),
            "train_time_s_mean": round(float(best_overall["train_time_s_mean"]), 2),
            "latency_ms_per_1k_mean": round(float(best_overall["latency_ms_per_1k_mean"]), 2),
        },
        "best_family_b": {
            "model_key": str(best_b["model_key"]),
            "model": str(best_b["model"]),
            "params": json.loads(best_b["params"]),
            "val_f1_macro_mean": round(float(best_b["val_f1_macro_mean"]), 4),
            "val_f1_macro_std": _round_or_none(best_b["val_f1_macro_std"], 4),
            "cv_f1_macro_mean": (
                round(float(best_b["cv_f1_macro_mean"]), 4)
                if not np.isnan(best_b["cv_f1_macro_mean"])
                else None
            ),
            "cv_f1_macro_std": (
                round(float(best_b["cv_f1_macro_std"]), 4)
                if not np.isnan(best_b["cv_f1_macro_std"])
                else None
            ),
            "train_time_s_mean": round(float(best_b["train_time_s_mean"]), 2),
        },
        "best_family_c": {
            "model_key": str(best_c["model_key"]),
            "model": str(best_c["model"]),
            "params": json.loads(best_c["params"]),
            "val_f1_macro_mean": round(float(best_c["val_f1_macro_mean"]), 4),
            "val_f1_macro_std": _round_or_none(best_c["val_f1_macro_std"], 4),
            "train_time_s_mean": round(float(best_c["train_time_s_mean"]), 2),
        },
        "ranking_summary": [
            {
                "rank_val": int(r["rank_val"]),
                "family": str(r["family"]),
                "model": str(r["model"]),
                "params": json.loads(r["params"]),
                "val_f1_macro_mean": round(float(r["val_f1_macro_mean"]), 4),
                "val_f1_macro_std": _round_or_none(r["val_f1_macro_std"], 4),
                "val_roc_auc_mean": round(float(r["val_roc_auc_mean"]), 4),
                "val_pr_auc_mean": round(float(r["val_pr_auc_mean"]), 4),
                "cv_f1_macro_mean": (
                    round(float(r["cv_f1_macro_mean"]), 4) if not np.isnan(r["cv_f1_macro_mean"]) else None
                ),
                "train_time_s_mean": round(float(r["train_time_s_mean"]), 2),
                "latency_ms_per_1k_mean": round(float(r["latency_ms_per_1k_mean"]), 2),
            }
            for _, r in results.iterrows()
        ],
        "reference_phase1_best_classic": best_classic_info,
        "reference_baselines_dissertation": REFERENCE_BASELINES,
        "figures": figures,
    }

    with open(PHASE2_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def run_phase2_pipeline(
    include_optional: bool = False,
    run_setfit_cv: bool = True,
    checkpoint_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Executa a Fase 2 completa (Família B e Família C) e salva métricas,
    predições de validação/CV, figuras e o relatório consolidado em `outputs/`.
    """
    from src.data import load_splits

    ensure_directories()
    splits = load_splits(include_test=False)
    df_train, df_val = splits["train"], splits["val"]
    df_full = build_full_train(splits)
    folds = splits["cv_folds"]["folds_on_716"]

    # 1. Família B — Parte 1: multilingual-E5 + Regressão Logística
    b_frozen = run_frozen_embeddings_experiment(
        df_train, df_val, df_full, folds, include_optional=include_optional, verbose=verbose
    )

    # 2. Família B — Parte 2: SetFit
    b_setfit = run_setfit_experiment(
        df_train, df_val, df_full, folds, run_cv=run_setfit_cv, verbose=verbose
    )

    # 3. Família C — 5 Encoders Fine-Tunados (busca de LR + 3 seeds)
    c_encoders = run_family_c_experiments(
        df_train, df_val, include_optional=include_optional, verbose=verbose, checkpoint_dir=checkpoint_dir
    )

    df_lr_grid = pd.DataFrame(
        b_frozen["lr_grid_rows"] + b_setfit["lr_grid_rows"] + c_encoders["lr_grid_rows"]
    )
    df_seeds = pd.DataFrame(
        b_frozen["seed_rows"] + b_setfit["seed_rows"] + c_encoders["seed_rows"]
    )
    df_cv_folds = pd.DataFrame(b_frozen["cv_fold_rows"] + b_setfit["cv_fold_rows"])
    df_val_preds = pd.concat(
        b_frozen["val_pred_frames"] + b_setfit["val_pred_frames"] + c_encoders["val_pred_frames"],
        ignore_index=True,
    )
    df_cv_preds = (
        pd.concat(b_frozen["cv_oof_frames"] + b_setfit["cv_oof_frames"], ignore_index=True)
        if (b_frozen["cv_oof_frames"] or b_setfit["cv_oof_frames"])
        else pd.DataFrame()
    )

    results = summarize_phase2_results(df_seeds, df_cv_folds)

    best_classic_val_f1 = None
    if PHASE1_REPORT_FILE.exists():
        with open(PHASE1_REPORT_FILE, "r", encoding="utf-8") as f:
            p1 = json.load(f)
            best_classic_info = p1.get("best_classic")
            if best_classic_info:
                best_classic_val_f1 = float(best_classic_info["val"]["f1_macro"])

    figures = generate_phase2_figures(results, df_seeds, df_lr_grid, best_classic_val_f1=best_classic_val_f1)
    report = save_phase2_outputs(
        df_lr_grid=df_lr_grid,
        df_seeds=df_seeds,
        df_cv_folds=df_cv_folds,
        results=results,
        df_val_preds=df_val_preds,
        df_cv_oof=df_cv_preds,
        figures=figures,
        train_size=len(df_train),
        val_size=len(df_val),
    )

    return report


if __name__ == "__main__":
    phase2_report = run_phase2_pipeline()
    print("\nFase 2 concluída com sucesso!")
    print("Melhor modelo geral da Fase 2:", phase2_report["best_overall_phase2"])
