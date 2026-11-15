"""
Módulo de dados (Fase 0) do projeto MISO-BR:
- Download e cache imutável do dataset fabiopassos/miso-br (revisão v1.0)
- Inspeção de colunas, classes, fontes (source) e concordância (confidence_label)
- Auditoria e remoção no treino de duplicatas exatas e quase-duplicatas entre treino e teste
- Verificação de atalho pela fonte (Shortcut Learning: prever `source` a partir de `text`)
- Geração, congelamento e carregamento dos splits (572 treino / 144 validação / 180 teste + CV 5x3)
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import chi2_contingency
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.config import (
    CONFIDENCE_COL,
    CSV_LINE_TERMINATOR,
    CV_FOLDS_CSV_FILE,
    CV_FOLDS_JSON_FILE,
    CV_N_REPEATS,
    CV_N_SPLITS,
    EXPECTED_COLUMNS,
    EXPECTED_TEST_SIZE,
    EXPECTED_TRAIN_SIZE,
    EXPECTED_VAL_SIZE,
    FIGURES_DIR,
    HF_DATASET_ID,
    HF_REVISION,
    ID_COL,
    LABEL_COL,
    METRICS_DIR,
    NEAR_DUPLICATE_MIN_CHARS,
    NEAR_DUPLICATE_THRESHOLD,
    RAW_METADATA_FILE,
    RAW_TEST_FILE,
    RAW_TRAIN_FILE,
    SEED,
    SOURCE_COL,
    TEST_SPLIT_FILE,
    TEXT_COL,
    TRAIN_SPLIT_FILE,
    VAL_SPLIT_FILE,
    ensure_directories,
)


def _sha256_file(path: Path) -> str:
    """Calcula o hash SHA-256 de um arquivo em disco."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_text_for_dedup(text: str) -> str:
    """Normaliza espaços e caixa para checagem de duplicatas exatas."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text.strip().lower())


def _strip_placeholders_for_near_dedup(text: str) -> str:
    """Remove placeholders repetitivos (user, hashtag, url, risada) para avaliar conteúdo real."""
    if not isinstance(text, str):
        return ""
    cleaned = re.sub(r"\b(user|hashtag|url|risada)\b", " ", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _content_similarity(texts_fit: list[str], texts_other: list[str] | None = None) -> np.ndarray:
    """
    Similaridade de cosseno (TF-IDF de caracteres 3-5) calculada sobre o conteúdo dos
    textos, isto é, sem os marcadores de anonimização. Sem essa remoção, textos formados
    quase só por `hashtag hashtag ...` parecem cópias e textos iguais com quantidades
    diferentes de `USER` deixam de parecer.
    """
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    X_fit = vec.fit_transform([_strip_placeholders_for_near_dedup(t) for t in texts_fit])
    if texts_other is None:
        sim = cosine_similarity(X_fit)
        np.fill_diagonal(sim, 0.0)
        return sim
    return cosine_similarity(X_fit, vec.transform([_strip_placeholders_for_near_dedup(t) for t in texts_other]))


def near_duplicate_groups(texts: list[str], threshold: float = NEAR_DUPLICATE_THRESHOLD) -> np.ndarray:
    """
    Rótulo de grupo por texto: textos ligados por similaridade de conteúdo >= `threshold`
    (direta ou transitivamente) recebem o mesmo rótulo. Usado para que quase-duplicatas
    nunca fiquem em lados opostos de um fold da validação cruzada.
    """
    adjacency = csr_matrix(_content_similarity(texts) >= threshold)
    return connected_components(adjacency, directed=False)[1]


def download_miso_br(force: bool = False) -> dict[str, Any]:
    """
    Baixa o dataset `fabiopassos/miso-br` (revisão v1.0) do Hugging Face Hub
    e salva uma cópia bruta imutável em `data/raw/miso_br/`.
    """
    ensure_directories()

    if RAW_TRAIN_FILE.exists() and RAW_TEST_FILE.exists() and RAW_METADATA_FILE.exists() and not force:
        with open(RAW_METADATA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)

    from datasets import load_dataset
    from huggingface_hub import HfApi

    used_revision = HF_REVISION
    commit_sha = None
    api = HfApi()

    try:
        ds_info = api.dataset_info(HF_DATASET_ID, revision=HF_REVISION)
        commit_sha = ds_info.sha
        dataset = load_dataset(HF_DATASET_ID, revision=HF_REVISION)
    except Exception:
        ds_info = api.dataset_info(HF_DATASET_ID)
        commit_sha = ds_info.sha
        used_revision = f"main (v1.0 @ {commit_sha[:8]})"
        dataset = load_dataset(HF_DATASET_ID)

    df_train = dataset["train"].to_pandas()
    df_test = dataset["test"].to_pandas()

    df_train.to_csv(RAW_TRAIN_FILE, index=False, encoding="utf-8", lineterminator=CSV_LINE_TERMINATOR)
    df_test.to_csv(RAW_TEST_FILE, index=False, encoding="utf-8", lineterminator=CSV_LINE_TERMINATOR)

    metadata = {
        "dataset_id": HF_DATASET_ID,
        "requested_revision": HF_REVISION,
        "resolved_revision": used_revision,
        "commit_sha": commit_sha,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_rows": int(len(df_train)),
        "test_rows": int(len(df_test)),
        "total_rows": int(len(df_train) + len(df_test)),
        "columns": list(df_train.columns),
        "train_sha256": _sha256_file(RAW_TRAIN_FILE),
        "test_sha256": _sha256_file(RAW_TEST_FILE),
    }

    with open(RAW_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return metadata


def load_raw_miso_br() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Carrega os arquivos brutos (`train_original.csv` e `test_original.csv`)
    de `data/raw/miso_br/`. Se não existirem, executa o download primeiro.
    """
    if not (RAW_TRAIN_FILE.exists() and RAW_TEST_FILE.exists()):
        download_miso_br(force=False)

    df_train = pd.read_csv(RAW_TRAIN_FILE, encoding="utf-8")
    df_test = pd.read_csv(RAW_TEST_FILE, encoding="utf-8")

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df_train.columns]
    if missing_cols:
        raise ValueError(f"Colunas esperadas ausentes no dataset bruto: {missing_cols}")

    return df_train, df_test


def inspect_dataset(df_train: pd.DataFrame, df_test: pd.DataFrame) -> dict[str, Any]:
    """
    Inspeciona colunas, valores ausentes, distribuição de classes (`label_misoginia`),
    fontes (`source`), concordância (`confidence_label`), comprimentos de texto e
    marcadores de anonimização (incluindo distinção de caixa USER vs. user).
    """
    raw_columns = list(df_train.columns)
    df_train, df_test = df_train.copy(), df_test.copy()
    df_all = pd.concat(
        [df_train.assign(split_orig="train"), df_test.assign(split_orig="test")],
        ignore_index=True,
    )

    for df in (df_train, df_test, df_all):
        df["char_len"] = df[TEXT_COL].astype(str).str.len()
        df["word_len"] = df[TEXT_COL].astype(str).str.split().str.len()

    ct_source_label = pd.crosstab(df_all[SOURCE_COL], df_all[LABEL_COL])
    chi2, p_val, _, _ = chi2_contingency(ct_source_label)
    n = len(df_all)
    cramers_v = float(np.sqrt(chi2 / (n * (min(ct_source_label.shape) - 1))))

    marker_patterns = {
        "user_any_case": (r"\buser\b|@user|\[user\]", False),
        "USER_uppercase": (r"\bUSER\b", True),
        "user_lowercase": (r"\buser\b", True),
        "url_token": (r"\burl\b|http|\[url\]", False),
        "hashtag_token": (r"\bhashtag\b|#|\[hashtag\]", False),
        "risada_token": (r"\brisada\b|kkkk|haha|rsrs", False),
    }
    marker_stats = {}
    for name, (pattern, case_sens) in marker_patterns.items():
        has_marker = df_all[TEXT_COL].astype(str).str.contains(pattern, case=case_sens, regex=True)
        by_source = df_all.groupby(SOURCE_COL)[TEXT_COL].apply(
            lambda s: float(s.astype(str).str.contains(pattern, case=case_sens, regex=True).mean())
        ).to_dict()
        by_label = df_all.groupby(LABEL_COL)[TEXT_COL].apply(
            lambda s: float(s.astype(str).str.contains(pattern, case=case_sens, regex=True).mean())
        ).to_dict()
        marker_stats[name] = {
            "overall_rate": round(float(has_marker.mean()), 4),
            "by_source_rate": {str(k): round(v, 4) for k, v in by_source.items()},
            "by_label_rate": {str(k): round(v, 4) for k, v in by_label.items()},
        }

    summary = {
        "counts": {
            "train_orig": int(len(df_train)),
            "test_orig": int(len(df_test)),
            "total": int(len(df_all)),
        },
        "raw_columns": raw_columns,
        "null_counts": {
            "train": {k: int(v) for k, v in df_train[EXPECTED_COLUMNS].isnull().sum().to_dict().items()},
            "test": {k: int(v) for k, v in df_test[EXPECTED_COLUMNS].isnull().sum().to_dict().items()},
        },
        "label_distribution": {
            "train": {str(k): int(v) for k, v in df_train[LABEL_COL].value_counts().to_dict().items()},
            "test": {str(k): int(v) for k, v in df_test[LABEL_COL].value_counts().to_dict().items()},
            "total": {str(k): int(v) for k, v in df_all[LABEL_COL].value_counts().to_dict().items()},
        },
        "source_distribution": {
            "train": {str(k): int(v) for k, v in df_train[SOURCE_COL].value_counts().to_dict().items()},
            "test": {str(k): int(v) for k, v in df_test[SOURCE_COL].value_counts().to_dict().items()},
            "total": {str(k): int(v) for k, v in df_all[SOURCE_COL].value_counts().to_dict().items()},
        },
        "confidence_distribution": {
            "train": {str(k): int(v) for k, v in df_train[CONFIDENCE_COL].value_counts().to_dict().items()},
            "test": {str(k): int(v) for k, v in df_test[CONFIDENCE_COL].value_counts().to_dict().items()},
            "total": {str(k): int(v) for k, v in df_all[CONFIDENCE_COL].value_counts().to_dict().items()},
        },
        "crosstab_source_x_label_total": pd.crosstab(df_all[SOURCE_COL], df_all[LABEL_COL]).to_dict(),
        "crosstab_source_x_label_train": pd.crosstab(df_train[SOURCE_COL], df_train[LABEL_COL]).to_dict(),
        "crosstab_source_x_label_test": pd.crosstab(df_test[SOURCE_COL], df_test[LABEL_COL]).to_dict(),
        "crosstab_confidence_x_label_total": pd.crosstab(df_all[CONFIDENCE_COL], df_all[LABEL_COL]).to_dict(),
        "source_label_association": {
            "chi2": round(float(chi2), 4),
            "p_value": float(p_val),
            "cramers_v": round(cramers_v, 4),
        },
        "text_length_stats": {
            "char_mean": round(float(df_all["char_len"].mean()), 2),
            "char_std": round(float(df_all["char_len"].std()), 2),
            "char_min": int(df_all["char_len"].min()),
            "char_max": int(df_all["char_len"].max()),
            "word_mean": round(float(df_all["word_len"].mean()), 2),
            "word_std": round(float(df_all["word_len"].std()), 2),
            "word_min": int(df_all["word_len"].min()),
            "word_max": int(df_all["word_len"].max()),
        },
        "markers": marker_stats,
    }
    return summary


def check_and_remove_duplicates(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    near_threshold: float = NEAR_DUPLICATE_THRESHOLD,
    min_chars_for_near_dedup: int = NEAR_DUPLICATE_MIN_CHARS,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """
    Verifica duplicatas exatas (por ID e por texto normalizado) e quase-duplicatas
    (similaridade de cosseno em TF-IDF de caracteres 3-5 >= `near_threshold`, calculada
    sobre o conteúdo sem marcadores de anonimização) entre treino e teste e dentro do
    treino. Um par só conta como quase-duplicata não trivial se o conteúdo dos dois
    textos tiver pelo menos `min_chars_for_near_dedup` caracteres.

    Regra do protocolo (Fase 0):
    - O conjunto de teste (180 exemplos) NUNCA é editado.
    - Se houver duplicatas exatas ou quase-duplicatas não-triviais entre treino e teste,
      elas são registradas e removidas do treino.
    - Pares curtos (ex.: insultos de 1-2 palavras como 'USER e vagabunda' vs 'USER vagabunda')
      e pares internos do treino são registrados na tabela de auditoria (`phase0_duplicates.csv`).
      Os pares internos do treino ficam do mesmo lado em todos os folds da CV 5 x 3 e, no
      split fixo, os grupos longos ficam integralmente em `train.csv`.
    """
    train_copy = df_train[EXPECTED_COLUMNS].copy().reset_index(drop=True)
    test_copy = df_test[EXPECTED_COLUMNS].copy().reset_index(drop=True)

    train_norm = train_copy[TEXT_COL].map(_normalize_text_for_dedup)
    test_norm = test_copy[TEXT_COL].map(_normalize_text_for_dedup)

    records: list[dict[str, Any]] = []
    train_indices_to_remove: set[int] = set()

    # 1. Duplicatas exatas de ID entre treino e teste
    shared_ids = set(train_copy[ID_COL]).intersection(set(test_copy[ID_COL]))
    for sid in shared_ids:
        tr_idx = train_copy.index[train_copy[ID_COL] == sid].tolist()
        te_idx = test_copy.index[test_copy[ID_COL] == sid].tolist()
        for i in tr_idx:
            train_indices_to_remove.add(i)
            records.append(
                {
                    "type": "exact_id_train_test",
                    "action": "removed_from_train",
                    "similarity": 1.0,
                    "train_idx": int(i),
                    "other_split": "test",
                    "other_idx": int(te_idx[0]),
                    "train_id": str(train_copy.loc[i, ID_COL]),
                    "other_id": str(test_copy.loc[te_idx[0], ID_COL]),
                    "train_label": int(train_copy.loc[i, LABEL_COL]),
                    "other_label": int(test_copy.loc[te_idx[0], LABEL_COL]),
                    "train_text": str(train_copy.loc[i, TEXT_COL]),
                    "other_text": str(test_copy.loc[te_idx[0], TEXT_COL]),
                }
            )

    # 2. Duplicatas exatas de texto entre treino e teste
    test_norm_map: dict[str, list[int]] = {}
    for j, t_norm in enumerate(test_norm):
        test_norm_map.setdefault(t_norm, []).append(j)

    for i, t_norm in enumerate(train_norm):
        if t_norm in test_norm_map:
            train_indices_to_remove.add(i)
            for j in test_norm_map[t_norm]:
                records.append(
                    {
                        "type": "exact_text_train_test",
                        "action": "removed_from_train",
                        "similarity": 1.0,
                        "train_idx": int(i),
                        "other_split": "test",
                        "other_idx": int(j),
                        "train_id": str(train_copy.loc[i, ID_COL]),
                        "other_id": str(test_copy.loc[j, ID_COL]),
                        "train_label": int(train_copy.loc[i, LABEL_COL]),
                        "other_label": int(test_copy.loc[j, LABEL_COL]),
                        "train_text": str(train_copy.loc[i, TEXT_COL]),
                        "other_text": str(test_copy.loc[j, TEXT_COL]),
                    }
                )

    # 3. Duplicatas exatas internas no treino
    seen_train_norm: dict[str, int] = {}
    for i, t_norm in enumerate(train_norm):
        if t_norm in seen_train_norm:
            first_idx = seen_train_norm[t_norm]
            train_indices_to_remove.add(i)
            records.append(
                {
                    "type": "exact_text_within_train",
                    "action": "removed_from_train",
                    "similarity": 1.0,
                    "train_idx": int(i),
                    "other_split": "train",
                    "other_idx": int(first_idx),
                    "train_id": str(train_copy.loc[i, ID_COL]),
                    "other_id": str(train_copy.loc[first_idx, ID_COL]),
                    "train_label": int(train_copy.loc[i, LABEL_COL]),
                    "other_label": int(train_copy.loc[first_idx, LABEL_COL]),
                    "train_text": str(train_copy.loc[i, TEXT_COL]),
                    "other_text": str(train_copy.loc[first_idx, TEXT_COL]),
                }
            )
        else:
            seen_train_norm[t_norm] = i

    # 4. Quase-duplicatas entre treino e teste via TF-IDF de caracteres (3-5)
    train_content = train_copy[TEXT_COL].map(_strip_placeholders_for_near_dedup)
    test_content = test_copy[TEXT_COL].map(_strip_placeholders_for_near_dedup)

    sim_train_test = _content_similarity(train_copy[TEXT_COL].tolist(), test_copy[TEXT_COL].tolist())
    max_sim_train_test = float(sim_train_test.max())

    # Pares de texto normalizado idêntico já foram tratados acima como duplicatas exatas
    near_pairs_tt = [
        (i, j) for i, j in np.argwhere(sim_train_test >= near_threshold) if train_norm[i] != test_norm[j]
    ]
    non_trivial_near_tt_count = 0
    short_lexical_overlap_tt_count = 0

    for i, j in near_pairs_tt:
        i_int, j_int = int(i), int(j)
        tr_text = str(train_copy.loc[i_int, TEXT_COL])
        te_text = str(test_copy.loc[j_int, TEXT_COL])
        is_long_enough = (
            len(train_content[i_int]) >= min_chars_for_near_dedup
            and len(test_content[j_int]) >= min_chars_for_near_dedup
        )
        if is_long_enough:
            train_indices_to_remove.add(i_int)
            non_trivial_near_tt_count += 1
            dup_type = "near_duplicate_train_test"
            action = "removed_from_train"
        else:
            short_lexical_overlap_tt_count += 1
            dup_type = "short_phrase_overlap_train_test"
            action = "kept_logged_only"

        records.append(
            {
                "type": dup_type,
                "action": action,
                "similarity": round(float(sim_train_test[i_int, j_int]), 4),
                "train_idx": i_int,
                "other_split": "test",
                "other_idx": j_int,
                "train_id": str(train_copy.loc[i_int, ID_COL]),
                "other_id": str(test_copy.loc[j_int, ID_COL]),
                "train_label": int(train_copy.loc[i_int, LABEL_COL]),
                "other_label": int(test_copy.loc[j_int, LABEL_COL]),
                "train_text": tr_text,
                "other_text": te_text,
            }
        )

    # 5. Quase-duplicatas internas no treino (registradas para manter no mesmo split)
    sim_train_train = _content_similarity(train_copy[TEXT_COL].tolist())
    max_sim_within_train = float(sim_train_train.max())
    near_pairs_tr = [
        (i, j)
        for i, j in np.argwhere(np.triu(sim_train_train, k=1) >= near_threshold)
        if train_norm[i] != train_norm[j]
    ]
    for i, j in near_pairs_tr:
        i_int, j_int = int(i), int(j)
        records.append(
            {
                "type": "near_duplicate_within_train",
                "action": "grouped_in_cv_folds",
                "similarity": round(float(sim_train_train[i_int, j_int]), 4),
                "train_idx": i_int,
                "other_split": "train",
                "other_idx": j_int,
                "train_id": str(train_copy.loc[i_int, ID_COL]),
                "other_id": str(train_copy.loc[j_int, ID_COL]),
                "train_label": int(train_copy.loc[i_int, LABEL_COL]),
                "other_label": int(train_copy.loc[j_int, LABEL_COL]),
                "train_text": str(train_copy.loc[i_int, TEXT_COL]),
                "other_text": str(train_copy.loc[j_int, TEXT_COL]),
            }
        )

    flat_top_indices = np.argsort(sim_train_test.ravel())[::-1][:5]
    top_5_closest_train_test = []
    for flat_idx in flat_top_indices:
        r_idx, c_idx = np.unravel_index(flat_idx, sim_train_test.shape)
        r_int, c_int = int(r_idx), int(c_idx)
        top_5_closest_train_test.append(
            {
                "similarity": round(float(sim_train_test[r_int, c_int]), 4),
                "train_id": str(train_copy.loc[r_int, ID_COL]),
                "test_id": str(test_copy.loc[c_int, ID_COL]),
                "train_label": int(train_copy.loc[r_int, LABEL_COL]),
                "test_label": int(test_copy.loc[c_int, LABEL_COL]),
                "train_source": str(train_copy.loc[r_int, SOURCE_COL]),
                "test_source": str(test_copy.loc[c_int, SOURCE_COL]),
                "train_text": str(train_copy.loc[r_int, TEXT_COL]),
                "test_text": str(test_copy.loc[c_int, TEXT_COL]),
            }
        )

    df_train_clean = train_copy.drop(index=sorted(train_indices_to_remove)).reset_index(drop=True)
    df_duplicates = pd.DataFrame(records)

    dedup_report = {
        "near_duplicate_threshold": near_threshold,
        "min_chars_for_near_dedup": min_chars_for_near_dedup,
        "orig_train_size": int(len(train_copy)),
        "clean_train_size": int(len(df_train_clean)),
        "removed_from_train_count": int(len(train_indices_to_remove)),
        "exact_id_overlap_train_test": int(len(shared_ids)),
        "exact_text_overlap_train_test": int(sum(1 for r in records if r["type"] == "exact_text_train_test")),
        "exact_text_duplicates_within_train": int(sum(1 for r in records if r["type"] == "exact_text_within_train")),
        "non_trivial_near_duplicates_train_test": non_trivial_near_tt_count,
        "short_phrase_overlaps_train_test": short_lexical_overlap_tt_count,
        "near_duplicates_within_train_count": int(len(near_pairs_tr)),
        "max_cosine_sim_train_test": round(max_sim_train_test, 4),
        "max_cosine_sim_within_train": round(max_sim_within_train, 4),
        "top_5_closest_pairs_train_test": top_5_closest_train_test,
    }

    return df_train_clean, dedup_report, df_duplicates


def check_source_shortcut(
    df_train: pd.DataFrame,
    random_state: int = SEED,
) -> dict[str, Any]:
    """
    Verificação rápida de atalho de fonte (Shortcut Learning - Fase 0):
    Treina classificadores lineares simples para prever `source` (`twitter` vs. `olid-br`)
    exclusivamente a partir de `text`:
      1. TF-IDF de palavras (uncased) + Regressão Logística
      2. TF-IDF de palavras + caracteres 3-5 (uncased) + LinearSVC
      3. TF-IDF de palavras (cased, sensível a `USER` vs `user`) + Regressão Logística

    A avaliação é feita por validação cruzada de 5 folds no treino original; o conjunto
    de teste não é usado.
    """
    X_train = df_train[TEXT_COL].astype(str).tolist()
    y_train = (df_train[SOURCE_COL].astype(str) == "twitter").to_numpy(dtype=int)

    pipe_lr_uncased = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced", random_state=random_state, max_iter=1000)),
        ]
    )

    pipe_svm_uncased = Pipeline(
        [
            (
                "features",
                FeatureUnion(
                    [
                        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, lowercase=True
                            ),
                        ),
                    ]
                ),
            ),
            ("clf", LinearSVC(C=1.0, class_weight="balanced", random_state=random_state)),
        ]
    )

    pipe_lr_cased = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=False)),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced", random_state=random_state, max_iter=1000)),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    # 1. LR Uncased
    oof_probs_lr = cross_val_predict(pipe_lr_uncased, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    oof_preds_lr = (oof_probs_lr >= 0.5).astype(int)
    pipe_lr_uncased.fit(X_train, y_train)

    # 2. SVM Uncased
    oof_scores_svm = cross_val_predict(pipe_svm_uncased, X_train, y_train, cv=cv, method="decision_function")
    oof_preds_svm = (oof_scores_svm >= 0.0).astype(int)

    # 3. LR Cased (mostra o efeito dos marcadores `USER` vs `user`)
    oof_probs_cased = cross_val_predict(pipe_lr_cased, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    oof_preds_cased = (oof_probs_cased >= 0.5).astype(int)
    pipe_lr_cased.fit(X_train, y_train)

    # Features do modelo uncased (vocabulário substantivo)
    feature_names = np.array(pipe_lr_uncased.named_steps["tfidf"].get_feature_names_out())
    coefs = pipe_lr_uncased.named_steps["clf"].coef_[0]
    top_twitter_idx = np.argsort(coefs)[::-1][:15]
    top_olid_idx = np.argsort(coefs)[:15]

    top_twitter_features = [
        {"feature": str(feature_names[idx]), "weight": round(float(coefs[idx]), 4)} for idx in top_twitter_idx
    ]
    top_olid_features = [
        {"feature": str(feature_names[idx]), "weight": round(float(coefs[idx]), 4)} for idx in top_olid_idx
    ]

    # Features do modelo cased (inclui USER vs user)
    feature_names_cased = np.array(pipe_lr_cased.named_steps["tfidf"].get_feature_names_out())
    coefs_cased = pipe_lr_cased.named_steps["clf"].coef_[0]
    top_cased_tw = [
        {"feature": str(feature_names_cased[idx]), "weight": round(float(coefs_cased[idx]), 4)}
        for idx in np.argsort(coefs_cased)[::-1][:8]
    ]
    top_cased_ol = [
        {"feature": str(feature_names_cased[idx]), "weight": round(float(coefs_cased[idx]), 4)}
        for idx in np.argsort(coefs_cased)[:8]
    ]

    lr_cv_f1 = float(f1_score(y_train, oof_preds_lr, average="macro"))
    svm_cv_f1 = float(f1_score(y_train, oof_preds_svm, average="macro"))
    cased_cv_f1 = float(f1_score(y_train, oof_preds_cased, average="macro"))

    shortcut_detected = max(lr_cv_f1, svm_cv_f1, cased_cv_f1) >= 0.75

    sources = df_train[SOURCE_COL].astype(str)
    labels = df_train[LABEL_COL].astype(int)
    rate_twitter = float(labels[sources == "twitter"].mean())
    rate_olid = float(labels[sources == "olid-br"].mean())
    ct = pd.crosstab(sources, labels)
    cramers_v = float(np.sqrt(chi2_contingency(ct)[0] / (len(df_train) * (min(ct.shape) - 1))))

    def _pt(value: float, digits: int = 3) -> str:
        return f"{value:.{digits}f}".replace(".", ",")

    return {
        "target_mapping": {"0": "olid-br", "1": "twitter"},
        "logistic_regression_word_tfidf_uncased": {
            "cv5_accuracy": round(float(accuracy_score(y_train, oof_preds_lr)), 4),
            "cv5_f1_macro": round(lr_cv_f1, 4),
            "cv5_roc_auc": round(float(roc_auc_score(y_train, oof_probs_lr)), 4),
        },
        "linear_svc_word_char_tfidf_uncased": {
            "cv5_accuracy": round(float(accuracy_score(y_train, oof_preds_svm)), 4),
            "cv5_f1_macro": round(svm_cv_f1, 4),
            "cv5_roc_auc": round(float(roc_auc_score(y_train, oof_scores_svm)), 4),
        },
        "logistic_regression_word_tfidf_cased": {
            "cv5_accuracy": round(float(accuracy_score(y_train, oof_preds_cased)), 4),
            "cv5_f1_macro": round(cased_cv_f1, 4),
            "cv5_roc_auc": round(float(roc_auc_score(y_train, oof_probs_cased)), 4),
            "top_features_twitter_cased": top_cased_tw,
            "top_features_olid_br_cased": top_cased_ol,
        },
        "top_features_predicting_twitter": top_twitter_features,
        "top_features_predicting_olid_br": top_olid_features,
        "shortcut_warning": shortcut_detected,
        "interpretation": (
            "ATALHO FORTE DETECTADO: a fonte (`twitter` vs. `olid-br`) é altamente previsível a partir "
            f"do texto (F1-macro na CV de 5 folds no treino: {_pt(max(lr_cv_f1, svm_cv_f1))} uncased e "
            f"{_pt(cased_cv_f1)} cased, pela padronização `USER` em maiúsculas no Twitter vs. `user` no "
            f"OLID-BR). Além disso, no treino, {_pt(100 * rate_twitter, 1)}% dos exemplos do Twitter são "
            f"misóginos contra {_pt(100 * rate_olid, 1)}% no OLID-BR (V de Cramér = {_pt(cramers_v)}). "
            "Portanto, as métricas separadas por `source` são indispensáveis na Fase 5."
            if shortcut_detected
            else "Previsibilidade moderada/baixa da fonte a partir do texto."
        ),
    }


def create_and_save_splits(
    df_train_clean: pd.DataFrame,
    df_test: pd.DataFrame,
    val_size: int = EXPECTED_VAL_SIZE,
    random_state: int = SEED,
) -> dict[str, Any]:
    """
    Cria e congela em `data/splits/`:
    1. `train.csv` (572 exemplos) e `val.csv` (144 exemplos), obtidos por divisão
       estratificada (por `label_misoginia` + `source`) do treino original de 716 exemplos,
       garantindo também que os grupos de quase-duplicatas internas do treino fiquem
       integralmente no `train.csv` (sem vazamento entre treino e validação).
    2. `test.csv` (180 exemplos originais), isolado até a Fase 5.
    3. `cv_5x3_folds.json` e `cv_5x3_folds.csv` com os índices da Validação Cruzada 5 x 3
       (15 execuções), estratificada por `label_misoginia` + `source` e agrupada: textos
       quase-duplicados ficam sempre no mesmo fold.
    """
    ensure_directories()

    if len(df_test) != EXPECTED_TEST_SIZE:
        raise ValueError(f"Tamanho do teste inesperado: {len(df_test)} != {EXPECTED_TEST_SIZE}")

    # Identifica índices envolvidos em quase-duplicatas internas longas no treino para que nunca
    # sejam divididos entre train.csv (572) e val.csv (144). Este cálculo define o split congelado:
    # a similaridade aqui é a do texto normalizado (com marcadores), como na primeira geração.
    texts_norm = df_train_clean[TEXT_COL].map(_normalize_text_for_dedup).tolist()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    sim_mat = cosine_similarity(vec.fit_transform(texts_norm))
    np.fill_diagonal(sim_mat, 0.0)
    near_pairs = np.argwhere(np.triu(sim_mat, k=1) >= NEAR_DUPLICATE_THRESHOLD)
    must_stay_in_train_indices: set[int] = set()
    for i, j in near_pairs:
        i_int, j_int = int(i), int(j)
        if len(texts_norm[i_int]) >= NEAR_DUPLICATE_MIN_CHARS and len(texts_norm[j_int]) >= NEAR_DUPLICATE_MIN_CHARS:
            must_stay_in_train_indices.add(i_int)
            must_stay_in_train_indices.add(j_int)

    strat_key_all = (
        df_train_clean[LABEL_COL].astype(str)
        + "__"
        + df_train_clean[SOURCE_COL].astype(str)
    )

    # Fazemos o split estratificado nos exemplos candidatos e mantemos os pares internos no treino,
    # preservando as proporções exatas de estratificação do total de 716 exemplos
    all_indices = np.arange(len(df_train_clean))
    locked_train_idx = np.array(sorted(must_stay_in_train_indices), dtype=int)
    free_idx = np.setdiff1d(all_indices, locked_train_idx)

    _, val_idx = train_test_split(
        free_idx,
        test_size=val_size,
        random_state=random_state,
        stratify=strat_key_all.iloc[free_idx],
    )
    train_idx = np.setdiff1d(all_indices, val_idx)

    # Ordena de forma determinística pelo índice original
    df_train_split = df_train_clean.iloc[np.sort(train_idx)][EXPECTED_COLUMNS].reset_index(drop=True)
    df_val_split = df_train_clean.iloc[np.sort(val_idx)][EXPECTED_COLUMNS].reset_index(drop=True)
    df_test_split = df_test[EXPECTED_COLUMNS].copy().reset_index(drop=True)

    assert len(df_train_split) == EXPECTED_TRAIN_SIZE, (
        f"Esperado train={EXPECTED_TRAIN_SIZE}, obtido {len(df_train_split)}"
    )
    assert len(df_val_split) == EXPECTED_VAL_SIZE, (
        f"Esperado val={EXPECTED_VAL_SIZE}, obtido {len(df_val_split)}"
    )

    df_train_split.to_csv(TRAIN_SPLIT_FILE, index=False, encoding="utf-8", lineterminator=CSV_LINE_TERMINATOR)
    df_val_split.to_csv(VAL_SPLIT_FILE, index=False, encoding="utf-8", lineterminator=CSV_LINE_TERMINATOR)
    df_test_split.to_csv(TEST_SPLIT_FILE, index=False, encoding="utf-8", lineterminator=CSV_LINE_TERMINATOR)

    # Validação Cruzada 5 x 3, estratificada por classe x fonte e agrupada por quase-duplicatas
    df_full_train = df_train_clean[EXPECTED_COLUMNS].copy().reset_index(drop=True)
    groups_716 = near_duplicate_groups(df_full_train[TEXT_COL].tolist())
    train_positions = np.sort(train_idx)

    def _make_folds(df: pd.DataFrame, strat_key: np.ndarray, groups: np.ndarray) -> list[dict[str, Any]]:
        # Um representante por grupo entra no StratifiedKFold; os demais membros do grupo seguem
        # o fold do representante. (O StratifiedGroupKFold do scikit-learn usa uma heurística
        # gulosa que, com quase todos os grupos unitários, estratifica mal.)
        representatives = pd.Series(np.arange(len(df))).groupby(groups).first().to_numpy()
        position_of_group = {groups[i]: k for k, i in enumerate(representatives)}
        unit_of_row = np.array([position_of_group[g] for g in groups])
        folds = []
        for repeat_idx in range(CV_N_REPEATS):
            splitter = StratifiedKFold(n_splits=CV_N_SPLITS, shuffle=True, random_state=random_state + repeat_idx)
            for fold_idx, (_, va_units) in enumerate(splitter.split(representatives, strat_key[representatives])):
                in_val = np.isin(unit_of_row, va_units)
                tr_idx, va_idx = np.flatnonzero(~in_val), np.flatnonzero(in_val)
                folds.append(
                    {
                        "fold_id": repeat_idx * CV_N_SPLITS + fold_idx,
                        "fold_name": f"repeat_{repeat_idx + 1}_fold_{fold_idx + 1}",
                        "repeat": repeat_idx + 1,
                        "fold": fold_idx + 1,
                        "n_train": int(len(tr_idx)),
                        "n_val": int(len(va_idx)),
                        "train_indices": [int(x) for x in tr_idx],
                        "val_indices": [int(x) for x in va_idx],
                        "train_ids": df.loc[tr_idx, ID_COL].astype(str).tolist(),
                        "val_ids": df.loc[va_idx, ID_COL].astype(str).tolist(),
                    }
                )
        return folds

    # 1) CV 5x3 sobre os 716 exemplos de treino originais (em sua ordem original)
    full_folds_list = _make_folds(df_full_train, strat_key_all.to_numpy(), groups_716)
    cv_rows_csv = [
        {
            "repeat": fold["repeat"],
            "fold": fold["fold"],
            "fold_name": fold["fold_name"],
            "row_index_in_716": idx_val,
            "id": str(df_full_train.loc[idx_val, ID_COL]),
            "label_misoginia": int(df_full_train.loc[idx_val, LABEL_COL]),
            "source": str(df_full_train.loc[idx_val, SOURCE_COL]),
        }
        for fold in full_folds_list
        for idx_val in fold["val_indices"]
    ]

    # 2) CV 5x3 restrita aos 572 exemplos de train.csv
    train572_folds_list = _make_folds(
        df_train_split, strat_key_all.to_numpy()[train_positions], groups_716[train_positions]
    )

    cv_payload = {
        "n_splits": CV_N_SPLITS,
        "n_repeats": CV_N_REPEATS,
        "total_runs": CV_N_SPLITS * CV_N_REPEATS,
        "random_state": random_state,
        "stratified_by": [LABEL_COL, SOURCE_COL],
        "grouped_by": "quase-duplicatas (similaridade de conteúdo >= limiar)",
        "n_near_duplicate_groups": int((np.bincount(groups_716) > 1).sum()),
        "full_train_716_order_ids": df_full_train[ID_COL].astype(str).tolist(),
        "folds_on_716": full_folds_list,
        "folds_on_572": train572_folds_list,
    }

    with open(CV_FOLDS_JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(cv_payload, f, indent=2, ensure_ascii=False)

    pd.DataFrame(cv_rows_csv).to_csv(CV_FOLDS_CSV_FILE, index=False, encoding="utf-8", lineterminator=CSV_LINE_TERMINATOR)

    splits_summary = {
        "random_state": random_state,
        "locked_internal_near_duplicates_in_train": int(len(locked_train_idx)),
        "files": {
            "train_csv": str(TRAIN_SPLIT_FILE.relative_to(TRAIN_SPLIT_FILE.parents[2])),
            "val_csv": str(VAL_SPLIT_FILE.relative_to(VAL_SPLIT_FILE.parents[2])),
            "test_csv": str(TEST_SPLIT_FILE.relative_to(TEST_SPLIT_FILE.parents[2])),
            "cv_json": str(CV_FOLDS_JSON_FILE.relative_to(CV_FOLDS_JSON_FILE.parents[2])),
            "cv_csv": str(CV_FOLDS_CSV_FILE.relative_to(CV_FOLDS_CSV_FILE.parents[2])),
        },
        "checksums_sha256": {
            "train_csv": _sha256_file(TRAIN_SPLIT_FILE),
            "val_csv": _sha256_file(VAL_SPLIT_FILE),
            "test_csv": _sha256_file(TEST_SPLIT_FILE),
        },
        "sizes": {
            "train": int(len(df_train_split)),
            "val": int(len(df_val_split)),
            "test": int(len(df_test_split)),
            "cv_total_folds": CV_N_SPLITS * CV_N_REPEATS,
        },
        "class_balance": {
            "train": {str(k): int(v) for k, v in df_train_split[LABEL_COL].value_counts().to_dict().items()},
            "val": {str(k): int(v) for k, v in df_val_split[LABEL_COL].value_counts().to_dict().items()},
            "test": {str(k): int(v) for k, v in df_test_split[LABEL_COL].value_counts().to_dict().items()},
        },
        "source_balance": {
            "train": {str(k): int(v) for k, v in df_train_split[SOURCE_COL].value_counts().to_dict().items()},
            "val": {str(k): int(v) for k, v in df_val_split[SOURCE_COL].value_counts().to_dict().items()},
            "test": {str(k): int(v) for k, v in df_test_split[SOURCE_COL].value_counts().to_dict().items()},
        },
        "confidence_balance": {
            "train": {str(k): int(v) for k, v in df_train_split[CONFIDENCE_COL].value_counts().to_dict().items()},
            "val": {str(k): int(v) for k, v in df_val_split[CONFIDENCE_COL].value_counts().to_dict().items()},
            "test": {str(k): int(v) for k, v in df_test_split[CONFIDENCE_COL].value_counts().to_dict().items()},
        },
    }

    return splits_summary


def load_splits(include_test: bool = False) -> dict[str, Any]:
    """
    Carrega os splits congelados da Fase 0.
    Por segurança metodológica (`O teste não participa de nenhuma decisão`),
    `test` só é retornado quando `include_test=True` (Fase 5).
    """
    if not (TRAIN_SPLIT_FILE.exists() and VAL_SPLIT_FILE.exists() and CV_FOLDS_JSON_FILE.exists()):
        raise FileNotFoundError(
            "Os splits congelados ainda não existem em `data/splits/`. Execute a Fase 0 primeiro."
        )

    result: dict[str, Any] = {
        "train": pd.read_csv(TRAIN_SPLIT_FILE, encoding="utf-8"),
        "val": pd.read_csv(VAL_SPLIT_FILE, encoding="utf-8"),
    }
    with open(CV_FOLDS_JSON_FILE, "r", encoding="utf-8") as f:
        result["cv_folds"] = json.load(f)

    if include_test:
        result["test"] = pd.read_csv(TEST_SPLIT_FILE, encoding="utf-8")

    return result


def generate_phase0_figures(
    df_train_orig: pd.DataFrame,
    df_test_orig: pd.DataFrame,
    shortcut_report: dict[str, Any],
) -> dict[str, str]:
    """Gera e salva os gráficos diagnósticos da Fase 0 em `outputs/figures/`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df_all = pd.concat(
        [df_train_orig.assign(split="Treino (716)"), df_test_orig.assign(split="Teste (180)")],
        ignore_index=True,
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    ct_split = pd.crosstab(df_all["split"], df_all[LABEL_COL].map({0: "Não Misógino (0)", 1: "Misógino (1)"}))
    ct_split.plot(kind="bar", ax=axes[0], color=["#4C72B0", "#DD8452"], rot=0)
    axes[0].set_title("Distribuição de Classes por Split Original")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Número de Textos")
    axes[0].legend(title="Classe")

    ct_source = pd.crosstab(df_all[SOURCE_COL], df_all[LABEL_COL].map({0: "Não Misógino (0)", 1: "Misógino (1)"}))
    ct_source.plot(kind="bar", ax=axes[1], color=["#4C72B0", "#DD8452"], rot=0)
    axes[1].set_title("Origem (source) × Classe (label_misoginia)")
    axes[1].set_xlabel("Fonte (source)")
    axes[1].set_ylabel("Número de Textos")
    axes[1].legend(title="Classe")

    ct_conf = pd.crosstab(df_all[CONFIDENCE_COL], df_all[LABEL_COL].map({0: "Não Misógino (0)", 1: "Misógino (1)"}))
    ct_conf.plot(kind="bar", ax=axes[2], color=["#4C72B0", "#DD8452"], rot=0)
    axes[2].set_title("Concordância (confidence_label) × Classe")
    axes[2].set_xlabel("Concordância")
    axes[2].set_ylabel("Número de Textos")
    axes[2].legend(title="Classe")

    plt.tight_layout()
    overview_path = FIGURES_DIR / "phase0_overview.png"
    fig.savefig(overview_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    top_tw = shortcut_report["top_features_predicting_twitter"][:10][::-1]
    top_ol = shortcut_report["top_features_predicting_olid_br"][:10][::-1]

    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 4.5))
    axes2[0].barh([x["feature"] for x in top_ol], [abs(x["weight"]) for x in top_ol], color="#55A868")
    axes2[0].set_title("Top 10 Termos Preditivos de 'olid-br' (Uncased)")
    axes2[0].set_xlabel("|Peso Regressão Logística|")

    axes2[1].barh([x["feature"] for x in top_tw], [x["weight"] for x in top_tw], color="#C44E52")
    axes2[1].set_title("Top 10 Termos Preditivos de 'twitter' (Uncased)")
    axes2[1].set_xlabel("Peso Regressão Logística")

    plt.tight_layout()
    shortcut_fig_path = FIGURES_DIR / "phase0_source_shortcut_features.png"
    fig2.savefig(shortcut_fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig2)

    return {
        "overview_figure": str(overview_path.relative_to(overview_path.parents[2])),
        "shortcut_figure": str(shortcut_fig_path.relative_to(shortcut_fig_path.parents[2])),
    }


def run_phase0_pipeline(force_download: bool = False) -> dict[str, Any]:
    """
    Executa todas as etapas da Fase 0 de ponta a ponta e salva o relatório
    consolidado em `outputs/metrics/phase0_report.json`.
    """
    ensure_directories()
    dl_meta = download_miso_br(force=force_download)
    df_train_orig, df_test_orig = load_raw_miso_br()

    inspection = inspect_dataset(df_train_orig, df_test_orig)
    df_train_clean, dedup_report, df_duplicates = check_and_remove_duplicates(df_train_orig, df_test_orig)
    shortcut_report = check_source_shortcut(df_train_clean)
    splits_summary = create_and_save_splits(df_train_clean, df_test_orig)
    figures_info = generate_phase0_figures(df_train_orig, df_test_orig, shortcut_report)

    if len(df_duplicates) > 0:
        df_duplicates.to_csv(
            METRICS_DIR / "phase0_duplicates.csv", index=False, encoding="utf-8", lineterminator=CSV_LINE_TERMINATOR
        )

    full_report = {
        "phase": "Fase 0 — Preparação dos Dados",
        "download_metadata": dl_meta,
        "dataset_inspection": inspection,
        "deduplication_report": dedup_report,
        "source_shortcut_report": shortcut_report,
        "splits_summary": splits_summary,
        "figures": figures_info,
    }

    report_path = METRICS_DIR / "phase0_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2, ensure_ascii=False)

    return full_report


if __name__ == "__main__":
    report = run_phase0_pipeline()
    print("Fase 0 concluída com sucesso!")
    print(f"Splits salvos: {report['splits_summary']['sizes']}")
