"""
Módulo de avaliação do projeto MISO-BR:
- Métricas do protocolo (F1-macro; precisão, recall e F1 da classe misógina; PR-AUC; ROC-AUC)
- Métricas por subgrupo (`source`, `confidence_label`)
- Teste t corrigido para validação cruzada repetida (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004)
- Correção de Holm para comparações múltiplas
- Bootstrap do F1-macro: intervalo de confiança e diferença pareada entre dois modelos

O teste de McNemar (usado apenas no teste) entra na Fase 5.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

METRIC_NAMES = ["f1_macro", "precision_pos", "recall_pos", "f1_pos", "pr_auc", "roc_auc"]


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float] | None = None,
) -> dict[str, float]:
    """
    Calcula as métricas do protocolo para classificação binária (1 = misógino).

    `y_score` é qualquer escore contínuo em que valores maiores indicam a classe 1
    (probabilidade, log-odds ou margem); PR-AUC e ROC-AUC dependem só da ordenação.
    A PR-AUC é a precisão média (*average precision*), sem interpolação linear.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    precision, recall, f1_pos, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average=None, zero_division=0
    )
    metrics = {
        "f1_macro": float(f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)),
        "precision_pos": float(precision[0]),
        "recall_pos": float(recall[0]),
        "f1_pos": float(f1_pos[0]),
        "pr_auc": float("nan"),
        "roc_auc": float("nan"),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        y_score = np.asarray(y_score, dtype=float)
        metrics["pr_auc"] = float(average_precision_score(y_true, y_score))
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return metrics


def metrics_by_group(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float] | None,
    groups: Sequence[Any],
) -> pd.DataFrame:
    """Calcula as métricas separadamente para cada valor de `groups` (ex.: `source`)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    groups = np.asarray(groups)
    rows = []
    for group in sorted(pd.unique(groups)):
        mask = groups == group
        row = {"group": group, "n": int(mask.sum()), "positive_rate": float(y_true[mask].mean())}
        row.update(
            compute_metrics(
                y_true[mask], y_pred[mask], None if y_score is None else np.asarray(y_score)[mask]
            )
        )
        rows.append(row)
    return pd.DataFrame(rows)


def corrected_resampled_ttest(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_train: int,
    n_test: int,
) -> tuple[float, float]:
    """
    Teste t pareado corrigido para validação cruzada repetida (r x k folds).

    Os folds compartilham dados de treino, então as diferenças por fold não são
    independentes e o teste t pareado comum subestima a variância. A correção de
    Nadeau & Bengio (2003) troca o fator 1/J por (1/J + n_test/n_train), com
    J = r * k diferenças e J - 1 graus de liberdade (Bouckaert & Frank, 2004).

    Retorna (estatística t, p-valor bilateral).
    """
    diff = np.asarray(scores_a, dtype=float) - np.asarray(scores_b, dtype=float)
    n = len(diff)
    variance = diff.var(ddof=1)
    if variance == 0.0:
        return 0.0, 1.0
    t_stat = diff.mean() / np.sqrt((1.0 / n + n_test / n_train) * variance)
    p_value = 2.0 * stats.t.sf(abs(t_stat), df=n - 1)
    return float(t_stat), float(p_value)


def holm_correction(p_values: Sequence[float]) -> np.ndarray:
    """Devolve os p-valores ajustados pelo método de Holm (1979), na ordem original."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted_sorted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = np.minimum(adjusted_sorted, 1.0)
    return adjusted


def _bootstrap_f1_macro(y_true: np.ndarray, y_pred: np.ndarray, indices: np.ndarray) -> np.ndarray:
    """F1-macro binário de cada reamostragem (linhas de `indices`), calculado de forma vetorizada."""
    yt, yp = y_true[indices], y_pred[indices]
    tp = (yt & yp).sum(axis=1)
    fp = ((1 - yt) & yp).sum(axis=1)
    fn = (yt & (1 - yp)).sum(axis=1)
    tn = ((1 - yt) & (1 - yp)).sum(axis=1)
    f1_pos = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1_neg = 2 * tn / np.maximum(2 * tn + fp + fn, 1)
    return (f1_pos + f1_neg) / 2


def bootstrap_f1_macro_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    n_resamples: int = 10000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> dict[str, float]:
    """
    Intervalo de confiança percentil do F1-macro por bootstrap (reamostragem dos exemplos
    com reposição). Retorna a estimativa pontual e os limites `ci_low` e `ci_high`.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    rng = np.random.default_rng(random_state)
    indices = rng.integers(0, len(y_true), size=(n_resamples, len(y_true)))
    samples = _bootstrap_f1_macro(y_true, y_pred, indices)
    alpha = (1.0 - confidence) / 2.0
    return {
        "f1_macro": float(_bootstrap_f1_macro(y_true, y_pred, np.arange(len(y_true))[None, :])[0]),
        "ci_low": float(np.quantile(samples, alpha)),
        "ci_high": float(np.quantile(samples, 1.0 - alpha)),
    }


def paired_bootstrap_f1_macro(
    y_true: Sequence[int],
    y_pred_a: Sequence[int],
    y_pred_b: Sequence[int],
    n_resamples: int = 10000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> dict[str, float]:
    """
    Bootstrap pareado da diferença de F1-macro (A - B): os dois modelos são avaliados nas
    mesmas reamostragens. Retorna a diferença pontual, o intervalo percentil e um p-valor
    bilateral aproximado (2 x a menor fração de reamostragens de cada lado de zero).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred_a = np.asarray(y_pred_a, dtype=int)
    y_pred_b = np.asarray(y_pred_b, dtype=int)
    rng = np.random.default_rng(random_state)
    indices = rng.integers(0, len(y_true), size=(n_resamples, len(y_true)))
    diff = _bootstrap_f1_macro(y_true, y_pred_a, indices) - _bootstrap_f1_macro(y_true, y_pred_b, indices)
    full = np.arange(len(y_true))[None, :]
    alpha = (1.0 - confidence) / 2.0
    return {
        "diff": float(_bootstrap_f1_macro(y_true, y_pred_a, full)[0] - _bootstrap_f1_macro(y_true, y_pred_b, full)[0]),
        "ci_low": float(np.quantile(diff, alpha)),
        "ci_high": float(np.quantile(diff, 1.0 - alpha)),
        "p_value": float(min(1.0, 2.0 * min((diff <= 0).mean(), (diff >= 0).mean()))),
    }
