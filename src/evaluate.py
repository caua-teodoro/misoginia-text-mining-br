"""
Módulo de avaliação final e estatística do projeto MISO-BR (Fases 1 a 5):
- Métricas do protocolo (F1-macro; precisão, recall e F1 da classe misógina; PR-AUC; ROC-AUC)
- Métricas por subgrupo (`source`, `confidence_label`)
- Teste t corrigido para validação cruzada repetida (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004)
- Correção de Holm para comparações múltiplas
- Bootstrap do F1-macro: intervalo de confiança e diferença pareada entre dois modelos
- Teste de McNemar para comparação pareada de classificadores no conjunto de teste (Fase 5)
- Pipeline completo da Fase 5 (`run_phase5_pipeline`): avaliação única no conjunto de teste (180),
  comparação estatística com correção de Holm, métricas por subgrupo, análise qualitativa e
  quantitativa de erros (RQ2), explicabilidade de termos e escolha do melhor modelo absoluto
  e do melhor modelo de baixo custo (RQ1).
"""

from __future__ import annotations

import json
import math
import platform
import re
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

METRIC_NAMES = ["f1_macro", "precision_pos", "recall_pos", "f1_pos", "pr_auc", "roc_auc"]


# =============================================================================
# 1. Métricas e Testes Estatísticos
# =============================================================================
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
        valid_mask = ~np.isnan(y_score)
        if valid_mask.sum() > 0 and len(np.unique(y_true[valid_mask])) == 2:
            metrics["pr_auc"] = float(average_precision_score(y_true[valid_mask], y_score[valid_mask]))
            metrics["roc_auc"] = float(roc_auc_score(y_true[valid_mask], y_score[valid_mask]))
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
    if m == 0:
        return np.array([], dtype=float)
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


def mcnemar_test(
    y_true: Sequence[int],
    y_pred_a: Sequence[int],
    y_pred_b: Sequence[int],
) -> dict[str, float | int]:
    """
    Teste de McNemar para dois classificadores avaliados nos mesmos exemplos.

    Compara os pares discordantes:
    - `b` (`n_a_right_b_wrong`): exemplos em que A acerta e B erra
    - `c` (`n_a_wrong_b_right`): exemplos em que A erra e B acerta

    Calcula tanto a estatística qui-quadrado com correção de continuidade de Edwards
    ((|b - c| - 1)^2 / (b + c)) quanto o p-valor binomial exato bilateral (Binomial(b + c, 0.5)),
    recomendado quando b + c < 25 (Dietterich, 1998).
    """
    y_true = np.asarray(y_true, dtype=int)
    correct_a = np.asarray(y_pred_a, dtype=int) == y_true
    correct_b = np.asarray(y_pred_b, dtype=int) == y_true

    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n_discordant = b + c

    if n_discordant == 0:
        chi2_cc = 0.0
        p_chi2 = 1.0
        p_exact = 1.0
    else:
        chi2_cc = float((max(0, abs(b - c) - 1) ** 2) / n_discordant)
        p_chi2 = float(stats.chi2.sf(chi2_cc, df=1))
        p_exact = float(stats.binomtest(b, n=n_discordant, p=0.5, alternative="two-sided").pvalue)

    return {
        "n_both_correct": int(np.sum(correct_a & correct_b)),
        "n_both_wrong": int(np.sum(~correct_a & ~correct_b)),
        "n_a_right_b_wrong": b,
        "n_a_wrong_b_right": c,
        "n_discordant": n_discordant,
        "chi2_cc": chi2_cc,
        "p_chi2": p_chi2,
        "p_exact": p_exact,
        "p_value": p_exact if n_discordant < 25 else p_chi2,
    }


# =============================================================================
# 2. Categorização Qualitativa de Erros (RQ2 — Categorias da Dissertação)
# =============================================================================
_RE_SEXUAL_HARASSMENT = re.compile(
    r"\b(puta\w*|vagabund\w*|piranh\w*|vadi\w*|cadel\w*|cachorr\w*|prostitut\w*|marmit\w*|"
    r"arrombad\w*|safad\w*|gostos\w*|peit\w*|bund\w*|rab\w*|bucet\w*| chup\w*|met[eo]\w*|com[ei]r?\b|"
    r"estupr\w*|assedi\w*|pelad\w*|corpo)\b",
    flags=re.IGNORECASE,
)
_RE_INTELLECTUAL = re.compile(
    r"\b(burr\w*|louc\w*|doid\w*|maluc\w*|hist[eé]ric\w*|desequilibrad\w*|incapaz\w*|"
    r"incompetent\w*|retardad\w*|imbecil\w*|idiot\w*|acéfal\w*|jument\w*|ant[ao]\b|gravidez|gr[aá]vida|"
    r"qi\b|intelig[eê]nc\w*|neur[oô]ni\w*|pensar|c[eé]rebro)\b",
    flags=re.IGNORECASE,
)
_RE_STEREOTYPE = re.compile(
    r"\b(cozinh\w*|lou[cç]a|lavar|passar|obedec\w*|submiss\w*|volante|dirigir|"
    r"coisa de mulher|lugar de mulher|mulherzinha\w*|feminist\w*|feminaz\w*|empoderad\w*|"
    r"casar|marido|dona de casa|fofoqueir\w*|interesseir\w*|pens[aã]o|golpe da barriga)\b",
    flags=re.IGNORECASE,
)
_RE_THREAT = re.compile(
    r"\b(matar|morte|morrer|surra|apanhar|bater|espancar|agredir|porrada|soco|tapa|"
    r"merece apanhar|mereceu|cadeia|fogo|bala|tiro|viol[eê]ncia)\b",
    flags=re.IGNORECASE,
)
_RE_EXPLICIT_SLUR = re.compile(
    r"\b(puta\w*|vagabund\w*|piranh\w*|vadi\w*|cadel\w*|cachorr\w*|prostitut\w*|arrombad\w*|"
    r"merda|bosta|lixo|imund\w*|desgra[cç]\w*|maldit\w*|ot[aá]ri\w*|babac\w*|fdp|caralh\w*|porra)\b",
    flags=re.IGNORECASE,
)
_RE_AFFECTION_SLANG = re.compile(
    r"\b(amo|amar|linda\w*|maravilhos\w*|rainha|diva|deusa|perfeit\w*|f[aã]\b|parab[eé]ns|orgulho)\b",
    flags=re.IGNORECASE,
)
_RE_POLITICAL_PUBLIC = re.compile(
    r"\b(lula|bolsonaro|pt\b|pl\b|stf|esquerda|direita|govern\w*|ministr\w*|deputad\w*|"
    r"senador\w*|president\w*|pol[ií]tic\w*|imposto|corrup\w*|elei[cç]\w*|voto|partido|marina|janja|dilma|gleisi)\b",
    flags=re.IGNORECASE,
)


def classify_error_instance(text: str, y_true: int, y_pred: int) -> dict[str, str]:
    """
    Classifica um erro (Falso Negativo ou Falso Positivo) segundo:
    1. As 4 categorias da dissertação (Seção 4.2, págs. 47–48) para Falsos Negativos (`y_true=1, y_pred=0`),
       ou a causa de confusão para Falsos Positivos (`y_true=0, y_pred=1`);
    2. A presença de insulto explícito vs. manifestação sutil / irônica / implícita (RQ2).
    """
    t = str(text)
    has_explicit = bool(_RE_EXPLICIT_SLUR.search(t))
    style = "Explícito (xingamento/palavrão)" if has_explicit else "Sutil / implícito / ironia"

    if y_true == 1 and y_pred == 0:
        error_type = "FN (Falso Negativo)"
        if _RE_THREAT.search(t):
            category = "Violência simbólica / ameaça"
        elif _RE_SEXUAL_HARASSMENT.search(t):
            category = "Sexualização / assédio / insulto moralista"
        elif _RE_STEREOTYPE.search(t):
            category = "Estereótipo de gênero / submissão"
        elif _RE_INTELLECTUAL.search(t):
            category = "Desqualificação intelectual / psicológica"
        else:
            category = "Estereótipo de gênero / ironia contextual"
    elif y_true == 0 and y_pred == 1:
        error_type = "FP (Falso Positivo)"
        if _RE_AFFECTION_SLANG.search(t):
            category = "Ressignificação afetuosa / elogio / gíria"
        elif _RE_POLITICAL_PUBLIC.search(t):
            category = "Crítica política / pública sem viés de gênero"
        elif has_explicit or _RE_SEXUAL_HARASSMENT.search(t):
            category = "Toxicidade / xingamento sem motivação de gênero"
        else:
            category = "Menção ao feminino / ambiguidade contextual"
    else:
        error_type = "Acerto"
        category = "Acerto"

    return {
        "error_type": error_type,
        "dissertation_category": category,
        "linguistic_style": style,
    }


# =============================================================================
# 3. Explicabilidade dos Termos Mais Influentes (RQ2)
# =============================================================================
def extract_explainability_terms(
    df_train: pd.DataFrame,
    top_k: int = 20,
) -> pd.DataFrame:
    """
    Extrai os termos (palavras/bigramas e n-gramas de caracteres) de maior peso positivo
    (associados à classe 1 = misógino) e negativo (associados à classe 0 = não misógino)
    nos modelos lineares ajustados no treino (572):
    1. `Regressão Logística + TF-IDF palavras` (pesos diretos em uni/bigramas de palavras)
    2. `NB-SVM + TF-IDF caracteres (3–5)` (peso efetivo `log_count_ratio_ * coef_` do melhor clássico)
    """
    from src.config import LABEL_COL, SEED, TEXT_COL
    from src.features import build_pipeline

    texts_train = df_train[TEXT_COL].astype(str).tolist()
    y_train = df_train[LABEL_COL].to_numpy(dtype=int)

    rows: list[dict[str, Any]] = []

    # 1. Termos de palavras (uni + bigramas) via Regressão Logística + TF-IDF palavras
    pipe_word = build_pipeline("logreg", "tfidf_word", {"C": 10.0}, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe_word.fit(texts_train, y_train)
    vec_word = pipe_word.named_steps["features"]
    clf_word = pipe_word.named_steps["clf"]
    vocab_word = np.asarray(vec_word.get_feature_names_out())
    weights_word = clf_word.coef_.ravel()

    top_pos_idx = np.argsort(weights_word)[::-1][:top_k]
    top_neg_idx = np.argsort(weights_word)[:top_k]
    for rank, idx in enumerate(top_pos_idx, start=1):
        rows.append(
            {
                "model": "Regressão Logística + TF-IDF palavras",
                "feature_type": "word_ngram",
                "direction": "Misógino (+1)",
                "rank": rank,
                "term": str(vocab_word[idx]),
                "weight": float(weights_word[idx]),
            }
        )
    for rank, idx in enumerate(top_neg_idx, start=1):
        rows.append(
            {
                "model": "Regressão Logística + TF-IDF palavras",
                "feature_type": "word_ngram",
                "direction": "Não misógino (0)",
                "rank": rank,
                "term": str(vocab_word[idx]),
                "weight": float(weights_word[idx]),
            }
        )

    # 2. N-gramas de caracteres (3–5) via NB-SVM + TF-IDF caracteres (3–5)
    pipe_char = build_pipeline("nbsvm", "tfidf_char", {"beta": 1.0, "C": 10.0}, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe_char.fit(texts_train, y_train)
    vec_char = pipe_char.named_steps["features"]
    clf_char = pipe_char.named_steps["clf"]
    vocab_char = np.asarray(vec_char.get_feature_names_out())
    weights_char = clf_char.log_count_ratio_ * clf_char.coef_

    top_pos_char = np.argsort(weights_char)[::-1][:top_k]
    top_neg_char = np.argsort(weights_char)[:top_k]
    for rank, idx in enumerate(top_pos_char, start=1):
        rows.append(
            {
                "model": "NB-SVM + TF-IDF caracteres (3–5)",
                "feature_type": "char_ngram",
                "direction": "Misógino (+1)",
                "rank": rank,
                "term": repr(str(vocab_char[idx])),
                "weight": float(weights_char[idx]),
            }
        )
    for rank, idx in enumerate(top_neg_char, start=1):
        rows.append(
            {
                "model": "NB-SVM + TF-IDF caracteres (3–5)",
                "feature_type": "char_ngram",
                "direction": "Não misógino (0)",
                "rank": rank,
                "term": repr(str(vocab_char[idx])),
                "weight": float(weights_char[idx]),
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# 4. Gráficos da Fase 5
# =============================================================================
# Campeões de família fixados ANTES do teste (Fases 1–3, por validação/CV)
FAMILY_CHAMPIONS = {
    "A": "nbsvm_tfidf_char",  # Fase 1: líder na validação, na CV 5 x 3 e na CV aninhada
    "B": "e5_base",           # Fase 2: líder da Família B na validação
    "C": "bertimbau_large",   # Fase 2: líder da Família C na validação (média de 3 seeds)
    "D": "sabia_few_shot",    # Fase 3: líder da Família D na validação
}


def _fig_label(r: pd.Series) -> str:
    tag = f"{r['family']} · ensemble" if r.get("model_type") == "ensemble" else str(r["family"])
    return f"[{tag}] {r['model']}"


def generate_phase5_figures(
    results_df: pd.DataFrame,
    subgroups_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    df_test: pd.DataFrame,
) -> dict[str, str]:
    """Gera e salva em `outputs/figures/` as 4 figuras consolidadas da Fase 5."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.config import FIGURES_DIR, ID_COL, LABEL_COL, REFERENCE_BASELINES

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    family_colors = {
        "A": "#2b5c8f",
        "B": "#3690c0",
        "C": "#d95f02",
        "D": "#7570b3",
        "Ref": "#888888",
    }

    # Figura 1: Ranking F1-macro no teste com IC 95% por bootstrap
    fig1_path = FIGURES_DIR / "phase5_test_ranking_ci.png"
    plot_df = results_df.sort_values("f1_macro", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=160)
    y_pos = np.arange(len(plot_df))
    colors = [family_colors.get(str(f), "#444444") for f in plot_df["family"]]
    xerr_low = plot_df["f1_macro"] - plot_df["f1_macro_ci_low"]
    xerr_high = plot_df["f1_macro_ci_high"] - plot_df["f1_macro"]

    hatches = ["//" if t == "ensemble" else ("xx" if t == "reference" else "") for t in plot_df["model_type"]]
    ax.barh(y_pos, plot_df["f1_macro"], color=colors, alpha=0.88, height=0.62, hatch=hatches)
    ax.errorbar(
        plot_df["f1_macro"],
        y_pos,
        xerr=[xerr_low, xerr_high],
        fmt="none",
        ecolor="#1f1f1f",
        elinewidth=1.4,
        capsize=4,
    )
    for i, row in plot_df.iterrows():
        ax.text(
            min(0.97, float(row["f1_macro_ci_high"]) + 0.008),
            i,
            f"{row['f1_macro']:.3f} [{row['f1_macro_ci_low']:.3f}, {row['f1_macro_ci_high']:.3f}]",
            va="center",
            fontsize=8.5,
            fontweight="normal",
        )
    ax.axvline(
        REFERENCE_BASELINES["RandomForest_Dissertacao_F1_Macro"],
        color="#666666",
        linestyle="--",
        linewidth=1.1,
        label="Ref. Dissertação: RF (0,676)",
    )
    ax.axvline(
        REFERENCE_BASELINES["BERTimbau_Dissertacao_F1_Macro"],
        color="#b2182b",
        linestyle=":",
        linewidth=1.3,
        label="Ref. Dissertação: BERTimbau (0,833)",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([_fig_label(r) for _, r in plot_df.iterrows()], fontsize=9)
    ax.set_xlim(0.45, 1.03)
    ax.set_xlabel("F1-macro no Conjunto de Teste (n = 180) com IC 95% (Bootstrap)")
    ax.set_title(
        "Fase 5 — Desempenho Final no Conjunto de Teste (Avaliação Única)\n"
        "hachurado: ensemble (3 treinos e 3 inferências) e regra de referência, fora do ranking",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig1_path, bbox_inches="tight")
    plt.close(fig)

    # Figura 2: Desempenho por subgrupo (source e confidence_label)
    fig2_path = FIGURES_DIR / "phase5_subgroups_comparison.png"
    main_models = results_df[results_df["family"].isin(["A", "B", "C", "D"])].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=160, sharey=True)
    y_idx = np.arange(len(main_models))
    bar_h = 0.36

    axes[0].barh(y_idx - bar_h / 2, main_models["f1_macro_twitter"], height=bar_h, color="#1d91c0", label="Twitter/X (n=71)")
    axes[0].barh(y_idx + bar_h / 2, main_models["f1_macro_olid"], height=bar_h, color="#41ab5d", label="OLID-BR (n=109)")
    axes[0].set_yticks(y_idx)
    axes[0].set_yticklabels([_fig_label(r) for _, r in main_models.iterrows()], fontsize=8.5)
    axes[0].set_xlabel("F1-macro no Teste")
    axes[0].set_title("Por Origem (source: Twitter vs. OLID-BR)", fontsize=10, fontweight="bold")
    axes[0].set_xlim(0.35, 0.95)
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].invert_yaxis()

    axes[1].barh(y_idx - bar_h / 2, main_models["f1_macro_unanimous"], height=bar_h, color="#2b5c8f", label="Unânime (unanimous)")
    axes[1].barh(y_idx + bar_h / 2, main_models["f1_macro_majority"], height=bar_h, color="#f16913", label="Maioria (majority)")
    axes[1].set_xlabel("F1-macro no Teste")
    axes[1].set_title("Por Concordância (confidence_label)", fontsize=10, fontweight="bold")
    axes[1].set_xlim(0.35, 0.95)
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.suptitle("Fase 5 — Desempenho por Subgrupo no Conjunto de Teste (RQ2)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig2_path, bbox_inches="tight")
    plt.close(fig)

    # Figura 3: Matrizes de confusão dos 3 principais representantes (Melhor Geral, Melhor Encoder, Melhor Baixo Custo)
    fig3_path = FIGURES_DIR / "phase5_confusion_matrices.png"
    available = set(results_df["model_key"])
    top_keys = [FAMILY_CHAMPIONS[f] for f in ("C", "D", "B", "A") if FAMILY_CHAMPIONS[f] in available]

    fig, axes = plt.subplots(1, len(top_keys), figsize=(3.4 * len(top_keys), 3.6), dpi=160)
    if len(top_keys) == 1:
        axes = [axes]
    test_ids = df_test[ID_COL].astype(str).to_numpy()
    y_true = df_test[LABEL_COL].to_numpy(dtype=int)

    for ax, mkey in zip(axes, top_keys):
        row_info = results_df[results_df["model_key"] == mkey].iloc[0]
        sub_p = preds_df[preds_df["model_key"] == mkey].set_index(ID_COL).loc[test_ids]
        ok = sub_p["valid"].to_numpy(dtype=bool)
        y_pred = sub_p["y_pred_scored"].to_numpy(dtype=int)
        # Respostas inválidas (LLMs) ficam fora da matriz: não são predição 0 nem 1
        cm = confusion_matrix(y_true[ok], y_pred[ok], labels=[0, 1])
        n_inv = int((~ok).sum())
        ax.imshow(cm, cmap="Blues")
        for r_i in range(2):
            for c_i in range(2):
                ax.text(
                    c_i,
                    r_i,
                    str(cm[r_i, c_i]),
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color="white" if cm[r_i, c_i] > cm.max() / 2 else "#1f1f1f",
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"], fontsize=8.5)
        ax.set_yticklabels(["Real 0", "Real 1"], fontsize=8.5)
        inv_txt = f" | {n_inv} inválidas fora da matriz" if n_inv else ""
        ax.set_title(f"[{row_info['family']}] {row_info['model']}\nF1={row_info['f1_macro']:.3f}{inv_txt}", fontsize=8.5, fontweight="bold")
    fig.suptitle("Matrizes de Confusão no Teste (n = 180) — Campeões por Família", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig3_path, bbox_inches="tight")
    plt.close(fig)

    # Figura 4: Fronteira Custo/Latência vs. F1-macro no Teste
    fig4_path = FIGURES_DIR / "phase5_cost_vs_f1_pareto.png"
    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=160)
    cand = results_df[results_df["family"].isin(["A", "B", "C", "D"])].copy()
    for _, r in cand.iterrows():
        lat = max(float(r["latency_ms_per_1k"]), 10.0)
        f1 = float(r["f1_macro"])
        c = family_colors.get(str(r["family"]), "#333333")
        marker = "D" if r["model_type"] == "ensemble" else "o"
        ax.scatter(lat, f1, s=110, marker=marker, color=c, edgecolors="#1f1f1f", linewidth=1.0, zorder=4)
        ax.annotate(
            f"{_fig_label(r)} ({f1:.3f})",
            (lat, f1),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Latência de Inferência por 1.000 textos (ms, escala log)")
    ax.set_ylabel("F1-macro no Conjunto de Teste (n = 180)")
    ax.set_title(
        "Fase 5 — Desempenho vs. Latência de Inferência (RQ1)\n"
        "losango = ensemble (latência = soma das 3 inferências)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(fig4_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "ranking_ci_figure": str(fig1_path),
        "subgroups_figure": str(fig2_path),
        "confusion_matrices_figure": str(fig3_path),
        "cost_pareto_figure": str(fig4_path),
    }


# =============================================================================
# 5. Pipeline Completo da Fase 5 (Avaliação Final no Teste)
# =============================================================================
def _ensure_encoder_checkpoint_and_predict_test(
    model_key: str,
    learning_rate: float,
    seed: int,
    target_best_epoch: int,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Garante que o checkpoint do encoder `model_key` na `seed` exista em `ENCODER_CHECKPOINTS_DIR`
    (treinando até `target_best_epoch` caso ainda não esteja em disco) e avalia em `df_test`.
    """
    from src.config import ENCODER_CHECKPOINTS_DIR, FAMILY_C_MODELS, LABEL_COL, TEXT_COL
    from src.train_encoder import fine_tune_single_encoder, predict_with_saved_encoder

    cfg = FAMILY_C_MODELS[model_key]
    ckpt_dir = ENCODER_CHECKPOINTS_DIR / model_key / f"seed_{seed}"
    meta_file = ckpt_dir / "training_run.json"

    if not meta_file.exists():
        if verbose:
            print(
                f"[Fase 5 · Família C] Gerando checkpoint de {cfg['label']} "
                f"(seed={seed}, lr={learning_rate}, best_epoch={target_best_epoch})..."
            )
        fine_tune_single_encoder(
            hf_id=cfg["hf_id"],
            texts_train=df_train[TEXT_COL].astype(str).tolist(),
            y_train=df_train[LABEL_COL].to_numpy(dtype=int),
            texts_val=df_val[TEXT_COL].astype(str).tolist(),
            y_val=df_val[LABEL_COL].to_numpy(dtype=int),
            learning_rate=learning_rate,
            seed=seed,
            batch_size=int(cfg["batch_size"]),
            grad_accum=int(cfg["grad_accum"]),
            gradient_checkpointing=bool(cfg["gradient_checkpointing"]),
            # Mantém o escalonamento de LR idêntico (10 épocas), mas encerra na melhor época conhecida
            max_epochs=10,
            stop_at_epoch=target_best_epoch,
            save_dir=ckpt_dir,
        )

    out_test = predict_with_saved_encoder(
        checkpoint_dir=ckpt_dir,
        texts=df_test[TEXT_COL].astype(str).tolist(),
    )
    return out_test


def run_phase5_pipeline(verbose: bool = True) -> dict[str, Any]:
    """
    Executa a Fase 5 completa:
    1. Carrega os splits congelados (`train`: 572, `val`: 144, `test`: 180) — única fase
       autorizada a ler `test.csv`.
    2. Avalia no conjunto de teste (180) os campeões e representantes de cada família:
       - Família A: `NB-SVM + TF-IDF caracteres (3–5)` e `Regressão Logística + TF-IDF palavras + caracteres`
       - Família B: `multilingual-E5 + Regressão Logística` e `SetFit (multilingual-E5)`
       - Família C: `BERTimbau Large` (3 seeds `42, 100, 2024`), `BERTimbau Base` (`seed=42`) e
         `BERTabaporu` (`seed=42`). ATENÇÃO: a linha `bertimbau_large` do ranking é o ensemble das
         3 seeds (média de probabilidades), não um modelo único; as seeds individuais ficam em
         `phase5_test_seeds_runs.csv`. Os demais encoders entram com uma seed só, então a
         comparação com o líder não é entre iguais. A latência registrada é a média de um modelo
         (o ensemble custa três inferências).
       - Família D: a melhor configuração de cada LLM na validação: `Sabiá S5 (Maritaca) · few_shot` e
         `GPT-6.1 Sol (OpenAI) · zero_shot`
       - Referência: Regra de atalho pela fonte (`source`: `twitter -> 1`, `olid-br -> 0`)
    3. Calcula IC 95% por bootstrap (10.000 reamostragens), bootstrap pareado e teste de McNemar
       com correção de Holm entre os finalistas.
    4. Calcula métricas estratificadas por `source` (`twitter` vs. `olid-br`) e `confidence_label`
       (`unanimous` vs. `majority`).
    5. Realiza a análise qualitativa e quantitativa de erros dos 3 melhores modelos (RQ2) e extrai
       os termos mais influentes para explicabilidade.
    6. Seleciona o melhor modelo absoluto e o melhor modelo de baixo custo (RQ1).
    """
    from src.config import (
        CONFIDENCE_COL,
        ID_COL,
        LABEL_COL,
        LLM_MODELS,
        METRICS_DIR,
        PHASE1_REPORT_FILE,
        PHASE1_RESULTS_FILE,
        PHASE2_REPORT_FILE,
        PHASE2_SEEDS_FILE,
        PHASE2_VAL_PREDICTIONS_FILE,
        PHASE3_RESULTS_FILE,
        PHASE5_ERROR_ANALYSIS_FILE,
        PHASE5_ERROR_SUMMARY_FILE,
        PHASE5_EXPLAINABILITY_FILE,
        PHASE5_PAIRWISE_STATS_FILE,
        PHASE5_REPORT_FILE,
        PHASE5_SUBGROUPS_FILE,
        PHASE5_TEST_PREDICTIONS_FILE,
        PHASE5_TEST_RESULTS_FILE,
        PHASE5_TEST_SEEDS_FILE,
        REFERENCE_BASELINES,
        SEED,
        SOURCE_COL,
        TEXT_COL,
        TRANSFORMER_SEEDS,
        ensure_directories,
    )
    from src.data import load_splits
    from src.features import build_classifier, build_vectorizer, continuous_scores
    from src.llm import evaluate_run as evaluate_llm_run, has_credentials, run_llm, select_few_shot_examples
    from src.train_encoder import extract_frozen_embeddings, fit_and_eval_setfit_single

    ensure_directories()
    splits = load_splits(include_test=True)
    df_train, df_val, df_test = splits["train"], splits["val"], splits["test"]

    texts_train = df_train[TEXT_COL].astype(str).tolist()
    y_train = df_train[LABEL_COL].to_numpy(dtype=int)
    texts_test = df_test[TEXT_COL].astype(str).tolist()
    y_test = df_test[LABEL_COL].to_numpy(dtype=int)
    test_ids = df_test[ID_COL].astype(str).to_numpy()
    sources_test = df_test[SOURCE_COL].astype(str).to_numpy()
    conf_test = df_test[CONFIDENCE_COL].astype(str).to_numpy()

    p1_report = json.loads(PHASE1_REPORT_FILE.read_text(encoding="utf-8"))
    p2_report = json.loads(PHASE2_REPORT_FILE.read_text(encoding="utf-8"))
    p2_seeds_df = pd.read_csv(PHASE2_SEEDS_FILE)

    def p2_seed_row(model_key: str, seed: int = SEED) -> pd.Series:
        """Linha da Fase 2 de `model_key` na `seed` (val, época, tempo de treino)."""
        return p2_seeds_df[(p2_seeds_df["model_key"] == model_key) & (p2_seeds_df["seed"] == seed)].iloc[0]

    phase5_cache_path = METRICS_DIR / "phase5_runs_cache.json"
    phase5_cache: dict[str, Any] = (
        json.loads(phase5_cache_path.read_text(encoding="utf-8")) if phase5_cache_path.exists() else {}
    )

    def save_p5_cache() -> None:
        phase5_cache_path.write_text(json.dumps(phase5_cache, indent=2, ensure_ascii=False), encoding="utf-8")

    def subgroup_metrics_dict(y_pred_arr: np.ndarray) -> dict[str, float]:
        out_sub: dict[str, float] = {}
        for s_val, s_key in (("twitter", "twitter"), ("olid-br", "olid")):
            m = sources_test == s_val
            out_sub[f"f1_macro_{s_key}"] = compute_metrics(y_test[m], y_pred_arr[m])["f1_macro"] if m.any() else float("nan")
        for c_val, c_key in (("unanimous", "unanimous"), ("majority", "majority")):
            m = conf_test == c_val
            out_sub[f"f1_macro_{c_key}"] = compute_metrics(y_test[m], y_pred_arr[m])["f1_macro"] if m.any() else float("nan")
        return out_sub

    results_rows: list[dict[str, Any]] = []
    seed_run_rows: list[dict[str, Any]] = []
    pred_frames: list[pd.DataFrame] = []
    subgroup_rows: list[dict[str, Any]] = []

    def register_model_result(
        family: str,
        model_key: str,
        model_name: str,
        y_pred_arr: np.ndarray,
        y_score_arr: np.ndarray | None,
        score_kind: str,
        val_f1: float,
        train_time_s: float,
        latency_ms_per_1k: float,
        cost_usd_per_1k: float = 0.0,
        f1_std_seeds: float | None = None,
        notes: str = "",
        model_type: str = "individual",
        n_inference_passes: int = 1,
        valid_mask: np.ndarray | None = None,
    ) -> None:
        """
        `y_pred_arr` é a predição usada nas métricas. Para os LLMs, as respostas inválidas
        (`valid_mask == False`) entram nela como erro (cenário conservador), mas ficam sem rótulo
        (`y_pred` vazio) no arquivo de predições.
        """
        m = compute_metrics(y_test, y_pred_arr, y_score_arr)
        ci = bootstrap_f1_macro_ci(y_test, y_pred_arr, random_state=SEED)
        sub = subgroup_metrics_dict(y_pred_arr)
        valid_arr = np.ones(len(y_test), dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
        f1_valid_only = (
            compute_metrics(y_test[valid_arr], y_pred_arr[valid_arr])["f1_macro"] if valid_arr.any() else float("nan")
        )
        results_rows.append(
            {
                "family": family,
                "model_type": model_type,
                "model_key": model_key,
                "model": model_name,
                "n_inference_passes": n_inference_passes,
                "n_invalid": int((~valid_arr).sum()),
                "f1_macro_valid_only": f1_valid_only,
                "val_f1_macro": val_f1,
                "f1_macro": m["f1_macro"],
                "f1_macro_std_seeds": f1_std_seeds,
                "f1_macro_ci_low": ci["ci_low"],
                "f1_macro_ci_high": ci["ci_high"],
                "precision_pos": m["precision_pos"],
                "recall_pos": m["recall_pos"],
                "f1_pos": m["f1_pos"],
                "pr_auc": m["pr_auc"],
                "roc_auc": m["roc_auc"],
                **sub,
                "train_time_s": train_time_s,
                "latency_ms_per_1k": latency_ms_per_1k,
                "cost_usd_per_1k": cost_usd_per_1k,
                "notes": notes,
            }
        )
        pred_frames.append(
            pd.DataFrame(
                {
                    "family": family,
                    "model_type": model_type,
                    "model_key": model_key,
                    "model": model_name,
                    ID_COL: test_ids,
                    "y_true": y_test,
                    # Sem rótulo inventado para respostas inválidas: `y_pred` fica vazio
                    "y_pred": pd.Series(y_pred_arr, dtype="Int64").mask(~valid_arr).to_numpy(),
                    "y_pred_scored": y_pred_arr,
                    "valid": valid_arr,
                    "y_score": np.full(len(y_test), np.nan) if y_score_arr is None else y_score_arr,
                    "score_kind": score_kind,
                }
            )
        )
        for col_name, grp_arr in (("source", sources_test), ("confidence_label", conf_test)):
            gdf = metrics_by_group(y_test, y_pred_arr, y_score_arr, grp_arr)
            for _, grow in gdf.iterrows():
                subgroup_rows.append(
                    {
                        "family": family,
                        "model_key": model_key,
                        "model": model_name,
                        "dimension": col_name,
                        **grow.to_dict(),
                    }
                )

    # -------------------------------------------------------------------------
    # 5.1 Família A — Modelos Clássicos
    # -------------------------------------------------------------------------
    # Hiperparâmetros e F1 de validação lidos da Fase 1 (configuração escolhida na validação fixa),
    # nunca digitados à mão: assim o teste avalia exatamente o que a Fase 1 selecionou.
    p1_results = pd.read_csv(PHASE1_RESULTS_FILE)

    def p1_spec(clf_name: str, rep_name: str) -> tuple[dict[str, Any], float, str]:
        row = p1_results[(p1_results["classifier"] == clf_name) & (p1_results["representation"] == rep_name)].iloc[0]
        return json.loads(row["params"]), float(row["val_f1_macro"]), str(row["model"])

    classic_specs = []
    for mkey, clf_name, rep_name, note in (
        ("nbsvm_tfidf_char", "nbsvm", "tfidf_char", "Melhor modelo clássico (Fase 1: líder na validação, na CV 5x3 e na CV aninhada)"),
        ("logreg_tfidf_word_char", "logreg", "tfidf_word_char", "Referência linear interpretável (palavras + caracteres)"),
    ):
        params, val_f1, label = p1_spec(clf_name, rep_name)
        classic_specs.append((mkey, clf_name, rep_name, params, label, val_f1, f"{note}; {json.dumps(params)}"))
    for mkey, clf_name, rep_name, params, label, val_f1, note in classic_specs:
        if verbose:
            print(f"[Fase 5 · Família A] Avaliando {label} no teste (180)...")
        vec = build_vectorizer(rep_name)
        clf = build_classifier(clf_name, rep_name, params, random_state=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            t0 = time.perf_counter()
            X_tr = vec.fit_transform(texts_train).tocsr().astype(np.float64)
            clf.fit(X_tr, y_train)
            tr_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            X_te = vec.transform(texts_test).tocsr().astype(np.float64)
            y_pred_te = np.asarray(clf.predict(X_te), dtype=int)
            y_score_te, s_kind = continuous_scores(clf, X_te)
            lat_ms = (time.perf_counter() - t0) / len(y_test) * 1e6

        register_model_result(
            family="A",
            model_key=mkey,
            model_name=label,
            y_pred_arr=y_pred_te,
            y_score_arr=y_score_te,
            score_kind=s_kind,
            val_f1=val_f1,
            train_time_s=tr_s,
            latency_ms_per_1k=lat_ms,
            cost_usd_per_1k=0.0,
            notes=note,
        )

    # -------------------------------------------------------------------------
    # 5.2 Família B — Embeddings Congelados + Regressão Logística e SetFit
    # -------------------------------------------------------------------------
    if verbose:
        print("[Fase 5 · Família B] Avaliando multilingual-E5 + Regressão Logística no teste (180)...")
    X_tr_e5, tr_emb_s = extract_frozen_embeddings("e5_base", texts_train, ids=df_train[ID_COL].astype(str).tolist())
    X_te_e5, te_emb_s = extract_frozen_embeddings("e5_base", texts_test, ids=test_ids.tolist())
    e5_c = float(p2_report["best_family_b"]["params"]["C"])
    clf_e5 = LogisticRegression(C=e5_c, max_iter=5000, random_state=SEED)
    t0 = time.perf_counter()
    clf_e5.fit(X_tr_e5, y_train)
    fit_e5_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    y_pred_e5 = clf_e5.predict(X_te_e5).astype(int)
    y_prob_e5 = clf_e5.predict_proba(X_te_e5)[:, 1]
    pred_e5_s = time.perf_counter() - t0

    register_model_result(
        family="B",
        model_key="e5_base",
        model_name="multilingual-E5 + Regressão Logística",
        y_pred_arr=y_pred_e5,
        y_score_arr=y_prob_e5,
        score_kind="proba",
        val_f1=float(p2_seed_row("e5_base")["val_f1_macro"]),
        train_time_s=float(p2_report["best_family_b"]["train_time_s_mean"]),
        latency_ms_per_1k=(te_emb_s + pred_e5_s) / len(y_test) * 1e6,
        cost_usd_per_1k=0.0,
        notes=f"Melhor modelo da Família B (embeddings congelados + LR C={e5_c:g})",
    )

    if verbose:
        print("[Fase 5 · Família B] Avaliando SetFit (multilingual-E5) no teste (180)...")
    sf_params = json.loads(p2_seed_row("setfit_e5")["params"])
    if "setfit_test_seed42" not in phase5_cache:
        sf_out = fit_and_eval_setfit_single(
            texts_train, y_train, texts_test, y_test,
            num_iterations=int(sf_params["num_iterations"]), head_C=float(sf_params["C"]), seed=SEED,
        )
        phase5_cache["setfit_test_seed42"] = {
            "y_pred": sf_out["y_pred"].tolist(),
            "y_prob": sf_out["y_prob"].tolist(),
            "train_time_s": sf_out["train_time_s"],
            "latency_ms_per_1k": sf_out["latency_ms_per_1k"],
        }
        save_p5_cache()
    sf_cached = phase5_cache["setfit_test_seed42"]
    register_model_result(
        family="B",
        model_key="setfit_e5",
        model_name="SetFit (multilingual-E5)",
        y_pred_arr=np.asarray(sf_cached["y_pred"], dtype=int),
        y_score_arr=np.asarray(sf_cached["y_prob"], dtype=float),
        score_kind="proba",
        # mesma seed avaliada no teste (42); a média ± desvio das 3 seeds na validação é 0,729 ± 0,021
        val_f1=float(p2_seed_row("setfit_e5")["val_f1_macro"]),
        train_time_s=float(sf_cached["train_time_s"]),
        latency_ms_per_1k=float(sf_cached["latency_ms_per_1k"]),
        cost_usd_per_1k=0.0,
        notes=f"SetFit (num_iterations={sf_params['num_iterations']}, C={sf_params['C']:g}, seed=42)",
    )

    # -------------------------------------------------------------------------
    # 5.3 Família C — Encoders Fine-Tunados
    # -------------------------------------------------------------------------
    # 1. Campeão da Família C: BERTimbau Large nas 3 seeds (42, 100, 2024)
    bl_probs_seeds: list[np.ndarray] = []
    bl_f1_seeds: list[float] = []
    bl_lat_seeds: list[float] = []

    for seed in TRANSFORMER_SEEDS:
        cache_key = f"encoder_test__bertimbau_large__seed_{seed}"
        row_s2 = p2_seeds_df[
            (p2_seeds_df["model_key"] == "bertimbau_large") & (p2_seeds_df["seed"] == seed)
        ].iloc[0]
        target_epoch = int(row_s2["best_epoch"])

        if cache_key not in phase5_cache:
            out_enc = _ensure_encoder_checkpoint_and_predict_test(
                model_key="bertimbau_large",
                learning_rate=float(json.loads(row_s2["params"])["learning_rate"]),
                seed=int(seed),
                target_best_epoch=target_epoch,
                df_train=df_train,
                df_val=df_val,
                df_test=df_test,
                verbose=verbose,
            )
            phase5_cache[cache_key] = {
                "y_pred": out_enc["y_pred"].tolist(),
                "y_prob": out_enc["y_prob"].tolist(),
                "infer_s": float(out_enc["infer_s"]),
            }
            save_p5_cache()

        c_enc = phase5_cache[cache_key]
        y_p = np.asarray(c_enc["y_pred"], dtype=int)
        y_pr = np.asarray(c_enc["y_prob"], dtype=float)
        lat_s = float(c_enc["infer_s"]) / len(y_test) * 1e6
        m_seed = compute_metrics(y_test, y_p, y_pr)
        sub_seed = subgroup_metrics_dict(y_p)

        bl_probs_seeds.append(y_pr)
        bl_f1_seeds.append(m_seed["f1_macro"])
        bl_lat_seeds.append(lat_s)

        seed_run_rows.append(
            {
                "family": "C",
                "model_key": "bertimbau_large",
                "model": "BERTimbau Large",
                "seed": int(seed),
                "best_epoch": target_epoch,
                "val_f1_macro": float(row_s2["val_f1_macro"]),
                **m_seed,
                **sub_seed,
                "latency_ms_per_1k": lat_s,
            }
        )

    bl_f1_mean_3seeds = float(np.mean(bl_f1_seeds))
    bl_f1_std_3seeds = float(np.std(bl_f1_seeds, ddof=1))
    seed_pos = {int(s): i for i, s in enumerate(TRANSFORMER_SEEDS)}
    bl_rows_p2 = {int(s): p2_seed_row("bertimbau_large", int(s)) for s in TRANSFORMER_SEEDS}

    # (a) Modelo INDIVIDUAL: BERTimbau Large na seed 42, a mesma seed dos demais encoders. É esta
    #     linha que entra no ranking e nos testes, para que a comparação seja entre iguais.
    i42 = seed_pos[SEED]
    register_model_result(
        family="C",
        model_key="bertimbau_large",
        model_name="BERTimbau Large",
        y_pred_arr=(bl_probs_seeds[i42] >= 0.5).astype(int),
        y_score_arr=bl_probs_seeds[i42],
        score_kind="proba",
        val_f1=float(bl_rows_p2[SEED]["val_f1_macro"]),
        train_time_s=float(bl_rows_p2[SEED]["train_time_s"]),
        latency_ms_per_1k=float(bl_lat_seeds[i42]),
        cost_usd_per_1k=0.0,
        f1_std_seeds=bl_f1_std_3seeds,
        notes=(
            f"Líder da Família C na validação (lr=2e-5, seed=42). Nas 3 seeds o F1-macro de teste é "
            f"{bl_f1_mean_3seeds:.3f} ± {bl_f1_std_3seeds:.3f}"
        ),
    )

    # (b) ENSEMBLE das 3 seeds (média de probabilidades). Fica fora do ranking de modelos
    #     individuais: custa 3 treinos e 3 inferências por texto, e os outros modelos não tiveram
    #     ensemble. Treino e latência são a SOMA das 3 execuções.
    bl_prob_mean = np.mean(np.vstack(bl_probs_seeds), axis=0)
    bl_pred_mean = (bl_prob_mean >= 0.5).astype(int)
    val_p2 = pd.read_csv(PHASE2_VAL_PREDICTIONS_FILE, dtype={ID_COL: str})
    val_p2 = val_p2[val_p2["model_key"] == "bertimbau_large"]
    val_ids = df_val[ID_COL].astype(str).to_numpy()
    val_prob_ens = np.mean(
        [val_p2[val_p2["seed"] == s].set_index(ID_COL).loc[val_ids, "y_prob"].to_numpy(dtype=float) for s in TRANSFORMER_SEEDS],
        axis=0,
    )
    val_f1_ens = compute_metrics(df_val[LABEL_COL].to_numpy(dtype=int), (val_prob_ens >= 0.5).astype(int))["f1_macro"]
    register_model_result(
        family="C",
        model_key="bertimbau_large_ens3",
        model_name="Ensemble BERTimbau Large (3 seeds)",
        y_pred_arr=bl_pred_mean,
        y_score_arr=bl_prob_mean,
        score_kind="proba",
        val_f1=float(val_f1_ens),
        train_time_s=float(sum(float(r["train_time_s"]) for r in bl_rows_p2.values())),
        latency_ms_per_1k=float(np.sum(bl_lat_seeds)),
        cost_usd_per_1k=0.0,
        notes="Média de probabilidades das seeds 42, 100 e 2024; treino e latência somam as 3 execuções",
        model_type="ensemble",
        n_inference_passes=len(TRANSFORMER_SEEDS),
    )

    # 2. Encoders adicionais da Família C para contraste (BERTimbau Base e BERTabaporu, seed 42)
    for mkey, mlabel, note in (
        ("bertimbau_base", "BERTimbau Base", "Encoder 110M de referência"),
        ("bertabaporu", "BERTabaporu", "Encoder pré-treinado em Twitter PT-BR — hipótese RQ1"),
    ):
        cache_key = f"encoder_test__{mkey}__seed_{SEED}"
        row_s2 = p2_seed_row(mkey)
        lr_val = float(json.loads(row_s2["params"])["learning_rate"])  # escolhido na validação (Fase 2)
        note = f"{note} (lr={lr_val:g}, seed={SEED})"
        val_f1_mean, tr_time_mean = float(row_s2["val_f1_macro"]), float(row_s2["train_time_s"])
        target_epoch = int(row_s2["best_epoch"])
        if cache_key not in phase5_cache:
            out_enc = _ensure_encoder_checkpoint_and_predict_test(
                model_key=mkey,
                learning_rate=lr_val,
                seed=SEED,
                target_best_epoch=target_epoch,
                df_train=df_train,
                df_val=df_val,
                df_test=df_test,
                verbose=verbose,
            )
            phase5_cache[cache_key] = {
                "y_pred": out_enc["y_pred"].tolist(),
                "y_prob": out_enc["y_prob"].tolist(),
                "infer_s": float(out_enc["infer_s"]),
            }
            save_p5_cache()
        c_enc = phase5_cache[cache_key]
        register_model_result(
            family="C",
            model_key=mkey,
            model_name=mlabel,
            y_pred_arr=np.asarray(c_enc["y_pred"], dtype=int),
            y_score_arr=np.asarray(c_enc["y_prob"], dtype=float),
            score_kind="proba",
            val_f1=val_f1_mean,
            train_time_s=tr_time_mean,
            latency_ms_per_1k=float(c_enc["infer_s"]) / len(y_test) * 1e6,
            cost_usd_per_1k=0.0,
            notes=note,
        )

    # -------------------------------------------------------------------------
    # 5.4 Família D — LLMs no Conjunto de Teste (Avaliação Única, allow_test=True)
    # -------------------------------------------------------------------------
    examples = select_few_shot_examples(df_train)
    llm_test_specs = [
        ("sabia", "few_shot", "Melhor modelo da Família D na validação (8 exemplos fixos por classe x fonte)"),
        ("gpt", "zero_shot", "Melhor configuração OpenAI na validação (zero-shot)"),
    ]
    p3_results = pd.read_csv(PHASE3_RESULTS_FILE).set_index(["model_key", "setting"])
    llm_test_specs = [(k, st, float(p3_results.loc[(k, st), "f1_macro"]), note) for k, st, note in llm_test_specs]
    for llm_key, setting, val_f1, note in llm_test_specs:
        if not has_credentials(llm_key):
            continue
        df_run = run_llm(
            model_key=llm_key,
            setting=setting,
            df=df_test,
            split_name="test",
            examples=examples if setting == "few_shot" else None,
            allow_test=True,
            verbose=verbose,
        )
        if len(df_run) == len(df_test):
            m_llm, pred_llm = evaluate_llm_run(df_run, df_test)
            full_key = f"{llm_key}_{setting}"
            full_label = f"{LLM_MODELS[llm_key]['label']} · {setting}"
            register_model_result(
                family="D",
                model_key=full_key,
                model_name=full_label,
                y_pred_arr=pred_llm["y_pred_scored"].to_numpy(dtype=int),
                y_score_arr=None,
                score_kind="label",
                val_f1=val_f1,
                train_time_s=0.0,
                latency_ms_per_1k=float(m_llm["latency_ms_per_1k"]),
                cost_usd_per_1k=float(m_llm["cost_usd_per_1k"]),
                notes=(
                    f"{note}. Inválidas no teste: {m_llm['n_invalid']} (contam como erro no F1-macro; "
                    f"só nas válidas: {m_llm['f1_macro_valid_only']:.3f}). Temperatura não enviada"
                ),
                valid_mask=pred_llm["valid"].to_numpy(dtype=bool),
            )

    # -------------------------------------------------------------------------
    # 5.5 Referência de Atalho pela Fonte (`source`: Twitter -> 1, OLID-BR -> 0)
    # -------------------------------------------------------------------------
    y_pred_source_shortcut = (sources_test == "twitter").astype(int)
    register_model_result(
        family="Ref",
        model_key="source_shortcut",
        model_name="Atalho de Fonte (Twitter → 1, OLID-BR → 0)",
        y_pred_arr=y_pred_source_shortcut,
        y_score_arr=y_pred_source_shortcut.astype(float),
        score_kind="rule",
        val_f1=compute_metrics(df_val[LABEL_COL].to_numpy(dtype=int), (df_val[SOURCE_COL].astype(str).to_numpy() == "twitter").astype(int))["f1_macro"],
        train_time_s=0.0,
        latency_ms_per_1k=1.0,
        cost_usd_per_1k=0.0,
        notes="Baseline espúrio que prevê misoginia apenas pela origem do texto",
        model_type="reference",
    )

    # -------------------------------------------------------------------------
    # 5.6 Consolidação do Ranking no Teste e Testes Estatísticos Pareados + Holm
    # -------------------------------------------------------------------------
    results_df = pd.DataFrame(results_rows)
    # Ranking só entre modelos INDIVIDUAIS (um treino, uma inferência por texto). O ensemble e a
    # referência de atalho aparecem depois, sem posição no ranking.
    is_indiv = results_df["model_type"] == "individual"
    real_df = results_df[is_indiv].sort_values("f1_macro", ascending=False).reset_index(drop=True)
    real_df.insert(0, "rank_test", np.arange(1, len(real_df) + 1))
    others_df = results_df[~is_indiv].copy()
    others_df.insert(0, "rank_test", np.nan)
    results_df = pd.concat([real_df, others_df], ignore_index=True)

    preds_df = pd.concat(pred_frames, ignore_index=True)
    subgroups_df = pd.DataFrame(subgroup_rows)
    seeds_df = pd.DataFrame(seed_run_rows)

    # Comparações pareadas no teste (bootstrap pareado + McNemar, Holm dentro de cada grupo):
    # (a) CONFIRMATÓRIA: todos os pares entre os campeões de família, definidos ANTES do teste
    #     (Fases 1–3, por validação/CV). Como o conjunto de comparações não depende do resultado
    #     no teste, os p-valores corrigidos têm a interpretação usual.
    # (b) EXPLORATÓRIA (post hoc): o líder no teste contra os demais modelos individuais. O líder
    #     é escolhido olhando o próprio teste, o que favorece encontrar diferenças a seu favor e
    #     torna o F1 dele uma estimativa otimista (viés de seleção). Só descritiva.
    # (c) EXPLORATÓRIA: o ensemble das 3 seeds contra o mesmo modelo em uma seed.
    pred_map = {
        mkey: grp.set_index(ID_COL).loc[test_ids, "y_pred_scored"].to_numpy(dtype=int)
        for mkey, grp in preds_df.groupby("model_key", sort=False)
    }
    name_map = dict(zip(results_df["model_key"], results_df["model"]))
    fam_map = dict(zip(results_df["model_key"], results_df["family"]))
    f1_map = dict(zip(results_df["model_key"], results_df["f1_macro"]))

    family_champions = {f: k for f, k in FAMILY_CHAMPIONS.items() if k in pred_map}
    leader_key = str(real_df.iloc[0]["model_key"])

    def pair_row(group: str, analysis: str, a_key: str, b_key: str) -> dict[str, Any]:
        boot = paired_bootstrap_f1_macro(y_test, pred_map[a_key], pred_map[b_key], random_state=SEED)
        mcn = mcnemar_test(y_test, pred_map[a_key], pred_map[b_key])
        return {
            "comparison_group": group,
            "analysis": analysis,
            "model_a_key": a_key,
            "model_a": name_map[a_key],
            "family_a": fam_map[a_key],
            "model_b_key": b_key,
            "model_b": name_map[b_key],
            "family_b": fam_map[b_key],
            "f1_a": float(f1_map[a_key]),
            "f1_b": float(f1_map[b_key]),
            "diff_f1_macro": boot["diff"],
            "ci_low": boot["ci_low"],
            "ci_high": boot["ci_high"],
            "p_bootstrap": boot["p_value"],
            "mcnemar_a_right_b_wrong": mcn["n_a_right_b_wrong"],
            "mcnemar_a_wrong_b_right": mcn["n_a_wrong_b_right"],
            "mcnemar_chi2_cc": mcn["chi2_cc"],
            "p_mcnemar": float(mcn["p_value"]),
        }

    pairwise_rows: list[dict[str, Any]] = []
    champ_keys = sorted(family_champions.values(), key=lambda k: -f1_map[k])
    for i, a_key in enumerate(champ_keys):
        for b_key in champ_keys[i + 1:]:
            pairwise_rows.append(pair_row("family_champions", "confirmatória (pré-especificada)", a_key, b_key))
    for b_key in real_df["model_key"].iloc[1:]:
        pairwise_rows.append(pair_row("test_leader_vs_all", "exploratória (líder escolhido no teste)", leader_key, str(b_key)))
    if "bertimbau_large_ens3" in pred_map:
        pairwise_rows.append(
            pair_row("ensemble_vs_single_seed", "exploratória", "bertimbau_large_ens3", "bertimbau_large")
        )

    pairwise_df = pd.DataFrame(pairwise_rows)
    if not pairwise_df.empty:
        for col in ("p_bootstrap", "p_mcnemar"):
            pairwise_df[f"{col}_holm"] = pairwise_df.groupby("comparison_group")[col].transform(
                lambda s: pd.Series(holm_correction(s.to_numpy()), index=s.index)
            )
        # Significativo só quando os dois testes concordam após Holm (critério conservador)
        pairwise_df["significant_005_holm"] = (pairwise_df["p_bootstrap_holm"] < 0.05) & (
            pairwise_df["p_mcnemar_holm"] < 0.05
        )

    # -------------------------------------------------------------------------
    # 5.7 Análise Qualitativa e Quantitativa de Erros (RQ2)
    # -------------------------------------------------------------------------
    # Modelos analisados: os campeões das Famílias C e D (definidos antes do teste) e o líder no
    # teste entre os modelos individuais, se for outro. O ensemble não entra (não é um modelo único).
    top3_keys: list[str] = []
    for k in [family_champions.get("C"), family_champions.get("D"), leader_key]:
        if k and k not in top3_keys:
            top3_keys.append(k)

    error_rows: list[dict[str, Any]] = []
    for mkey in top3_keys:
        y_p = pred_map[mkey]
        sub_p = preds_df[preds_df["model_key"] == mkey].set_index(ID_COL).loc[test_ids]
        y_sc = sub_p["y_score"].to_numpy(dtype=float)
        v_p = sub_p["valid"].to_numpy(dtype=bool)
        for idx_i, (sid, txt, yt, yp, sc, src, cnf, ok) in enumerate(
            zip(test_ids, texts_test, y_test, y_p, y_sc, sources_test, conf_test, v_p)
        ):
            if ok and int(yt) == int(yp):
                continue
            if ok:
                cat_info = classify_error_instance(txt, int(yt), int(yp))
            else:
                # Resposta sem rótulo (LLM): não é FN nem FP, é ausência de predição
                cat_info = {
                    "error_type": "Resposta inválida (sem rótulo)",
                    "dissertation_category": "Resposta inválida (sem rótulo)",
                    "linguistic_style": classify_error_instance(txt, 1, 0)["linguistic_style"],
                }
                yp = None
            error_rows.append(
                {
                    "family": fam_map[mkey],
                    "model_key": mkey,
                    "model": name_map[mkey],
                    "id": str(sid),
                    "source": str(src),
                    "confidence_label": str(cnf),
                    "y_true": int(yt),
                    "y_pred": None if yp is None else int(yp),
                    "y_score": None if np.isnan(sc) else round(float(sc), 4),
                    **cat_info,
                    "text": str(txt),
                }
            )

    errors_df = pd.DataFrame(error_rows)
    error_summary_df = (
        errors_df.groupby(
            ["model", "error_type", "dissertation_category", "linguistic_style"], as_index=False
        )
        .agg(n_errors=("id", "count"))
        .sort_values(["model", "error_type", "n_errors"], ascending=[True, True, False])
        .reset_index(drop=True)
    )

    # Explicabilidade dos termos mais influentes
    explain_df = extract_explainability_terms(df_train, top_k=20)

    # Figuras da Fase 5
    figures_map = generate_phase5_figures(results_df, subgroups_df, preds_df, df_test)

    # Salva todos os arquivos CSV e JSON
    results_df.to_csv(PHASE5_TEST_RESULTS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    seeds_df.to_csv(PHASE5_TEST_SEEDS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    subgroups_df.to_csv(PHASE5_SUBGROUPS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    pairwise_df.to_csv(PHASE5_PAIRWISE_STATS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    errors_df.to_csv(PHASE5_ERROR_ANALYSIS_FILE, index=False, encoding="utf-8")
    error_summary_df.to_csv(PHASE5_ERROR_SUMMARY_FILE, index=False, encoding="utf-8")
    explain_df.to_csv(PHASE5_EXPLAINABILITY_FILE, index=False, encoding="utf-8", float_format="%.6f")
    preds_df.to_csv(PHASE5_TEST_PREDICTIONS_FILE, index=False, encoding="utf-8", float_format="%.6f")

    # -------------------------------------------------------------------------
    # 5.8 Escolha do modelo — separando o que foi decidido ANTES do teste do que veio dele
    # -------------------------------------------------------------------------
    def model_card(r: pd.Series) -> dict[str, Any]:
        return {
            "family": str(r["family"]),
            "model_type": str(r["model_type"]),
            "model_key": str(r["model_key"]),
            "model": str(r["model"]),
            "val_f1_macro": round(float(r["val_f1_macro"]), 4),
            "test_f1_macro": round(float(r["f1_macro"]), 4),
            "test_f1_macro_ci95": [round(float(r["f1_macro_ci_low"]), 4), round(float(r["f1_macro_ci_high"]), 4)],
            "test_roc_auc": None if pd.isna(r["roc_auc"]) else round(float(r["roc_auc"]), 4),
            "train_time_s": round(float(r["train_time_s"]), 2),
            "latency_ms_per_1k": round(float(r["latency_ms_per_1k"]), 1),
            "n_inference_passes": int(r["n_inference_passes"]),
            "cost_usd_per_1k": round(float(r["cost_usd_per_1k"]), 4),
        }

    by_key = real_df.set_index("model_key", drop=False)
    # (1) Escolha a priori: entre os campeões de família, o de maior F1-macro na validação.
    #     Usa só informação anterior ao teste; o F1 de teste dele é uma estimativa sem viés de seleção.
    champ_rows = by_key.loc[list(family_champions.values())]
    a_priori = champ_rows.sort_values("val_f1_macro", ascending=False).iloc[0]
    # (2) Líder no teste entre os individuais: descritivo. O F1 dele é otimista (foi escolhido
    #     por ser o maior entre 9 estimativas ruidosas de n = 180).
    best_overall = real_df.iloc[0]
    post_hoc = pairwise_df[pairwise_df["comparison_group"] == "test_leader_vs_all"]
    indistinguishable = [best_overall["model_key"]] + post_hoc.loc[~post_hoc["significant_005_holm"], "model_b_key"].tolist()
    top_tier = real_df[real_df["model_key"].isin(indistinguishable)]
    # (3) Baixo custo: sem custo de API e latência < 6 s por 1.000 textos (pode coincidir com o líder)
    best_low_cost = real_df[(real_df["cost_usd_per_1k"] == 0.0) & (real_df["latency_ms_per_1k"] < 6000.0)].iloc[0]
    best_cpu_instant = real_df[real_df["family"] == "A"].iloc[0]
    ens = results_df[results_df["model_type"] == "ensemble"]

    report = {
        "phase": "Fase 5 — Avaliação Final no Conjunto de Teste e Escolha do Modelo",
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "protocol": {
            "test_size": int(len(df_test)),
            "test_used_once": True,
            "phase4_executed": False,
            "bootstrap_resamples": 10000,
            "multiple_testing_correction": "Holm (1979), dentro de cada grupo de comparações",
            "ranking": "só modelos individuais (1 treino, 1 inferência por texto); ensemble e atalho de fonte ficam fora",
            "family_champions_pre_specified": family_champions,
            "confirmatory_tests": "todos os pares entre os campeões de família (definidos por validação/CV, antes do teste)",
            "exploratory_tests": "líder no teste vs. demais (post hoc) e ensemble vs. seed única",
            "significance_rule": "bootstrap pareado E McNemar significativos após Holm",
            "llm_invalid_responses": "sem rótulo nas predições; contam como erro no F1-macro (ver f1_macro_valid_only)",
            "llm_temperature": "não enviada (os dois provedores recusaram o parâmetro); 1 execução por configuração",
        },
        "model_selection": {
            "a_priori_validation_choice": {
                **model_card(a_priori),
                "rule": "maior F1-macro na validação entre os campeões de família; nenhuma informação do teste",
                "test_estimate_unbiased_by_selection": True,
            },
            "test_leader_individual": {
                **model_card(best_overall),
                "selected_on_test": True,
                "note": (
                    "escolhido por ser o maior F1-macro no próprio teste: o valor é uma estimativa otimista "
                    "(viés de seleção) e não deve ser lido como desempenho esperado em dados novos"
                ),
            },
            "top_tier_indistinguishable_from_test_leader": [model_card(r) for _, r in top_tier.iterrows()],
        },
        "selected_models_for_own_corpus": {
            "best_overall_model": {**model_card(best_overall), "selected_on_test": True},
            "best_low_cost_model": {**model_card(best_low_cost), "selected_on_test": True},
            "best_ultra_light_cpu_model": {**model_card(best_cpu_instant), "selected_on_test": False},
        },
        "ensemble_supplementary": [model_card(r) for _, r in ens.iterrows()],
        "reference_baselines_dissertation": REFERENCE_BASELINES,
        "test_ranking": [
            {
                "rank_test": None if pd.isna(r["rank_test"]) else int(r["rank_test"]),
                "model_type": str(r["model_type"]),
                "family": str(r["family"]),
                "model": str(r["model"]),
                "val_f1_macro": round(float(r["val_f1_macro"]), 4),
                "test_f1_macro": round(float(r["f1_macro"]), 4),
                "test_f1_macro_ci95": [
                    round(float(r["f1_macro_ci_low"]), 4),
                    round(float(r["f1_macro_ci_high"]), 4),
                ],
                "n_invalid": int(r["n_invalid"]),
                "test_f1_macro_valid_only": round(float(r["f1_macro_valid_only"]), 4),
                "test_f1_twitter": round(float(r["f1_macro_twitter"]), 4),
                "test_f1_olid": round(float(r["f1_macro_olid"]), 4),
                "test_f1_unanimous": round(float(r["f1_macro_unanimous"]), 4),
                "test_f1_majority": round(float(r["f1_macro_majority"]), 4),
                "train_time_s": round(float(r["train_time_s"]), 2),
                "latency_ms_per_1k": round(float(r["latency_ms_per_1k"]), 1),
                "n_inference_passes": int(r["n_inference_passes"]),
                "cost_usd_per_1k": round(float(r["cost_usd_per_1k"]), 4),
            }
            for _, r in results_df.iterrows()
        ],
        "figures": figures_map,
    }
    PHASE5_REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "results": results_df,
        "seeds": seeds_df,
        "subgroups": subgroups_df,
        "pairwise": pairwise_df,
        "errors": errors_df,
        "error_summary": error_summary_df,
        "explainability": explain_df,
        "predictions": preds_df,
        "report": report,
    }


if __name__ == "__main__":
    out5 = run_phase5_pipeline(verbose=True)
    print("\n=== TABELA FINAL NO CONJUNTO DE TESTE (n = 180) ===")
    cols = [
        "rank_test",
        "family",
        "model",
        "val_f1_macro",
        "f1_macro",
        "f1_macro_ci_low",
        "f1_macro_ci_high",
        "precision_pos",
        "recall_pos",
        "roc_auc",
        "f1_macro_twitter",
        "f1_macro_olid",
        "f1_macro_unanimous",
        "f1_macro_majority",
        "latency_ms_per_1k",
        "cost_usd_per_1k",
    ]
    print(out5["results"][cols].round(4).to_string(index=False))
