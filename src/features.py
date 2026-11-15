"""
Módulo de representações e modelos clássicos (Fase 1 — Família A) do projeto MISO-BR:
- Representações: BoW, TF-IDF de palavras, TF-IDF de caracteres (3-5) e palavras + caracteres
- NB-SVM (Wang & Manning, 2012) como estimador compatível com o scikit-learn
- Fábrica dos 7 classificadores e das 26 combinações da grade
- Protocolo da Fase 1: hiperparâmetros escolhidos na validação fixa (572 -> 144) e
  validação cruzada estratificada 5 x 3 sobre o treino original (716), com os folds da Fase 0

O conjunto de teste não é lido em nenhum ponto deste módulo.
"""

from __future__ import annotations

import itertools
import json
import platform
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from src.config import (
    CLASSIC_CHAR_ANALYZER,
    CLASSIC_CHAR_NGRAM_RANGE,
    CLASSIC_CLASSIFIERS,
    CLASSIC_EXCLUDED_COMBINATIONS,
    CLASSIC_FIXED_PARAMS,
    CLASSIC_LOWERCASE,
    CLASSIC_MIN_DF,
    CLASSIC_PARAM_GRIDS,
    CLASSIC_REPRESENTATIONS,
    CLASSIC_WORD_NGRAM_RANGE,
    CLASSIFIER_LABELS,
    FIGURES_DIR,
    ID_COL,
    LABEL_COL,
    PHASE1_CV_FOLDS_FILE,
    PHASE1_CV_PREDICTIONS_FILE,
    PHASE1_REPORT_FILE,
    PHASE1_RESULTS_FILE,
    PHASE1_VAL_GRID_FILE,
    PHASE1_VAL_PREDICTIONS_FILE,
    REFERENCE_BASELINES,
    REPRESENTATION_LABELS,
    SEED,
    SOURCE_COL,
    TEXT_COL,
    ensure_directories,
)
from src.evaluate import METRIC_NAMES, compute_metrics, corrected_resampled_ttest, holm_correction

SOURCE_KEYS = {"twitter": "twitter", "olid-br": "olid"}


# =============================================================================
# 1. Representações
# =============================================================================
def build_vectorizer(representation: str):
    """
    Devolve o vetorizador (não ajustado) de uma das 4 representações da grade.

    Todos compartilham `lowercase` e `min_df`; BoW e TF-IDF de palavras usam o mesmo
    vocabulário (uni + bigramas), de modo que só o peso dos termos muda entre eles.
    """
    word_kwargs = dict(
        analyzer="word",
        ngram_range=CLASSIC_WORD_NGRAM_RANGE,
        min_df=CLASSIC_MIN_DF,
        lowercase=CLASSIC_LOWERCASE,
    )
    char_kwargs = dict(
        analyzer=CLASSIC_CHAR_ANALYZER,
        ngram_range=CLASSIC_CHAR_NGRAM_RANGE,
        min_df=CLASSIC_MIN_DF,
        lowercase=CLASSIC_LOWERCASE,
    )
    if representation == "bow":
        return CountVectorizer(dtype=np.float64, **word_kwargs)
    if representation == "tfidf_word":
        return TfidfVectorizer(sublinear_tf=True, **word_kwargs)
    if representation == "tfidf_char":
        return TfidfVectorizer(sublinear_tf=True, **char_kwargs)
    if representation == "tfidf_word_char":
        return FeatureUnion(
            [
                ("word", TfidfVectorizer(sublinear_tf=True, **word_kwargs)),
                ("char", TfidfVectorizer(sublinear_tf=True, **char_kwargs)),
            ]
        )
    raise ValueError(f"Representação desconhecida: {representation!r}")


# =============================================================================
# 2. NB-SVM
# =============================================================================
class NBSVMClassifier(ClassifierMixin, BaseEstimator):
    """
    NB-SVM de Wang & Manning (2012), "Baselines and Bigrams".

    1. Razão de log-contagens do Naive Bayes, estimada só no treino:
       r = log((p / ||p||_1) / (q / ||q||_1)), com p = alpha + soma das features da
       classe positiva e q = alpha + soma das features da classe negativa.
    2. SVM linear (L2, perda hinge quadrática) treinado nas features escaladas x * r.
    3. Interpolação com o NB: w' = (1 - beta) * media(|w|) + beta * w. Com beta = 1 o
       modelo é o SVM puro sobre x * r; valores menores o aproximam do MNB.

    `binarize=True` usa indicadores de presença (BoW binário do artigo original);
    `binarize=False` aplica a mesma razão sobre features não negativas como o TF-IDF.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        C: float = 1.0,
        beta: float = 0.25,
        binarize: bool = False,
        max_iter: int = 20000,
        random_state: int | None = None,
    ):
        self.alpha = alpha
        self.C = C
        self.beta = beta
        self.binarize = binarize
        self.max_iter = max_iter
        self.random_state = random_state

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True
        return tags

    def _prepare(self, X) -> sp.csr_matrix:
        X = sp.csr_matrix(X, dtype=np.float64)
        if self.binarize:
            X = X.copy()
            X.data = (X.data > 0).astype(np.float64)
            X.eliminate_zeros()
        return X

    def fit(self, X, y):
        X, y = check_X_y(X, y, accept_sparse="csr")
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("NBSVMClassifier só aceita classificação binária.")
        X = self._prepare(X)
        if X.nnz and X.data.min() < 0:
            raise ValueError("NBSVMClassifier exige features não negativas.")
        positive = y == self.classes_[1]

        p = self.alpha + np.asarray(X[positive].sum(axis=0)).ravel()
        q = self.alpha + np.asarray(X[~positive].sum(axis=0)).ravel()
        self.log_count_ratio_ = np.log((p / p.sum()) / (q / q.sum()))

        svm = LinearSVC(C=self.C, dual="auto", max_iter=self.max_iter, random_state=self.random_state)
        svm.fit(X.multiply(self.log_count_ratio_).tocsr(), positive.astype(int))
        w = svm.coef_.ravel()
        self.coef_ = (1.0 - self.beta) * np.abs(w).mean() + self.beta * w
        self.intercept_ = float(svm.intercept_[0])
        self.n_iter_ = int(svm.n_iter_)
        self.n_features_in_ = X.shape[1]
        return self

    def decision_function(self, X) -> np.ndarray:
        check_is_fitted(self, "coef_")
        X = self._prepare(check_array(X, accept_sparse="csr"))
        return np.asarray(X @ (self.log_count_ratio_ * self.coef_)).ravel() + self.intercept_

    def predict(self, X) -> np.ndarray:
        return self.classes_[(self.decision_function(X) > 0).astype(int)]


# =============================================================================
# 3. Classificadores e grade
# =============================================================================
def family_a_combinations() -> list[tuple[str, str]]:
    """Lista as 26 combinações (classificador, representação) da grade 7 x 4."""
    return [
        (clf, rep)
        for clf in CLASSIC_CLASSIFIERS
        for rep in CLASSIC_REPRESENTATIONS
        if (clf, rep) not in CLASSIC_EXCLUDED_COMBINATIONS
    ]


def iter_param_grid(classifier: str) -> list[dict[str, Any]]:
    """Enumera as configurações da grade de um classificador, na ordem de desempate."""
    grid = CLASSIC_PARAM_GRIDS[classifier]
    names = list(grid)
    return [dict(zip(names, values)) for values in itertools.product(*(grid[n] for n in names))]


def build_classifier(
    classifier: str,
    representation: str,
    params: dict[str, Any] | None = None,
    random_state: int = SEED,
):
    """Instancia um dos 7 classificadores com os parâmetros fixos + os da grade."""
    kwargs = {**CLASSIC_FIXED_PARAMS[classifier], **(params or {})}
    if classifier == "mnb":
        return MultinomialNB(**kwargs)
    if classifier == "bnb":
        return BernoulliNB(binarize=0.0, **kwargs)
    if classifier == "logreg":
        return LogisticRegression(**kwargs)
    if classifier == "linear_svc":
        return LinearSVC(dual="auto", random_state=random_state, **kwargs)
    if classifier == "rf":
        return RandomForestClassifier(n_jobs=-1, random_state=random_state, **kwargs)
    if classifier == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            objective="binary",
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
            deterministic=True,
            force_row_wise=True,
            **kwargs,
        )
    if classifier == "nbsvm":
        return NBSVMClassifier(binarize=(representation == "bow"), random_state=random_state, **kwargs)
    raise ValueError(f"Classificador desconhecido: {classifier!r}")


def build_pipeline(
    classifier: str,
    representation: str,
    params: dict[str, Any] | None = None,
    random_state: int = SEED,
) -> Pipeline:
    """Pipeline texto -> predição de uma combinação (para reajuste e uso na Fase 5)."""
    return Pipeline(
        [
            ("features", build_vectorizer(representation)),
            ("clf", build_classifier(classifier, representation, params, random_state)),
        ]
    )


def model_label(classifier: str, representation: str) -> str:
    return f"{CLASSIFIER_LABELS[classifier]} + {REPRESENTATION_LABELS[representation]}"


def continuous_scores(estimator, X) -> tuple[np.ndarray, str]:
    """
    Escore contínuo da classe 1 e seu tipo:
    - "margin": `decision_function` (limiar 0) — Regressão Logística, LinearSVC, NB-SVM
    - "log_odds": log P(1|x) - log P(0|x) (limiar 0) — Naive Bayes; evita a saturação
      das probabilidades em 0/1, que criaria empates no cálculo das AUCs
    - "proba": P(1|x) (limiar 0,5) — Random Forest e LightGBM
    """
    estimator = estimator.steps[-1][1] if isinstance(estimator, Pipeline) else estimator
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(X), dtype=float).ravel(), "margin"
    if isinstance(estimator, (MultinomialNB, BernoulliNB)):
        log_proba = estimator.predict_log_proba(X)
        return log_proba[:, 1] - log_proba[:, 0], "log_odds"
    return estimator.predict_proba(X)[:, 1], "proba"


def _converged(estimator) -> bool:
    n_iter = getattr(estimator, "n_iter_", None)
    max_iter = getattr(estimator, "max_iter", None)
    if n_iter is None or max_iter is None:
        return True
    return bool(np.max(n_iter) < max_iter)


# =============================================================================
# 4. Ajuste e avaliação
# =============================================================================
def _vectorize(representation: str, texts_fit: list[str], texts_eval: list[str]) -> dict[str, Any]:
    """Ajusta o vetorizador só em `texts_fit` e transforma `texts_eval`."""
    vectorizer = build_vectorizer(representation)
    t0 = time.perf_counter()
    X_fit = vectorizer.fit_transform(texts_fit).tocsr().astype(np.float64)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    X_eval = vectorizer.transform(texts_eval).tocsr().astype(np.float64)
    transform_s = time.perf_counter() - t0
    return {"X_fit": X_fit, "X_eval": X_eval, "fit_s": fit_s, "transform_s": transform_s}


def _fit_and_evaluate(
    classifier: str,
    representation: str,
    params: dict[str, Any],
    feats: dict[str, Any],
    y_fit: np.ndarray,
    y_eval: np.ndarray,
    random_state: int = SEED,
) -> dict[str, Any]:
    estimator = build_classifier(classifier, representation, params, random_state)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        t0 = time.perf_counter()
        estimator.fit(feats["X_fit"], y_fit)
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        y_pred = np.asarray(estimator.predict(feats["X_eval"]), dtype=int)
        predict_s = time.perf_counter() - t0
        y_score, score_kind = continuous_scores(estimator, feats["X_eval"])
    return {
        "metrics": compute_metrics(y_eval, y_pred, y_score),
        "y_pred": y_pred,
        "y_score": y_score,
        "score_kind": score_kind,
        "train_time_s": feats["fit_s"] + fit_s,
        "latency_ms_per_1k": (feats["transform_s"] + predict_s) / len(y_eval) * 1e6,
        "converged": _converged(estimator),
    }


def _source_f1(y_true: np.ndarray, y_pred: np.ndarray, sources: np.ndarray) -> dict[str, float]:
    return {
        f"f1_macro_{key}": compute_metrics(y_true[sources == source], y_pred[sources == source])["f1_macro"]
        for source, key in SOURCE_KEYS.items()
    }


def run_validation_grid(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    random_state: int = SEED,
    verbose: bool = True,
) -> tuple[pd.DataFrame, dict[tuple[str, str, int], dict[str, Any]]]:
    """
    Ajusta cada configuração da grade no treino (572) e avalia na validação (144).

    Devolve a tabela com todas as configurações e as predições de validação de cada uma,
    indexadas por (classificador, representação, config_id).
    """
    y_train = df_train[LABEL_COL].to_numpy(dtype=int)
    y_val = df_val[LABEL_COL].to_numpy(dtype=int)
    combos = family_a_combinations()
    rows, predictions = [], {}

    for representation in CLASSIC_REPRESENTATIONS:
        feats = _vectorize(representation, df_train[TEXT_COL].tolist(), df_val[TEXT_COL].tolist())
        for classifier in [c for c, r in combos if r == representation]:
            for config_id, params in enumerate(iter_param_grid(classifier)):
                out = _fit_and_evaluate(classifier, representation, params, feats, y_train, y_val, random_state)
                predictions[(classifier, representation, config_id)] = out
                rows.append(
                    {
                        "classifier": classifier,
                        "representation": representation,
                        "config_id": config_id,
                        "params": json.dumps(params),
                        "n_features": feats["X_fit"].shape[1],
                        **{f"val_{k}": v for k, v in out["metrics"].items()},
                        "converged": out["converged"],
                    }
                )
        if verbose:
            print(f"[validação] {REPRESENTATION_LABELS[representation]:30s} {feats['X_fit'].shape[1]:6d} features")
    return pd.DataFrame(rows), predictions


def select_best_configs(df_grid: pd.DataFrame) -> pd.DataFrame:
    """
    Escolhe, para cada combinação, a configuração de maior F1-macro na validação.
    Desempate: maior ROC-AUC na validação e, persistindo, a primeira da grade
    (a mais simples/regularizada).
    """
    ordered = df_grid.sort_values(
        ["val_f1_macro", "val_roc_auc", "config_id"], ascending=[False, False, True], kind="mergesort"
    )
    best = ordered.groupby(["classifier", "representation"], sort=False).head(1).copy()
    best["n_configs"] = best.apply(lambda r: len(iter_param_grid(r["classifier"])), axis=1)
    order = {combo: i for i, combo in enumerate(family_a_combinations())}
    best["_order"] = [order[(c, r)] for c, r in zip(best["classifier"], best["representation"])]
    return best.sort_values("_order").drop(columns="_order").reset_index(drop=True)


def build_full_train(splits: dict[str, Any]) -> pd.DataFrame:
    """Reconstrói o treino original (716) na ordem em que os folds da CV foram gerados."""
    order = splits["cv_folds"]["full_train_716_order_ids"]
    df = pd.concat([splits["train"], splits["val"]], ignore_index=True)
    df = df.assign(**{ID_COL: df[ID_COL].astype(str)}).set_index(ID_COL).loc[order].reset_index()
    assert len(df) == len(order) and df[ID_COL].is_unique
    return df


def run_cross_validation(
    df_full: pd.DataFrame,
    folds: list[dict[str, Any]],
    df_best: pd.DataFrame,
    random_state: int = SEED,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Avalia a configuração escolhida de cada combinação nos 15 folds da CV 5 x 3.
    O vetorizador é reajustado no treino de cada fold.

    Devolve as métricas por fold e as predições fora-do-fold (uma por exemplo e repetição).
    """
    texts = df_full[TEXT_COL].to_numpy()
    y = df_full[LABEL_COL].to_numpy(dtype=int)
    sources = df_full[SOURCE_COL].to_numpy()
    ids = df_full[ID_COL].astype(str).to_numpy()
    fold_rows, oof_frames = [], []

    for fold in folds:
        tr_idx, va_idx = np.asarray(fold["train_indices"]), np.asarray(fold["val_indices"])
        for representation in CLASSIC_REPRESENTATIONS:
            feats = _vectorize(representation, texts[tr_idx].tolist(), texts[va_idx].tolist())
            for row in df_best[df_best["representation"] == representation].itertuples():
                out = _fit_and_evaluate(
                    row.classifier, representation, json.loads(row.params), feats, y[tr_idx], y[va_idx], random_state
                )
                fold_rows.append(
                    {
                        "classifier": row.classifier,
                        "representation": representation,
                        "repeat": fold["repeat"],
                        "fold": fold["fold"],
                        "n_train": len(tr_idx),
                        "n_val": len(va_idx),
                        **out["metrics"],
                        **_source_f1(y[va_idx], out["y_pred"], sources[va_idx]),
                        "train_time_s": out["train_time_s"],
                        "latency_ms_per_1k": out["latency_ms_per_1k"],
                        "converged": out["converged"],
                    }
                )
                oof_frames.append(
                    pd.DataFrame(
                        {
                            "classifier": row.classifier,
                            "representation": representation,
                            "repeat": fold["repeat"],
                            "fold": fold["fold"],
                            "row_index_in_716": va_idx,
                            ID_COL: ids[va_idx],
                            "y_true": y[va_idx],
                            "y_pred": out["y_pred"],
                            "y_score": out["y_score"],
                            "score_kind": out["score_kind"],
                        }
                    )
                )
        if verbose:
            print(f"[CV 5x3] repetição {fold['repeat']} · fold {fold['fold']} concluído")
    return pd.DataFrame(fold_rows), pd.concat(oof_frames, ignore_index=True)


def build_val_predictions(
    df_val: pd.DataFrame,
    df_best: pd.DataFrame,
    predictions: dict[tuple[str, str, int], dict[str, Any]],
) -> pd.DataFrame:
    """Predições de validação da configuração escolhida de cada combinação."""
    frames = []
    for row in df_best.itertuples():
        out = predictions[(row.classifier, row.representation, row.config_id)]
        frames.append(
            pd.DataFrame(
                {
                    "classifier": row.classifier,
                    "representation": row.representation,
                    ID_COL: df_val[ID_COL].astype(str).to_numpy(),
                    "y_true": df_val[LABEL_COL].to_numpy(dtype=int),
                    "y_pred": out["y_pred"],
                    "y_score": out["y_score"],
                    "score_kind": out["score_kind"],
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


# =============================================================================
# 5. Consolidação, comparação e diagnósticos
# =============================================================================
def source_oracle_baseline(df_val: pd.DataFrame, df_full: pd.DataFrame, folds: list[dict[str, Any]]) -> dict[str, float]:
    """
    Referência de atalho: prever "misógino" sempre que `source == twitter`, sem ler o texto.
    Um modelo só demonstra ter aprendido algo além da fonte se superar este valor.
    """
    def f1(df: pd.DataFrame) -> float:
        y_pred = (df[SOURCE_COL] == "twitter").to_numpy(dtype=int)
        return compute_metrics(df[LABEL_COL].to_numpy(dtype=int), y_pred)["f1_macro"]

    cv_scores = [f1(df_full.iloc[fold["val_indices"]]) for fold in folds]
    return {
        "val_f1_macro": f1(df_val),
        "cv_f1_macro_mean": float(np.mean(cv_scores)),
        "cv_f1_macro_std": float(np.std(cv_scores, ddof=1)),
    }


def compare_to_best(df_cv_folds: pd.DataFrame, metric: str = "f1_macro") -> pd.DataFrame:
    """
    Compara a melhor combinação (maior média na CV) com as outras 25 pelo teste t
    corrigido para CV repetida, com correção de Holm.
    """
    wide = df_cv_folds.pivot_table(index=["repeat", "fold"], columns=["classifier", "representation"], values=metric)
    best = wide.mean().idxmax()
    sizes = df_cv_folds.drop_duplicates(["repeat", "fold"])
    n_train, n_test = sizes["n_train"].mean(), sizes["n_val"].mean()
    rows = []
    for combo in wide.columns:
        if combo == best:
            continue
        t_stat, p_value = corrected_resampled_ttest(wide[best], wide[combo], n_train, n_test)
        rows.append(
            {
                "classifier": combo[0],
                "representation": combo[1],
                "diff_vs_best": float((wide[best] - wide[combo]).mean()),
                "t": t_stat,
                "p_value": p_value,
            }
        )
    out = pd.DataFrame(rows)
    out["p_holm"] = holm_correction(out["p_value"])
    out["tied_with_best"] = out["p_holm"] >= 0.05
    return out.sort_values("diff_vs_best").reset_index(drop=True)


def summarize_results(
    df_best: pd.DataFrame,
    df_val_predictions: pd.DataFrame,
    df_val: pd.DataFrame,
    df_cv_folds: pd.DataFrame,
) -> pd.DataFrame:
    """Tabela final: uma linha por combinação, ordenada pelo F1-macro médio na CV."""
    keys = ["classifier", "representation"]
    val_sources = df_val.set_index(df_val[ID_COL].astype(str))[SOURCE_COL]

    val_source_rows = []
    for (clf, rep), g in df_val_predictions.groupby(keys, sort=False):
        f1s = _source_f1(g["y_true"].to_numpy(), g["y_pred"].to_numpy(), val_sources.loc[g[ID_COL]].to_numpy())
        val_source_rows.append({"classifier": clf, "representation": rep, **{f"val_{k}": v for k, v in f1s.items()}})

    cv_cols = METRIC_NAMES + [f"f1_macro_{k}" for k in SOURCE_KEYS.values()]
    grouped = df_cv_folds.groupby(keys)
    cv_mean = grouped[cv_cols].mean().add_prefix("cv_").add_suffix("_mean")
    cv_std = grouped[cv_cols].std(ddof=1).add_prefix("cv_").add_suffix("_std")
    cost = grouped[["train_time_s", "latency_ms_per_1k"]].mean()
    converged = grouped["converged"].all().rename("cv_all_converged")

    results = (
        df_best.drop(columns=["config_id", "converged"])
        .merge(pd.DataFrame(val_source_rows), on=keys)
        .merge(pd.concat([cv_mean, cv_std, cost, converged], axis=1).reset_index(), on=keys)
    )
    comparison = compare_to_best(df_cv_folds).set_index(keys)[["p_holm", "tied_with_best"]]
    results = results.merge(comparison.reset_index(), on=keys, how="left")
    results["tied_with_best"] = results["tied_with_best"].astype("boolean").fillna(True).astype(bool)
    results.insert(2, "model", [model_label(c, r) for c, r in zip(results["classifier"], results["representation"])])
    results["rank_val"] = results["val_f1_macro"].rank(ascending=False, method="min").astype(int)
    results = results.sort_values(["cv_f1_macro_mean", "val_f1_macro"], ascending=False).reset_index(drop=True)
    results.insert(0, "rank_cv", np.arange(1, len(results) + 1))
    return results


# =============================================================================
# 6. Figuras
# =============================================================================
_INK, _INK_2, _MUTED = "#0b0b0b", "#52514e", "#898781"
_SURFACE, _GRID, _AXIS = "#fcfcfb", "#e1e0d9", "#c3c2b7"
_BLUE = "#2a78d6"
_BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def generate_phase1_figures(results: pd.DataFrame, oracle: dict[str, float]) -> dict[str, str]:
    """Gera o mapa de calor da grade e o ranking das 26 combinações em `outputs/figures/`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update({"font.family": "sans-serif", "axes.edgecolor": _AXIS, "text.color": _INK})
    best = results.iloc[0]

    # --- Figura 1: mapa de calor classificador x representação (F1-macro médio na CV) ---
    mean = results.pivot(index="classifier", columns="representation", values="cv_f1_macro_mean")
    std = results.pivot(index="classifier", columns="representation", values="cv_f1_macro_std")
    mean = mean.reindex(index=CLASSIC_CLASSIFIERS, columns=CLASSIC_REPRESENTATIONS)
    std = std.reindex(index=CLASSIC_CLASSIFIERS, columns=CLASSIC_REPRESENTATIONS)
    cmap = LinearSegmentedColormap.from_list("blue_seq", _BLUE_RAMP)
    cmap.set_bad("#f0efec")
    vmin, vmax = np.nanmin(mean.values), np.nanmax(mean.values)

    fig, ax = plt.subplots(figsize=(9.6, 5.6), facecolor=_SURFACE)
    mesh = ax.pcolormesh(
        np.ma.masked_invalid(mean.values), cmap=cmap, vmin=vmin, vmax=vmax, edgecolors=_SURFACE, linewidth=2
    )
    for i, clf in enumerate(CLASSIC_CLASSIFIERS):
        for j, rep in enumerate(CLASSIC_REPRESENTATIONS):
            value = mean.loc[clf, rep]
            if np.isnan(value):
                note = "igual ao BoW" if clf == "bnb" else "não se aplica"
                ax.text(j + 0.5, i + 0.5, note, ha="center", va="center", fontsize=9, color=_MUTED)
                continue
            dark = (value - vmin) / (vmax - vmin) > 0.5
            is_best = clf == best["classifier"] and rep == best["representation"]
            ax.text(
                j + 0.5, i + 0.5, f"{value:.3f}".replace(".", ",") + f"\n± {std.loc[clf, rep]:.3f}".replace(".", ","),
                ha="center", va="center", fontsize=10, color="#ffffff" if dark else _INK,
                fontweight="bold" if is_best else "normal",
            )
    column_labels = [
        REPRESENTATION_LABELS[r].replace(" caracteres (", "\ncaracteres (").replace(" + ", "\n+ ")
        for r in CLASSIC_REPRESENTATIONS
    ]
    ax.set_xticks(np.arange(len(CLASSIC_REPRESENTATIONS)) + 0.5, column_labels)
    ax.set_yticks(np.arange(len(CLASSIC_CLASSIFIERS)) + 0.5, [CLASSIFIER_LABELS[c] for c in CLASSIC_CLASSIFIERS])
    ax.invert_yaxis()
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelsize=10, colors=_INK_2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.02, fraction=0.035)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=0, labelsize=9, colors=_INK_2)
    colorbar.set_label("F1-macro médio", color=_INK_2, fontsize=9)
    ax.set_title(
        "Família A — F1-macro na CV 5×3 (média ± desvio padrão; melhor em negrito)",
        loc="left", fontsize=12, color=_INK, pad=44,
    )
    fig.tight_layout()
    heatmap_path = FIGURES_DIR / "phase1_grid_heatmap.png"
    fig.savefig(heatmap_path, dpi=150, bbox_inches="tight", facecolor=_SURFACE)
    plt.close(fig)

    # --- Figura 2: ranking das 26 combinações (CV média ± dp e validação fixa) ---
    ranked = results.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(ranked))
    fig, ax = plt.subplots(figsize=(9.6, 8.4), facecolor=_SURFACE)
    ax.set_facecolor(_SURFACE)
    ax.hlines(
        y_pos, ranked["cv_f1_macro_mean"] - ranked["cv_f1_macro_std"], ranked["cv_f1_macro_mean"] + ranked["cv_f1_macro_std"],
        color=_BLUE, linewidth=2, alpha=0.45, zorder=2,
    )
    ax.scatter(ranked["cv_f1_macro_mean"], y_pos, s=58, color=_BLUE, edgecolors=_SURFACE, linewidths=1.5, zorder=4,
               label="CV 5×3 (média ± desvio padrão)")
    ax.scatter(ranked["val_f1_macro"], y_pos, s=46, facecolors="none", edgecolors=_INK_2, linewidths=1.3, zorder=3,
               label="Validação fixa (144)")
    references = [
        (oracle["cv_f1_macro_mean"], "Atalho de fonte\n(twitter → misógino)"),
        (REFERENCE_BASELINES["RandomForest_Dissertacao_F1_Macro"], "RF da dissertação\n(teste)"),
    ]
    for k, (x_ref, text) in enumerate(sorted(references)):
        ax.axvline(x_ref, color=_MUTED, linewidth=1, zorder=1)
        ax.text(x_ref, len(ranked) - 0.2, text, ha="right" if k == 0 else "left", va="bottom", fontsize=8.5,
                color=_INK_2, linespacing=1.15)
    ax.set_yticks(y_pos, ranked["model"])
    ax.set_ylim(-0.7, len(ranked) - 0.3)
    ax.tick_params(axis="y", length=0, labelsize=9.5, colors=_INK)
    ax.tick_params(axis="x", length=0, labelsize=9.5, colors=_INK_2)
    ax.xaxis.grid(True, color=_GRID, linewidth=1)
    ax.set_axisbelow(True)
    for name, spine in ax.spines.items():
        spine.set_visible(name == "bottom")
    ax.set_xlabel("F1-macro", color=_INK_2, fontsize=10)
    ax.legend(
        loc="upper left", bbox_to_anchor=(0.0, -0.06), ncols=2, frameon=False, fontsize=9.5,
        labelcolor=_INK_2, borderaxespad=0, handletextpad=0.4, columnspacing=2.0,
    )
    ax.set_title("Família A — ranking das 26 combinações", loc="left", fontsize=12, color=_INK, pad=34)
    fig.tight_layout()
    ranking_path = FIGURES_DIR / "phase1_ranking.png"
    fig.savefig(ranking_path, dpi=150, bbox_inches="tight", facecolor=_SURFACE)
    plt.close(fig)

    return {
        "heatmap_figure": str(heatmap_path.relative_to(heatmap_path.parents[2])),
        "ranking_figure": str(ranking_path.relative_to(ranking_path.parents[2])),
    }


# =============================================================================
# 7. Pipeline da Fase 1
# =============================================================================
def _environment() -> dict[str, str]:
    import lightgbm
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "lightgbm": lightgbm.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
    }


def save_phase1_outputs(
    df_grid: pd.DataFrame,
    results: pd.DataFrame,
    df_cv_folds: pd.DataFrame,
    df_val_predictions: pd.DataFrame,
    df_cv_predictions: pd.DataFrame,
    oracle: dict[str, float],
    figures: dict[str, str],
) -> dict[str, Any]:
    """Salva tabelas, predições e o relatório consolidado da Fase 1."""
    ensure_directories()
    df_grid.to_csv(PHASE1_VAL_GRID_FILE, index=False, encoding="utf-8", float_format="%.6f")
    results.to_csv(PHASE1_RESULTS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    df_cv_folds.to_csv(PHASE1_CV_FOLDS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    df_val_predictions.to_csv(PHASE1_VAL_PREDICTIONS_FILE, index=False, encoding="utf-8", float_format="%.6g")
    df_cv_predictions.to_csv(PHASE1_CV_PREDICTIONS_FILE, index=False, encoding="utf-8", float_format="%.6g")

    best = results.iloc[0]
    best_val = results.sort_values(["val_f1_macro", "cv_f1_macro_mean"], ascending=False).iloc[0]
    tied = results[results["tied_with_best"]]
    report = {
        "phase": "Fase 1 — Clássicos (Família A)",
        "environment": _environment(),
        "protocol": {
            "n_combinations": int(len(results)),
            "n_configurations_evaluated": int(len(df_grid)),
            "hyperparameter_selection": "maior F1-macro na validação fixa (572 -> 144); desempate por ROC-AUC e ordem da grade",
            "cross_validation": "CV 5 x 3 sobre o treino original (716), estratificada por classe x fonte e agrupada por quase-duplicatas (folds da Fase 0)",
            "best_classic_criterion": "maior F1-macro médio na CV 5 x 3",
            "test_set_used": False,
            "seed": SEED,
        },
        "best_classic": {
            "classifier": best["classifier"],
            "representation": best["representation"],
            "model": best["model"],
            "params": json.loads(best["params"]),
            "n_features": int(best["n_features"]),
            "val": {m: round(float(best[f"val_{m}"]), 4) for m in METRIC_NAMES},
            "cv_mean": {m: round(float(best[f"cv_{m}_mean"]), 4) for m in METRIC_NAMES},
            "cv_std": {m: round(float(best[f"cv_{m}_std"]), 4) for m in METRIC_NAMES},
            "cv_f1_macro_by_source": {
                k: round(float(best[f"cv_f1_macro_{k}_mean"]), 4) for k in SOURCE_KEYS.values()
            },
            "rank_val": int(best["rank_val"]),
            "train_time_s": round(float(best["train_time_s"]), 4),
            "latency_ms_per_1k": round(float(best["latency_ms_per_1k"]), 2),
        },
        "best_on_validation": {
            "model": best_val["model"],
            "val_f1_macro": round(float(best_val["val_f1_macro"]), 4),
            "cv_f1_macro_mean": round(float(best_val["cv_f1_macro_mean"]), 4),
            "rank_cv": int(best_val["rank_cv"]),
        },
        "statistically_tied_with_best": {"count": int(len(tied)), "models": tied["model"].tolist()},
        "source_oracle_baseline": {k: round(v, 4) for k, v in oracle.items()},
        "non_converged_fits": {
            "validation_grid": int((~df_grid["converged"]).sum()),
            "cross_validation": int((~df_cv_folds["converged"]).sum()),
        },
        "reference_baselines_dissertation": REFERENCE_BASELINES,
        "figures": figures,
    }
    with open(PHASE1_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def run_phase1_pipeline(verbose: bool = True) -> dict[str, Any]:
    """Executa a Fase 1 de ponta a ponta e salva tudo em `outputs/`."""
    from src.data import load_splits

    splits = load_splits(include_test=False)
    df_train, df_val = splits["train"], splits["val"]
    df_full = build_full_train(splits)
    folds = splits["cv_folds"]["folds_on_716"]

    df_grid, predictions = run_validation_grid(df_train, df_val, verbose=verbose)
    df_best = select_best_configs(df_grid)
    df_val_predictions = build_val_predictions(df_val, df_best, predictions)
    df_cv_folds, df_cv_predictions = run_cross_validation(df_full, folds, df_best, verbose=verbose)
    results = summarize_results(df_best, df_val_predictions, df_val, df_cv_folds)
    oracle = source_oracle_baseline(df_val, df_full, folds)
    figures = generate_phase1_figures(results, oracle)
    return save_phase1_outputs(
        df_grid, results, df_cv_folds, df_val_predictions, df_cv_predictions, oracle, figures
    )


if __name__ == "__main__":
    phase1_report = run_phase1_pipeline()
    best_classic = phase1_report["best_classic"]
    print("Fase 1 concluída com sucesso!")
    print(
        f"Melhor clássico: {best_classic['model']} | "
        f"CV F1-macro = {best_classic['cv_mean']['f1_macro']:.4f} ± {best_classic['cv_std']['f1_macro']:.4f} | "
        f"validação = {best_classic['val']['f1_macro']:.4f}"
    )
