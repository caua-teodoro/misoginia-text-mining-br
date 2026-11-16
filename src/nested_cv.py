"""
Validação cruzada aninhada (nested CV) das Famílias A e B (embeddings congelados + LR).

Motivação (Varma & Simon, 2006; Cawley & Talbot, 2010): nas Fases 1 e 2, os hiperparâmetros
foram escolhidos na validação fixa (572 -> 144) e a configuração escolhida foi depois avaliada
na CV 5 x 3 sobre os 716 exemplos, que contêm esses mesmos 144. A informação usada na seleção
volta à estimativa, e a média da CV pode ficar otimista. Além disso, o "melhor clássico" foi
escolhido pela própria média da CV entre 26 combinações, outra fonte de otimismo.

Aqui, cada um dos 15 folds externos da CV 5 x 3 (os mesmos da Fase 0) refaz toda a seleção
usando apenas o seu treino externo (~573 exemplos):
1. CV interna `NESTED_INNER_SPLITS`-fold, estratificada por classe x fonte e agrupada por
   quase-duplicatas (mesma regra da Fase 0), com o vetorizador reajustado em cada fold interno;
2. para cada combinação, a configuração de maior F1-macro médio interno (desempate: ROC-AUC
   médio interno e ordem da grade) é reajustada no treino externo e avaliada no fold externo;
3. "procedimento completo": a combinação + configuração de maior F1-macro interno entre todas
   as 26 também é escolhida dentro do fold, o que estima sem viés o desempenho de "rodar a
   Fase 1 e ficar com o vencedor".

O fold externo nunca participa de nenhuma escolha. O conjunto de teste não é lido.
"""

from __future__ import annotations

import json
import pickle
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import (
    CLASSIC_REPRESENTATIONS,
    FAMILY_B_LOGREG_C_GRID,
    ID_COL,
    LABEL_COL,
    NESTED_INNER_SPLITS,
    PHASE1_CV_FOLDS_FILE,
    PHASE1_NESTED_CACHE_DIR,
    PHASE1_NESTED_FOLDS_FILE,
    PHASE1_NESTED_INNER_FILE,
    PHASE1_NESTED_REPORT_FILE,
    PHASE1_NESTED_RESULTS_FILE,
    PHASE1_RESULTS_FILE,
    PHASE2_CV_FOLDS_FILE,
    PHASE2_NESTED_RESULTS_FILE,
    SEED,
    SOURCE_COL,
    TEXT_COL,
    ensure_directories,
)
from src.evaluate import METRIC_NAMES, compute_metrics, corrected_resampled_ttest, holm_correction
from src.features import (
    SOURCE_KEYS,
    _fit_and_evaluate,
    _source_f1,
    _vectorize,
    build_full_train,
    family_a_combinations,
    iter_param_grid,
    model_label,
)


# =============================================================================
# 1. Folds internos (mesma regra da Fase 0: estratificados e agrupados)
# =============================================================================
def make_inner_folds(
    strat_key: np.ndarray,
    groups: np.ndarray,
    n_splits: int = NESTED_INNER_SPLITS,
    random_state: int = SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Folds internos sobre as posições `0..n-1` do treino externo. Um representante por grupo de
    quase-duplicatas entra no `StratifiedKFold` (estratificado por classe x fonte) e os demais
    membros seguem o fold do representante, como em `src.data.create_and_save_splits`.
    """
    positions = np.arange(len(groups))
    representatives = pd.Series(positions).groupby(groups).first().to_numpy()
    unit_of_group = {groups[i]: k for k, i in enumerate(representatives)}
    unit_of_row = np.array([unit_of_group[g] for g in groups])
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = []
    for _, va_units in splitter.split(representatives, strat_key[representatives]):
        in_val = np.isin(unit_of_row, va_units)
        folds.append((np.flatnonzero(~in_val), np.flatnonzero(in_val)))
    return folds


def _choose(inner: pd.DataFrame) -> pd.DataFrame:
    """Melhor configuração por combinação: F1-macro interno médio, depois ROC-AUC e ordem da grade."""
    agg = (
        inner.groupby(["classifier", "representation", "config_id", "params"], as_index=False)
        .agg(inner_f1_macro=("f1_macro", "mean"), inner_roc_auc=("roc_auc", "mean"))
        .sort_values(["inner_f1_macro", "inner_roc_auc", "config_id"], ascending=[False, False, True], kind="mergesort")
    )
    return agg.groupby(["classifier", "representation"], sort=False).head(1).reset_index(drop=True)


# =============================================================================
# 2. Família A — CV aninhada das 26 combinações
# =============================================================================
def run_nested_cv_family_a(
    df_full: pd.DataFrame,
    folds: list[dict[str, Any]],
    n_inner_splits: int = NESTED_INNER_SPLITS,
    random_state: int = SEED,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Executa a CV aninhada das 26 combinações nos 15 folds externos. Cada fold externo concluído
    é guardado em `PHASE1_NESTED_CACHE_DIR`, então a execução pode ser interrompida e retomada.
    """
    from src.data import near_duplicate_groups

    ensure_directories()
    PHASE1_NESTED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    texts = df_full[TEXT_COL].astype(str).to_numpy()
    y = df_full[LABEL_COL].to_numpy(dtype=int)
    sources = df_full[SOURCE_COL].astype(str).to_numpy()
    strat = np.array([f"{label}_{source}" for label, source in zip(y, sources)])
    groups = near_duplicate_groups(texts.tolist())
    combos = family_a_combinations()

    inner_frames, outer_frames, procedure_rows = [], [], []
    for fold in folds:
        cache_file = PHASE1_NESTED_CACHE_DIR / f"outer_{fold['fold_id']:02d}.pkl"
        if cache_file.exists():
            with open(cache_file, "rb") as f:
                cached = pickle.load(f)
        else:
            t0 = time.perf_counter()
            tr_idx, va_idx = np.asarray(fold["train_indices"]), np.asarray(fold["val_indices"])
            inner_folds = make_inner_folds(
                strat[tr_idx], groups[tr_idx], n_inner_splits, random_state=random_state + int(fold["fold_id"])
            )

            # 2.1 Busca interna (só o treino externo)
            inner_rows = []
            for inner_id, (itr, iva) in enumerate(inner_folds):
                tr_texts, va_texts = texts[tr_idx][itr].tolist(), texts[tr_idx][iva].tolist()
                for representation in CLASSIC_REPRESENTATIONS:
                    feats = _vectorize(representation, tr_texts, va_texts)
                    for classifier in [c for c, r in combos if r == representation]:
                        for config_id, params in enumerate(iter_param_grid(classifier)):
                            out = _fit_and_evaluate(
                                classifier, representation, params, feats,
                                y[tr_idx][itr], y[tr_idx][iva], random_state,
                            )
                            inner_rows.append(
                                {
                                    "outer_fold_id": int(fold["fold_id"]),
                                    "inner_fold": inner_id + 1,
                                    "classifier": classifier,
                                    "representation": representation,
                                    "config_id": config_id,
                                    "params": json.dumps(params),
                                    "f1_macro": out["metrics"]["f1_macro"],
                                    "roc_auc": out["metrics"]["roc_auc"],
                                }
                            )
            inner = pd.DataFrame(inner_rows)
            chosen = _choose(inner)

            # 2.2 Reajuste da configuração escolhida no treino externo e avaliação no fold externo
            outer_rows = []
            for representation in CLASSIC_REPRESENTATIONS:
                feats = _vectorize(representation, texts[tr_idx].tolist(), texts[va_idx].tolist())
                for row in chosen[chosen["representation"] == representation].itertuples():
                    out = _fit_and_evaluate(
                        row.classifier, representation, json.loads(row.params), feats, y[tr_idx], y[va_idx], random_state
                    )
                    outer_rows.append(
                        {
                            "outer_fold_id": int(fold["fold_id"]),
                            "repeat": fold["repeat"],
                            "fold": fold["fold"],
                            "classifier": row.classifier,
                            "representation": representation,
                            "chosen_config_id": int(row.config_id),
                            "chosen_params": row.params,
                            "inner_f1_macro": float(row.inner_f1_macro),
                            "n_train": len(tr_idx),
                            "n_val": len(va_idx),
                            **out["metrics"],
                            **_source_f1(y[va_idx], out["y_pred"], sources[va_idx]),
                        }
                    )
            outer = pd.DataFrame(outer_rows)

            # 2.3 Procedimento completo: combinação + configuração escolhidas dentro do fold
            winner = chosen.sort_values(
                ["inner_f1_macro", "inner_roc_auc"], ascending=False, kind="mergesort"
            ).iloc[0]
            win_outer = outer[
                (outer["classifier"] == winner["classifier"]) & (outer["representation"] == winner["representation"])
            ].iloc[0]
            procedure = {
                "outer_fold_id": int(fold["fold_id"]),
                "repeat": fold["repeat"],
                "fold": fold["fold"],
                "selected_classifier": winner["classifier"],
                "selected_representation": winner["representation"],
                "selected_model": model_label(winner["classifier"], winner["representation"]),
                "selected_params": winner["params"],
                "inner_f1_macro": float(winner["inner_f1_macro"]),
                **{m: float(win_outer[m]) for m in METRIC_NAMES},
            }
            cached = {"inner": inner, "outer": outer, "procedure": procedure}
            with open(cache_file, "wb") as f:
                pickle.dump(cached, f)
            if verbose:
                print(
                    f"[CV aninhada] repetição {fold['repeat']} · fold {fold['fold']}: "
                    f"vencedor interno = {procedure['selected_model']} | F1 externo = {procedure['f1_macro']:.4f} "
                    f"({time.perf_counter() - t0:.0f} s)"
                )
        inner_frames.append(cached["inner"])
        outer_frames.append(cached["outer"])
        procedure_rows.append(cached["procedure"])

    return {
        "inner": pd.concat(inner_frames, ignore_index=True),
        "outer": pd.concat(outer_frames, ignore_index=True),
        "procedure": pd.DataFrame(procedure_rows),
    }


def summarize_nested_family_a(nested: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Compara, por combinação, a média da CV aninhada com a da CV original (hiperparâmetros
    escolhidos na validação fixa) e mede a estabilidade da escolha de hiperparâmetros.
    """
    outer = nested["outer"]
    keys = ["classifier", "representation"]
    original = pd.read_csv(PHASE1_RESULTS_FILE)[keys + ["model", "params", "cv_f1_macro_mean", "cv_f1_macro_std", "rank_cv"]]
    original_folds = pd.read_csv(PHASE1_CV_FOLDS_FILE)

    grouped = outer.groupby(keys)
    summary = pd.concat(
        [
            grouped[METRIC_NAMES + [f"f1_macro_{k}" for k in SOURCE_KEYS.values()]].mean().add_prefix("nested_").add_suffix("_mean"),
            grouped["f1_macro"].std(ddof=1).rename("nested_f1_macro_std"),
            grouped["inner_f1_macro"].mean().rename("nested_inner_f1_macro_mean"),
            grouped["chosen_params"].agg(lambda s: s.value_counts().index[0]).rename("most_chosen_params"),
            grouped["chosen_params"].agg(lambda s: s.value_counts().iloc[0] / len(s)).rename("most_chosen_share"),
            grouped["chosen_params"].nunique().rename("n_distinct_params_chosen"),
        ],
        axis=1,
    ).reset_index()
    summary = original.rename(columns={"params": "val_selected_params"}).merge(summary, on=keys)
    summary["val_params_share_in_nested"] = [
        float((outer[(outer["classifier"] == c) & (outer["representation"] == r)]["chosen_params"] == p).mean())
        for c, r, p in zip(summary["classifier"], summary["representation"], summary["val_selected_params"])
    ]
    summary["optimism_gap"] = summary["cv_f1_macro_mean"] - summary["nested_f1_macro_mean"]

    # Diferença pareada por fold (mesmos 15 folds externos) entre CV original e aninhada
    paired = original_folds.merge(outer, on=keys + ["repeat", "fold"], suffixes=("_orig", "_nested"))
    n_train, n_test = paired["n_train_orig"].mean(), paired["n_val_orig"].mean()
    tests = []
    for (clf, rep), g in paired.groupby(keys):
        t_stat, p_value = corrected_resampled_ttest(g["f1_macro_orig"], g["f1_macro_nested"], n_train, n_test)
        tests.append({"classifier": clf, "representation": rep, "gap_t": t_stat, "gap_p_value": p_value})
    summary = summary.merge(pd.DataFrame(tests), on=keys)
    summary["gap_p_holm"] = holm_correction(summary["gap_p_value"].to_numpy())

    # Ranking aninhado e empates com o melhor (teste t corrigido + Holm sobre os folds externos)
    wide = outer.pivot_table(index=["repeat", "fold"], columns=keys, values="f1_macro")
    best = wide.mean().idxmax()
    ties = []
    for combo in wide.columns:
        if combo == best:
            continue
        t_stat, p_value = corrected_resampled_ttest(wide[best], wide[combo], n_train, n_test)
        ties.append({"classifier": combo[0], "representation": combo[1], "nested_p_vs_best": p_value})
    ties = pd.DataFrame(ties)
    ties["nested_p_holm_vs_best"] = holm_correction(ties["nested_p_vs_best"].to_numpy())
    summary = summary.merge(ties, on=keys, how="left")
    summary["nested_tied_with_best"] = summary["nested_p_holm_vs_best"].fillna(1.0) >= 0.05
    summary = summary.sort_values("nested_f1_macro_mean", ascending=False).reset_index(drop=True)
    summary.insert(0, "rank_nested", np.arange(1, len(summary) + 1))

    procedure = nested["procedure"]
    best_original = summary.sort_values("rank_cv").iloc[0]
    report = {
        "phase": "Fase 1 — CV aninhada da Família A",
        "protocol": {
            "outer": "os mesmos 15 folds da CV 5 x 3 da Fase 0 (716 exemplos)",
            "inner": f"CV {NESTED_INNER_SPLITS}-fold no treino de cada fold externo, estratificada por classe x fonte e agrupada por quase-duplicatas",
            "selection_inside_inner": "configuração de maior F1-macro médio interno por combinação (desempate: ROC-AUC e ordem da grade)",
            "validation_split_used_for_selection": False,
            "test_set_used": False,
            "reference": "Varma & Simon (2006); Cawley & Talbot (2010)",
        },
        "original_cv_best_classic": {
            "model": best_original["model"],
            "original_cv_f1_macro_mean": round(float(best_original["cv_f1_macro_mean"]), 4),
            "nested_cv_f1_macro_mean": round(float(best_original["nested_f1_macro_mean"]), 4),
            "nested_f1_macro_std": round(float(best_original["nested_f1_macro_std"]), 4),
            "optimism_gap": round(float(best_original["optimism_gap"]), 4),
            "rank_nested": int(best_original["rank_nested"]),
        },
        "nested_best_combination": {
            "model": summary.iloc[0]["model"],
            "nested_cv_f1_macro_mean": round(float(summary.iloc[0]["nested_f1_macro_mean"]), 4),
            "nested_f1_macro_std": round(float(summary.iloc[0]["nested_f1_macro_std"]), 4),
            "n_tied_with_best": int(summary["nested_tied_with_best"].sum()),
        },
        "full_procedure_estimate": {
            "description": "combinação e hiperparâmetros escolhidos dentro de cada fold externo; estima o desempenho de 'rodar a Fase 1 e ficar com o vencedor'",
            "f1_macro_mean": round(float(procedure["f1_macro"].mean()), 4),
            "f1_macro_std": round(float(procedure["f1_macro"].std(ddof=1)), 4),
            "selection_counts": procedure["selected_model"].value_counts().to_dict(),
            "naive_estimate_max_original_cv_mean": round(float(summary["cv_f1_macro_mean"].max()), 4),
            "selection_optimism": round(float(summary["cv_f1_macro_mean"].max() - procedure["f1_macro"].mean()), 4),
        },
        "optimism_gap_across_26": {
            "mean": round(float(summary["optimism_gap"].mean()), 4),
            "median": round(float(summary["optimism_gap"].median()), 4),
            "min": round(float(summary["optimism_gap"].min()), 4),
            "max": round(float(summary["optimism_gap"].max()), 4),
            "n_significant_holm": int((summary["gap_p_holm"] < 0.05).sum()),
        },
        "spearman_rank_original_vs_nested": round(
            float(summary[["cv_f1_macro_mean", "nested_f1_macro_mean"]].corr(method="spearman").iloc[0, 1]), 4
        ),
    }
    return summary, report


# =============================================================================
# 3. Família B — CV aninhada de multilingual-E5 + Regressão Logística
# =============================================================================
def run_nested_cv_frozen_e5(
    df_full: pd.DataFrame,
    folds: list[dict[str, Any]],
    n_inner_splits: int = NESTED_INNER_SPLITS,
    random_state: int = SEED,
) -> pd.DataFrame:
    """
    CV aninhada do `multilingual-E5 + Regressão Logística`: o C é escolhido numa CV interna do
    treino de cada fold externo (grade `FAMILY_B_LOGREG_C_GRID`). Os embeddings congelados não
    dependem dos rótulos, então são extraídos uma vez para os 716 textos (cache da Fase 2).
    """
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    from src.data import near_duplicate_groups
    from src.train_encoder import extract_frozen_embeddings

    texts = df_full[TEXT_COL].astype(str).tolist()
    y = df_full[LABEL_COL].to_numpy(dtype=int)
    sources = df_full[SOURCE_COL].astype(str).to_numpy()
    strat = np.array([f"{label}_{source}" for label, source in zip(y, sources)])
    groups = near_duplicate_groups(texts)
    X, _ = extract_frozen_embeddings("e5_base", texts, ids=df_full[ID_COL].astype(str).tolist())

    def fit_eval(X_tr, y_tr, X_ev, y_ev, c_val):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf = LogisticRegression(C=c_val, max_iter=5000, random_state=SEED).fit(X_tr, y_tr)
        return clf.predict(X_ev).astype(int), clf.predict_proba(X_ev)[:, 1]

    rows = []
    for fold in folds:
        tr_idx, va_idx = np.asarray(fold["train_indices"]), np.asarray(fold["val_indices"])
        inner_folds = make_inner_folds(strat[tr_idx], groups[tr_idx], n_inner_splits, random_state + int(fold["fold_id"]))
        inner_scores = []
        for c_order, c_val in enumerate(FAMILY_B_LOGREG_C_GRID):
            f1s, rocs = [], []
            for itr, iva in inner_folds:
                y_pred, y_prob = fit_eval(X[tr_idx][itr], y[tr_idx][itr], X[tr_idx][iva], y[tr_idx][iva], c_val)
                m = compute_metrics(y[tr_idx][iva], y_pred, y_prob)
                f1s.append(m["f1_macro"])
                rocs.append(m["roc_auc"])
            inner_scores.append((np.mean(f1s), np.mean(rocs), -c_order, c_val))
        best_c = max(inner_scores)[3]
        y_pred, y_prob = fit_eval(X[tr_idx], y[tr_idx], X[va_idx], y[va_idx], best_c)
        rows.append(
            {
                "model_key": "e5_base",
                "model": "multilingual-E5 + Regressão Logística",
                "repeat": fold["repeat"],
                "fold": fold["fold"],
                "chosen_C": best_c,
                "inner_f1_macro": float(max(inner_scores)[0]),
                "n_train": len(tr_idx),
                "n_val": len(va_idx),
                **compute_metrics(y[va_idx], y_pred, y_prob),
                **_source_f1(y[va_idx], y_pred, sources[va_idx]),
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# 4. Família B — CV aninhada do SetFit (requer GPU)
# =============================================================================
def run_nested_cv_setfit(
    df_full: pd.DataFrame,
    folds: list[dict[str, Any]],
    n_inner_splits: int = NESTED_INNER_SPLITS,
    random_state: int = SEED,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    CV aninhada do SetFit com a mesma grade da Fase 2 (`num_iterations` x `C` de `SETFIT_CONFIG`).

    Em cada fold externo, para cada fold interno e cada `num_iterations`, o corpo contrastivo é
    treinado UMA vez no treino interno e as cabeças `LogisticRegression` com todos os `C` são
    ajustadas sobre os mesmos embeddings — exatamente como a busca da Fase 2 na validação fixa.
    Vence a configuração de maior F1-macro interno médio (desempate: ROC-AUC e ordem da grade).
    Ela é então treinada no treino externo (seed `SEED + fold_id`, a mesma da CV original) e
    avaliada no fold externo. Se a configuração escolhida for a mesma da validação fixa, a
    execução da CV original (cache da Fase 2) é reaproveitada: são os mesmos dados, a mesma
    configuração e a mesma seed.

    Cada fold externo concluído é gravado em `PHASE2_SETFIT_NESTED_CACHE_DIR` (retomável).
    """
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    from src.config import PHASE2_SETFIT_NESTED_CACHE_DIR, SETFIT_CONFIG
    from src.data import near_duplicate_groups
    from src.train_encoder import _load_runs_cache, fit_and_eval_setfit_single

    PHASE2_SETFIT_NESTED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    texts = df_full[TEXT_COL].astype(str).to_numpy()
    y = df_full[LABEL_COL].to_numpy(dtype=int)
    sources = df_full[SOURCE_COL].astype(str).to_numpy()
    strat = np.array([f"{label}_{source}" for label, source in zip(y, sources)])
    groups = near_duplicate_groups(texts.tolist())
    iter_grid = list(SETFIT_CONFIG["num_iterations_grid"])
    c_grid = list(SETFIT_CONFIG["head_C_grid"])
    phase2_setfit_cache = _load_runs_cache().get("setfit", {})

    def heads(X_tr, y_tr, X_ev, y_ev):
        out = {}
        for c_val in c_grid:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                clf = LogisticRegression(C=c_val, max_iter=5000, random_state=random_state).fit(X_tr, y_tr)
            out[c_val] = compute_metrics(y_ev, clf.predict(X_ev).astype(int), clf.predict_proba(X_ev)[:, 1])
        return out

    inner_rows, outer_rows = [], []
    for fold in folds:
        fid = int(fold["fold_id"])
        cache_file = PHASE2_SETFIT_NESTED_CACHE_DIR / f"outer_{fid:02d}.json"
        if cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            t0 = time.perf_counter()
            tr_idx, va_idx = np.asarray(fold["train_indices"]), np.asarray(fold["val_indices"])
            inner_folds = make_inner_folds(strat[tr_idx], groups[tr_idx], n_inner_splits, random_state=random_state + fid)

            # 4.1 Busca interna: um corpo por (fold interno, num_iterations); todas as cabeças sobre ele
            f_inner = []
            for inner_id, (itr, iva) in enumerate(inner_folds):
                for n_iter in iter_grid:
                    body = fit_and_eval_setfit_single(
                        texts[tr_idx][itr].tolist(), y[tr_idx][itr],
                        texts[tr_idx][iva].tolist(), y[tr_idx][iva],
                        num_iterations=n_iter, head_C=1.0,
                        seed=random_state + 100 * fid + inner_id,
                    )
                    for c_val, m in heads(body["X_tr_emb"], y[tr_idx][itr], body["X_ev_emb"], y[tr_idx][iva]).items():
                        f_inner.append({
                            "outer_fold_id": fid, "inner_fold": inner_id + 1,
                            "num_iterations": n_iter, "C": c_val,
                            "config_id": iter_grid.index(n_iter) * len(c_grid) + c_grid.index(c_val),
                            "f1_macro": m["f1_macro"], "roc_auc": m["roc_auc"],
                            "body_time_s": body["body_time_s"],
                        })
            agg = (
                pd.DataFrame(f_inner)
                .groupby(["num_iterations", "C", "config_id"], as_index=False)
                .agg(inner_f1_macro=("f1_macro", "mean"), inner_roc_auc=("roc_auc", "mean"))
                .sort_values(["inner_f1_macro", "inner_roc_auc", "config_id"], ascending=[False, False, True], kind="mergesort")
            )
            best = agg.iloc[0]
            n_iter, c_val = int(best["num_iterations"]), float(best["C"])

            # 4.2 Reajuste no treino externo (reaproveita a CV original se a configuração coincidir)
            orig_key = f"cv_r{fold['repeat']}_f{fold['fold']}_iter{n_iter}_C{c_val}"
            if orig_key in phase2_setfit_cache:
                metrics = phase2_setfit_cache[orig_key]["metrics"]
                y_pred = np.asarray(phase2_setfit_cache[orig_key]["y_pred"], dtype=int)
                reused = True
            else:
                out = fit_and_eval_setfit_single(
                    texts[tr_idx].tolist(), y[tr_idx], texts[va_idx].tolist(), y[va_idx],
                    num_iterations=n_iter, head_C=c_val, seed=SEED + fid,
                )
                metrics, y_pred, reused = out["metrics"], out["y_pred"], False
            cached = {
                "inner": f_inner,
                "outer": {
                    "model_key": "setfit_e5",
                    "model": "SetFit (multilingual-E5)",
                    "outer_fold_id": fid,
                    "repeat": fold["repeat"],
                    "fold": fold["fold"],
                    "chosen_num_iterations": n_iter,
                    "chosen_C": c_val,
                    "inner_f1_macro": float(best["inner_f1_macro"]),
                    "reused_original_cv_run": reused,
                    "n_train": len(tr_idx),
                    "n_val": len(va_idx),
                    **{k: float(v) for k, v in metrics.items()},
                    **_source_f1(y[va_idx], np.asarray(y_pred, dtype=int), sources[va_idx]),
                    "elapsed_s": time.perf_counter() - t0,
                },
            }
            cache_file.write_text(json.dumps(cached, indent=1, ensure_ascii=False), encoding="utf-8")
            if verbose:
                o = cached["outer"]
                print(
                    f"[SetFit aninhado] repetição {fold['repeat']} · fold {fold['fold']}: "
                    f"num_iterations={n_iter}, C={c_val} | F1 externo = {o['f1_macro']:.4f} "
                    f"({o['elapsed_s']:.0f} s{', reaproveitado' if reused else ''})",
                    flush=True,
                )
        inner_rows.extend(cached["inner"])
        outer_rows.append(cached["outer"])
    return {"inner": pd.DataFrame(inner_rows), "outer": pd.DataFrame(outer_rows)}


def summarize_nested_setfit(outer: pd.DataFrame) -> dict[str, Any]:
    original = pd.read_csv(PHASE2_CV_FOLDS_FILE)
    original = original[original["model_key"] == "setfit_e5"]
    paired = original.merge(outer, on=["repeat", "fold"], suffixes=("_orig", "_nested"))
    _, p_value = corrected_resampled_ttest(
        paired["f1_macro_orig"], paired["f1_macro_nested"], paired["n_train_orig"].mean(), paired["n_val_orig"].mean()
    )
    configs = outer.apply(lambda r: f"num_iterations={int(r['chosen_num_iterations'])}, C={r['chosen_C']}", axis=1)
    return {
        "n_outer_folds": int(len(outer)),
        "original_cv_f1_macro_mean": round(float(original["f1_macro"].mean()), 4),
        "original_cv_f1_macro_std": round(float(original["f1_macro"].std(ddof=1)), 4),
        "nested_cv_f1_macro_mean": round(float(outer["f1_macro"].mean()), 4),
        "nested_cv_f1_macro_std": round(float(outer["f1_macro"].std(ddof=1)), 4),
        "optimism_gap": round(float(original["f1_macro"].mean() - outer["f1_macro"].mean()), 4),
        "gap_p_value_corrected_t": round(float(p_value), 4),
        "chosen_config_counts": configs.value_counts().to_dict(),
        "val_selected_config": "num_iterations=2, C=10.0",
        "n_outer_runs_reused_from_original_cv": int(outer["reused_original_cv_run"].sum()),
    }


def run_nested_cv_setfit_pipeline(verbose: bool = True) -> dict[str, Any]:
    """Executa (ou retoma) a CV aninhada do SetFit e acrescenta o resumo ao relatório aninhado."""
    from src.config import PHASE2_SETFIT_NESTED_FILE, PHASE2_SETFIT_NESTED_INNER_FILE
    from src.data import load_splits

    splits = load_splits(include_test=False)
    df_full = build_full_train(splits)
    out = run_nested_cv_setfit(df_full, splits["cv_folds"]["folds_on_716"], verbose=verbose)
    out["inner"].to_csv(PHASE2_SETFIT_NESTED_INNER_FILE, index=False, encoding="utf-8", float_format="%.6f")
    out["outer"].to_csv(PHASE2_SETFIT_NESTED_FILE, index=False, encoding="utf-8", float_format="%.6f")
    summary = summarize_nested_setfit(out["outer"])
    report = json.loads(PHASE1_NESTED_REPORT_FILE.read_text(encoding="utf-8")) if PHASE1_NESTED_REPORT_FILE.exists() else {}
    report["family_b_setfit"] = summary
    PHASE1_NESTED_REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return {**out, "summary": summary}


# =============================================================================
# 5. Pipeline
# =============================================================================
def run_nested_cv_pipeline(include_family_b: bool = True, verbose: bool = True) -> dict[str, Any]:
    from src.data import load_splits

    splits = load_splits(include_test=False)
    df_full = build_full_train(splits)
    folds = splits["cv_folds"]["folds_on_716"]

    nested = run_nested_cv_family_a(df_full, folds, verbose=verbose)
    summary, report = summarize_nested_family_a(nested)

    nested["inner"].to_csv(PHASE1_NESTED_INNER_FILE, index=False, encoding="utf-8", float_format="%.6f")
    outer_out = nested["outer"].merge(
        nested["procedure"][["outer_fold_id", "selected_model"]], on="outer_fold_id", how="left"
    )
    outer_out.to_csv(PHASE1_NESTED_FOLDS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    summary.to_csv(PHASE1_NESTED_RESULTS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    nested["procedure"].to_csv(
        PHASE1_NESTED_FOLDS_FILE.with_name("phase1_nested_full_procedure.csv"), index=False, encoding="utf-8", float_format="%.6f"
    )

    if include_family_b:
        e5 = run_nested_cv_frozen_e5(df_full, folds)
        e5.to_csv(PHASE2_NESTED_RESULTS_FILE, index=False, encoding="utf-8", float_format="%.6f")
        original_b = pd.read_csv(PHASE2_CV_FOLDS_FILE)
        original_b = original_b[original_b["model_key"] == "e5_base"]
        paired = original_b.merge(e5, on=["repeat", "fold"], suffixes=("_orig", "_nested"))
        t_stat, p_value = corrected_resampled_ttest(
            paired["f1_macro_orig"], paired["f1_macro_nested"], paired["n_train_orig"].mean(), paired["n_val_orig"].mean()
        )
        report["family_b_e5_logreg"] = {
            "original_cv_f1_macro_mean": round(float(original_b["f1_macro"].mean()), 4),
            "original_cv_f1_macro_std": round(float(original_b["f1_macro"].std(ddof=1)), 4),
            "nested_cv_f1_macro_mean": round(float(e5["f1_macro"].mean()), 4),
            "nested_cv_f1_macro_std": round(float(e5["f1_macro"].std(ddof=1)), 4),
            "optimism_gap": round(float(original_b["f1_macro"].mean() - e5["f1_macro"].mean()), 4),
            "gap_p_value_corrected_t": round(p_value, 4),
            "chosen_C_counts": {str(k): int(v) for k, v in e5["chosen_C"].value_counts().items()},
            "val_selected_C": 10.0,
        }

    # Preserva o resumo do SetFit (gerado à parte, em GPU, por `run_nested_cv_setfit_pipeline`)
    if PHASE1_NESTED_REPORT_FILE.exists():
        previous = json.loads(PHASE1_NESTED_REPORT_FILE.read_text(encoding="utf-8"))
        if "family_b_setfit" in previous:
            report["family_b_setfit"] = previous["family_b_setfit"]
    with open(PHASE1_NESTED_REPORT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return {"nested": nested, "summary": summary, "report": report}


if __name__ == "__main__":
    import sys

    if "--setfit" in sys.argv:  # CV aninhada do SetFit (GPU, ~1 h; retomável)
        out_sf = run_nested_cv_setfit_pipeline()
        print(json.dumps(out_sf["summary"], indent=2, ensure_ascii=False))
        sys.exit(0)
    out = run_nested_cv_pipeline()
    cols = ["rank_nested", "rank_cv", "model", "cv_f1_macro_mean", "nested_f1_macro_mean", "nested_f1_macro_std",
            "optimism_gap", "gap_p_holm", "most_chosen_params", "most_chosen_share", "nested_tied_with_best"]
    print(out["summary"][cols].round(4).to_string(index=False))
    print(json.dumps(out["report"], indent=2, ensure_ascii=False))
