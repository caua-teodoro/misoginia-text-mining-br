"""
Fase 6 (complementar)

Os modelos que classificam a base própria
seguem a receita da Fase 2 (lr 2e-5, AdamW, warmup 10%, decaimento linear planejado para 10
épocas, clipping 1,0, `max_length` 160), com três diferenças:
  1. texto em minúsculas e sem o marcador `url`;
  2. 4 épocas fixas, sem early stopping (pesos do fim da 4ª época);
  3. ensemble de 3 seeds (42, 100, 2024), com média das probabilidades e limiar 0,5.

Este módulo avalia essa receita como mais um candidato, no mesmo protocolo dos encoders:
treino 572 -> validação 144 (Fase 2) e teste 180 (Fase 5), com IC por bootstrap e bootstrap
pareado + McNemar com Holm. As saídas são arquivos próprios (`phase6_*`): nada das Fases 2 e 5
é sobrescrito.

Ressalvas:
  * o teste já foi usado na Fase 5 para escolher o modelo; aqui é análise complementar e não
    reabre a escolha;
  * as 4 épocas são a mediana da melhor época na validação (Fase 2), então o F1 de validação
    destes candidatos é levemente otimista;
  * os modelos aplicados à base própria foram treinados com os 896 textos; os daqui, com 572.

Opcional: `bertabaporu_ens3_original`, o ensemble das 3 seeds do BERTabaporu com a receita
ORIGINAL (early stopping, texto como publicado). Separa o efeito do ensemble do efeito da receita.
"""

from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    APP_RECIPE_CANDIDATES,
    APP_RECIPE_CHECKPOINTS_DIR,
    APP_RECIPE_EPOCHS,
    APP_RECIPE_LR,
    CONFIDENCE_COL,
    ENCODER_MAX_EPOCHS,
    FAMILY_C_MODELS,
    ID_COL,
    LABEL_COL,
    METRICS_DIR,
    PHASE2_SEEDS_FILE,
    PHASE2_VAL_PREDICTIONS_FILE,
    PHASE5_TEST_PREDICTIONS_FILE,
    PHASE5_TEST_RESULTS_FILE,
    PHASE6_CACHE_FILE,
    PHASE6_PAIRWISE_FILE,
    PHASE6_REPORT_FILE,
    PHASE6_RESULTS_FILE,
    PHASE6_SEEDS_FILE,
    PHASE6_TEST_PREDICTIONS_FILE,
    SEED,
    SOURCE_COL,
    TEXT_COL,
    TRANSFORMER_SEEDS,
    ensure_directories,
)
from src.data import load_splits
from src.evaluate import (
    bootstrap_f1_macro_ci,
    compute_metrics,
    holm_correction,
    mcnemar_test,
    paired_bootstrap_f1_macro,
)

RE_URL_MARKER = re.compile(r"\burl\b", flags=re.IGNORECASE)


def to_application_text(text: str) -> str:
    """Mesmo formato da aplicação (`misobr_to_model_text`): minúsculas e sem o marcador `url`."""
    return re.sub(r"\s+", " ", RE_URL_MARKER.sub(" ", str(text))).strip().lower()


def _load_cache() -> dict[str, Any]:
    return json.loads(PHASE6_CACHE_FILE.read_text(encoding="utf-8")) if PHASE6_CACHE_FILE.exists() else {}


def _save_cache(cache: dict[str, Any]) -> None:
    PHASE6_CACHE_FILE.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")


def _subgroups(y: np.ndarray, pred: np.ndarray, sources: np.ndarray, conf: np.ndarray) -> dict[str, float]:
    """F1-macro por fonte e por confiança do rótulo, com os mesmos nomes de coluna da Fase 5."""
    out: dict[str, float] = {}
    for arr, value, key in ((sources, "twitter", "twitter"), (sources, "olid-br", "olid"),
                            (conf, "unanimous", "unanimous"), (conf, "majority", "majority")):
        m = arr == value
        out[f"f1_macro_{key}"] = compute_metrics(y[m], pred[m])["f1_macro"] if m.any() else float("nan")
    return out


# =============================================================================
# 1. Candidatos com a receita de aplicação
# =============================================================================
def _run_app_candidate(
    key: str,
    spec: dict[str, Any],
    texts: dict[str, list[str]],
    y: dict[str, np.ndarray],
    cache: dict[str, Any],
    verbose: bool,
) -> list[dict[str, Any]]:
    """Treina (ou lê do cache) as 3 seeds de um candidato e devolve as probabilidades por seed."""
    from src.train_encoder import fine_tune_single_encoder, predict_with_saved_encoder

    cfg = FAMILY_C_MODELS[spec["base"]]
    runs = []
    for seed in TRANSFORMER_SEEDS:
        ck = f"{key}__seed_{seed}"
        if ck not in cache:
            ckpt = APP_RECIPE_CHECKPOINTS_DIR / key / f"seed_{seed}"
            if verbose:
                print(f"[Fase 6] {spec['label']} | seed={seed} | {APP_RECIPE_EPOCHS} épocas fixas...")
            out = fine_tune_single_encoder(
                hf_id=cfg["hf_id"],
                texts_train=texts["train"], y_train=y["train"],
                texts_val=texts["val"], y_val=y["val"],
                learning_rate=APP_RECIPE_LR,
                seed=seed,
                batch_size=int(cfg["batch_size"]),
                grad_accum=int(cfg["grad_accum"]),
                gradient_checkpointing=bool(cfg["gradient_checkpointing"]),
                max_epochs=ENCODER_MAX_EPOCHS,      # escalonamento planejado para 10 épocas, como na aplicação
                fixed_epochs=APP_RECIPE_EPOCHS,
                save_dir=ckpt,
            )
            te = predict_with_saved_encoder(ckpt, texts["test"])
            cache[ck] = {
                "val_prob": out["y_prob"],
                "test_prob": te["y_prob"].tolist(),
                "epoch_history": out["epoch_history"],
                "train_time_s": float(out["train_time_s"]),
                "test_infer_s": float(te["infer_s"]),
            }
            _save_cache(cache)
        c = cache[ck]
        runs.append({"seed": seed, "val_prob": np.asarray(c["val_prob"], float),
                     "test_prob": np.asarray(c["test_prob"], float),
                     "train_time_s": c["train_time_s"], "test_infer_s": c["test_infer_s"],
                     "epoch_history": c["epoch_history"]})
    return runs


# =============================================================================
# 2. Ablação opcional: ensemble do BERTabaporu com a receita ORIGINAL
# =============================================================================
def _run_original_bertabaporu_ensemble(splits: dict[str, pd.DataFrame], cache: dict[str, Any],
                                       verbose: bool) -> list[dict[str, Any]]:
    """
    Validação: predições das 3 seeds já gravadas na Fase 2. Teste: a seed 42 vem do cache da
    Fase 5; as seeds 100 e 2024 são treinadas como na Fase 5 (early stopping até a melhor época
    da Fase 2, texto como publicado).
    """
    from src.evaluate import _ensure_encoder_checkpoint_and_predict_test

    p2_seeds = pd.read_csv(PHASE2_SEEDS_FILE)
    p2_val = pd.read_csv(PHASE2_VAL_PREDICTIONS_FILE, dtype={ID_COL: str})
    p2_val = p2_val[p2_val["model_key"] == "bertabaporu"]
    p5_cache_file = METRICS_DIR / "phase5_runs_cache.json"
    p5_cache = json.loads(p5_cache_file.read_text(encoding="utf-8")) if p5_cache_file.exists() else {}
    val_ids = splits["val"][ID_COL].astype(str).to_numpy()

    runs = []
    for seed in TRANSFORMER_SEEDS:
        row = p2_seeds[(p2_seeds["model_key"] == "bertabaporu") & (p2_seeds["seed"] == seed)].iloc[0]
        val_prob = p2_val[p2_val["seed"] == seed].set_index(ID_COL).loc[val_ids, "y_prob"].to_numpy(float)
        p5_key = f"encoder_test__bertabaporu__seed_{seed}"
        ck = f"bertabaporu_original__seed_{seed}"
        if p5_key in p5_cache:
            test_prob, infer_s = np.asarray(p5_cache[p5_key]["y_prob"], float), float(p5_cache[p5_key]["infer_s"])
        else:
            if ck not in cache:
                out = _ensure_encoder_checkpoint_and_predict_test(
                    model_key="bertabaporu",
                    learning_rate=float(json.loads(row["params"])["learning_rate"]),
                    seed=int(seed),
                    target_best_epoch=int(row["best_epoch"]),
                    df_train=splits["train"], df_val=splits["val"], df_test=splits["test"],
                    verbose=verbose,
                )
                cache[ck] = {"test_prob": out["y_prob"].tolist(), "test_infer_s": float(out["infer_s"])}
                _save_cache(cache)
            test_prob, infer_s = np.asarray(cache[ck]["test_prob"], float), float(cache[ck]["test_infer_s"])
        runs.append({"seed": seed, "val_prob": val_prob, "test_prob": test_prob,
                     "train_time_s": float(row["train_time_s"]), "test_infer_s": infer_s,
                     "best_epoch": int(row["best_epoch"])})
    return runs


# =============================================================================
# 3. Pipeline
# =============================================================================
def run_phase6_pipeline(include_original_ensemble: bool = True, verbose: bool = True) -> dict[str, Any]:
    ensure_directories()
    splits = load_splits(include_test=True)
    df_val, df_test = splits["val"], splits["test"]

    texts = {s: [to_application_text(t) for t in splits[s][TEXT_COL].astype(str)] for s in ("train", "val", "test")}
    y = {s: splits[s][LABEL_COL].to_numpy(dtype=int) for s in ("train", "val", "test")}
    test_ids = df_test[ID_COL].astype(str).to_numpy()
    src_val, conf_val = df_val[SOURCE_COL].astype(str).to_numpy(), df_val[CONFIDENCE_COL].astype(str).to_numpy()
    src_te, conf_te = df_test[SOURCE_COL].astype(str).to_numpy(), df_test[CONFIDENCE_COL].astype(str).to_numpy()

    cache = _load_cache()
    candidates: dict[str, tuple[str, list[dict[str, Any]], str]] = {}
    for key, spec in APP_RECIPE_CANDIDATES.items():
        candidates[key] = (spec["label"], _run_app_candidate(key, spec, texts, y, cache, verbose),
                           f"receita de aplicação: minúsculas, sem `url`, {APP_RECIPE_EPOCHS} épocas fixas")
    if include_original_ensemble:
        candidates["bertabaporu_ens3_original"] = (
            "BERTabaporu · 3 seeds, receita original",
            _run_original_bertabaporu_ensemble(splits, cache, verbose),
            "ablação: ensemble das 3 seeds com early stopping e texto como publicado",
        )

    seed_rows, result_rows, pred_frames = [], [], []
    pred_map: dict[str, np.ndarray] = {}
    for key, (label, runs, note) in candidates.items():
        test_f1_seeds = []
        for r in runs:
            vp, tp = (r["val_prob"] >= 0.5).astype(int), (r["test_prob"] >= 0.5).astype(int)
            m_val, m_te = compute_metrics(y["val"], vp, r["val_prob"]), compute_metrics(y["test"], tp, r["test_prob"])
            test_f1_seeds.append(m_te["f1_macro"])
            seed_rows.append({
                "model_key": key, "model": label, "seed": r["seed"],
                "epoch_saved": r.get("best_epoch", APP_RECIPE_EPOCHS),
                **{f"val_{k}": v for k, v in m_val.items()},
                **{f"test_{k}": v for k, v in m_te.items()},
                **{f"test_{k}": v for k, v in _subgroups(y["test"], tp, src_te, conf_te).items()},
                "train_time_s": r["train_time_s"],
            })
        val_prob = np.mean([r["val_prob"] for r in runs], axis=0)
        test_prob = np.mean([r["test_prob"] for r in runs], axis=0)
        val_pred, test_pred = (val_prob >= 0.5).astype(int), (test_prob >= 0.5).astype(int)
        m_val = compute_metrics(y["val"], val_pred, val_prob)
        m_te = compute_metrics(y["test"], test_pred, test_prob)
        ci = bootstrap_f1_macro_ci(y["test"], test_pred, random_state=SEED)
        result_rows.append({
            "origem": "Fase 6", "model_type": "ensemble", "model_key": key, "model": label,
            "val_f1_macro": m_val["f1_macro"],
            **{f"val_{k}": v for k, v in _subgroups(y["val"], val_pred, src_val, conf_val).items()},
            "f1_macro": m_te["f1_macro"], "f1_macro_ci_low": ci["ci_low"], "f1_macro_ci_high": ci["ci_high"],
            "f1_macro_seed_mean": float(np.mean(test_f1_seeds)),
            "f1_macro_seed_std": float(np.std(test_f1_seeds, ddof=1)),
            **{k: m_te[k] for k in ("precision_pos", "recall_pos", "f1_pos", "pr_auc", "roc_auc")},
            **_subgroups(y["test"], test_pred, src_te, conf_te),
            "train_time_s": float(sum(r["train_time_s"] for r in runs)),
            "latency_ms_per_1k": float(sum(r["test_infer_s"] for r in runs)) / len(test_ids) * 1e6,
            "notes": note,
        })
        pred_map[key] = test_pred
        pred_frames.append(pd.DataFrame({"model_key": key, "model": label, ID_COL: test_ids, "y_true": y["test"],
                                         "y_pred": test_pred, "y_prob": test_prob}))

    # Referências da Fase 5 (lidas, não recalculadas): lado a lado na mesma tabela
    ref_keys = ["bertabaporu", "bertimbau_large", "bertimbau_large_ens3"]
    p5_res = pd.read_csv(PHASE5_TEST_RESULTS_FILE)
    p5_ref = p5_res[p5_res["model_key"].isin(ref_keys)].assign(origem="Fase 5")
    p5_preds = pd.read_csv(PHASE5_TEST_PREDICTIONS_FILE, dtype={ID_COL: str})
    for k in ref_keys:
        pred_map[k] = p5_preds[p5_preds["model_key"] == k].set_index(ID_COL).loc[test_ids, "y_pred_scored"].to_numpy(int)
    name_map = {**dict(zip(p5_ref["model_key"], p5_ref["model"])), **{k: v[0] for k, v in candidates.items()}}

    # Comparações pareadas no teste — todas exploratórias (o teste já foi usado na Fase 5)
    pairs = [
        ("bertabaporu_app", "bertabaporu"),                    # receita de aplicação vs. seed 42 da Fase 5
        ("bertimbau_large_app", "bertimbau_large_ens3"),       # minúsculas vs. com maiúsculas (ambos ensembles)
        ("bertimbau_large_app", "bertabaporu_app"),            # os dois modelos aplicados à base própria
    ]
    if include_original_ensemble:
        pairs += [
            ("bertabaporu_ens3_original", "bertabaporu"),      # efeito só do ensemble
            ("bertabaporu_app", "bertabaporu_ens3_original"),  # efeito só da receita (com ensemble nos dois)
        ]
    pair_rows = []
    for a, b in pairs:
        boot = paired_bootstrap_f1_macro(y["test"], pred_map[a], pred_map[b], random_state=SEED)
        mcn = mcnemar_test(y["test"], pred_map[a], pred_map[b])
        pair_rows.append({
            "model_a_key": a, "model_a": name_map[a], "model_b_key": b, "model_b": name_map[b],
            "f1_a": compute_metrics(y["test"], pred_map[a])["f1_macro"],
            "f1_b": compute_metrics(y["test"], pred_map[b])["f1_macro"],
            "diff_f1_macro": boot["diff"], "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
            "p_bootstrap": boot["p_value"],
            "mcnemar_a_right_b_wrong": mcn["n_a_right_b_wrong"], "mcnemar_a_wrong_b_right": mcn["n_a_wrong_b_right"],
            "p_mcnemar": float(mcn["p_value"]),
        })
    pairwise_df = pd.DataFrame(pair_rows)
    for col in ("p_bootstrap", "p_mcnemar"):
        pairwise_df[f"{col}_holm"] = holm_correction(pairwise_df[col].to_numpy())
    pairwise_df["significant_005_holm"] = (pairwise_df["p_bootstrap_holm"] < 0.05) & (pairwise_df["p_mcnemar_holm"] < 0.05)
    pairwise_df.insert(0, "analysis", "exploratória (teste já usado na Fase 5)")

    results_df = pd.concat([pd.DataFrame(result_rows), p5_ref], ignore_index=True, sort=False)
    seeds_df = pd.DataFrame(seed_rows)
    results_df.to_csv(PHASE6_RESULTS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    seeds_df.to_csv(PHASE6_SEEDS_FILE, index=False, encoding="utf-8", float_format="%.6f")
    pairwise_df.to_csv(PHASE6_PAIRWISE_FILE, index=False, encoding="utf-8", float_format="%.6f")
    pd.concat(pred_frames, ignore_index=True).to_csv(PHASE6_TEST_PREDICTIONS_FILE, index=False,
                                                     encoding="utf-8", float_format="%.6f")

    report = {
        "phase": "Fase 6 (complementar) — Receita de aplicação no protocolo do MISO-BR",
        "recipe": {"text": "minúsculas, sem o marcador url", "epochs": APP_RECIPE_EPOCHS,
                   "early_stopping": False, "schedule_epochs": ENCODER_MAX_EPOCHS, "learning_rate": APP_RECIPE_LR,
                   "seeds": TRANSFORMER_SEEDS, "ensemble": "média das probabilidades, limiar 0,5",
                   "train_size": int(len(y["train"]))},
        "caveats": [
            "O teste (180) já foi usado na Fase 5 para escolher o modelo; estes resultados não reabrem a escolha.",
            "As 4 épocas vieram da Fase 2 (mediana da melhor época na validação): o F1 de validação é levemente otimista.",
            "Os modelos aplicados à base própria foram treinados com 896 textos; aqui, com 572.",
            "Todas as comparações pareadas são exploratórias; Holm aplicado dentro deste grupo.",
        ],
        "results": json.loads(results_df.to_json(orient="records", force_ascii=False)),
        "pairwise": json.loads(pairwise_df.to_json(orient="records", force_ascii=False)),
    }
    PHASE6_REPORT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"results": results_df, "seeds": seeds_df, "pairwise": pairwise_df, "report": report}


if __name__ == "__main__":
    out = run_phase6_pipeline(verbose=True)
    cols = ["origem", "model", "val_f1_macro", "f1_macro", "f1_macro_ci_low", "f1_macro_ci_high",
            "f1_macro_seed_mean", "f1_macro_seed_std", "roc_auc", "f1_macro_twitter", "f1_macro_olid"]
    print(out["results"][[c for c in cols if c in out["results"]]].round(4).to_string(index=False))
    print(out["pairwise"][["model_a", "model_b", "diff_f1_macro", "p_bootstrap_holm", "p_mcnemar_holm"]].round(4).to_string(index=False))
