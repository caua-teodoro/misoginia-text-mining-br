"""
Testes automatizados do protocolo experimental (biblioteca padrão `unittest`).

Executar a partir da raiz do repositório:
    python -m unittest discover -s tests -v

Cobrem: integridade e isolamento dos splits, folds da CV (externos e internos da CV aninhada),
funções estatísticas, representação das respostas inválidas dos LLMs e a estrutura das saídas
da Fase 5 (ranking sem ensemble, testes confirmatórios pré-especificados). Nenhum teste chama
APIs, treina encoders ou lê o conjunto de teste além de ids, rótulos e fonte.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    ID_COL,
    LABEL_COL,
    METRICS_DIR,
    PHASE1_NESTED_REPORT_FILE,
    PHASE5_PAIRWISE_STATS_FILE,
    PHASE5_REPORT_FILE,
    PHASE5_TEST_PREDICTIONS_FILE,
    PHASE5_TEST_RESULTS_FILE,
    SOURCE_COL,
    TEST_SPLIT_FILE,
    TEXT_COL,
)
from src.evaluate import compute_metrics, holm_correction, mcnemar_test, paired_bootstrap_f1_macro  # noqa: E402


class TestSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.data import load_splits

        cls.splits = load_splits(include_test=False)
        cls.test = pd.read_csv(TEST_SPLIT_FILE, encoding="utf-8")

    def test_sizes(self):
        self.assertEqual(len(self.splits["train"]), 572)
        self.assertEqual(len(self.splits["val"]), 144)
        self.assertEqual(len(self.test), 180)

    def test_test_isolated_by_default(self):
        self.assertNotIn("test", self.splits)

    def test_no_id_overlap(self):
        tr = set(self.splits["train"][ID_COL].astype(str))
        va = set(self.splits["val"][ID_COL].astype(str))
        te = set(self.test[ID_COL].astype(str))
        self.assertFalse(tr & va)
        self.assertFalse(tr & te)
        self.assertFalse(va & te)

    def test_no_exact_text_overlap_with_test(self):
        norm = lambda s: s.astype(str).str.strip().str.lower()  # noqa: E731
        trval = set(norm(pd.concat([self.splits["train"][TEXT_COL], self.splits["val"][TEXT_COL]])))
        self.assertFalse(trval & set(norm(self.test[TEXT_COL])))

    def test_outer_folds_partition_716(self):
        folds = self.splits["cv_folds"]["folds_on_716"]
        self.assertEqual(len(folds), 15)
        for repeat in {f["repeat"] for f in folds}:
            val_idx = np.concatenate([f["val_indices"] for f in folds if f["repeat"] == repeat])
            self.assertEqual(sorted(val_idx.tolist()), list(range(716)))
        for f in folds:
            self.assertFalse(set(f["train_indices"]) & set(f["val_indices"]))


class TestNestedFolds(unittest.TestCase):
    def test_inner_folds_are_disjoint_grouped_and_cover(self):
        from src.nested_cv import make_inner_folds

        rng = np.random.default_rng(0)
        n = 300
        groups = rng.integers(0, 220, size=n)  # alguns grupos com várias linhas
        strat = np.array([f"{rng.integers(0, 2)}_{rng.integers(0, 2)}" for _ in range(n)])
        folds = make_inner_folds(strat, groups, n_splits=3, random_state=1)
        self.assertEqual(len(folds), 3)
        all_val = np.concatenate([va for _, va in folds])
        self.assertEqual(sorted(all_val.tolist()), list(range(n)))
        for tr, va in folds:
            self.assertFalse(set(tr) & set(va))
            self.assertFalse(set(groups[tr]) & set(groups[va]), "quase-duplicatas separadas entre treino e validação interna")

    def test_nested_report_does_not_use_val_or_test(self):
        rep = json.loads(PHASE1_NESTED_REPORT_FILE.read_text(encoding="utf-8"))
        self.assertFalse(rep["protocol"]["validation_split_used_for_selection"])
        self.assertFalse(rep["protocol"]["test_set_used"])
        fp = rep["full_procedure_estimate"]
        self.assertEqual(sum(fp["selection_counts"].values()), 15)


class TestStatistics(unittest.TestCase):
    def test_holm_known_values(self):
        np.testing.assert_allclose(holm_correction([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        np.testing.assert_allclose(holm_correction([0.5, 0.9]), [1.0, 1.0])
        self.assertEqual(len(holm_correction([])), 0)

    def test_compute_metrics_perfect_and_inverted(self):
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(compute_metrics(y, y)["f1_macro"], 1.0)
        self.assertAlmostEqual(compute_metrics(y, 1 - y)["f1_macro"], 0.0)

    def test_mcnemar_and_bootstrap_identical_models(self):
        y = np.array([0, 1] * 50)
        pred = y.copy()
        pred[:10] = 1 - pred[:10]
        self.assertEqual(mcnemar_test(y, pred, pred)["n_a_right_b_wrong"], 0)
        boot = paired_bootstrap_f1_macro(y, pred, pred, random_state=0)
        self.assertAlmostEqual(boot["diff"], 0.0)


class TestLLMInvalidResponses(unittest.TestCase):
    def test_invalid_responses_have_no_label(self):
        from src.llm import evaluate_run

        df_split = pd.DataFrame(
            {
                ID_COL: ["a", "b", "c", "d"],
                LABEL_COL: [1, 0, 1, 0],
                SOURCE_COL: ["twitter", "olid-br", "twitter", "olid-br"],
                "confidence_label": ["unanimous"] * 4,
            }
        )
        df_run = pd.DataFrame(
            {
                "id": ["a", "b", "c", "d"],
                "label": [1, 0, None, 0],
                "model_key": "gpt",
                "setting": "zero_shot",
                "served_model": "gpt-6.1-sol",
                "temperature_sent": None,
                "input_tokens": 10,
                "output_tokens": 2,
                "latency_s": 0.1,
            }
        )
        metrics, preds = evaluate_run(df_run, df_split)
        row_c = preds.set_index(ID_COL).loc["c"]
        self.assertTrue(pd.isna(row_c["y_pred"]), "resposta inválida não deve receber rótulo inventado")
        self.assertFalse(bool(row_c["valid"]))
        self.assertEqual(int(row_c["y_pred_scored"]), 0, "nas métricas, a inválida conta como erro")
        self.assertEqual(metrics["n_invalid"], 1)
        self.assertAlmostEqual(metrics["coverage"], 0.75)
        self.assertAlmostEqual(metrics["f1_macro_valid_only"], 1.0)
        self.assertLess(metrics["f1_macro"], 1.0)


@unittest.skipUnless(PHASE5_TEST_RESULTS_FILE.exists(), "Fase 5 ainda não executada")
class TestPhase5Outputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = pd.read_csv(PHASE5_TEST_RESULTS_FILE)
        cls.pairwise = pd.read_csv(PHASE5_PAIRWISE_STATS_FILE)
        cls.report = json.loads(PHASE5_REPORT_FILE.read_text(encoding="utf-8"))
        cls.preds = pd.read_csv(PHASE5_TEST_PREDICTIONS_FILE, dtype={ID_COL: str})

    def test_ranking_only_individual_models(self):
        ranked = self.results[self.results["rank_test"].notna()]
        self.assertTrue((ranked["model_type"] == "individual").all())
        self.assertTrue(self.results.loc[self.results["model_type"] != "individual", "rank_test"].isna().all())

    def test_ensemble_cost_is_sum_of_members(self):
        ens = self.results[self.results["model_type"] == "ensemble"].iloc[0]
        single = self.results[self.results["model_key"] == "bertimbau_large"].iloc[0]
        self.assertEqual(int(ens["n_inference_passes"]), 3)
        self.assertGreater(ens["latency_ms_per_1k"], 2.5 * single["latency_ms_per_1k"])
        self.assertGreater(ens["train_time_s"], 2.5 * single["train_time_s"])

    def test_confirmatory_tests_are_prespecified_champions(self):
        champs = set(self.report["protocol"]["family_champions_pre_specified"].values())
        conf = self.pairwise[self.pairwise["comparison_group"] == "family_champions"]
        self.assertEqual(len(conf), len(champs) * (len(champs) - 1) // 2)
        self.assertTrue(set(conf["model_a_key"]) | set(conf["model_b_key"]) <= champs)
        self.assertTrue(conf["analysis"].str.startswith("confirmatória").all())
        post_hoc = self.pairwise[self.pairwise["comparison_group"] == "test_leader_vs_all"]
        self.assertTrue(post_hoc["analysis"].str.startswith("exploratória").all())

    def test_val_scores_match_previous_phases(self):
        """O teste avalia exatamente as configurações escolhidas na validação (nada digitado à mão)."""
        from src.config import PHASE1_RESULTS_FILE, PHASE2_SEEDS_FILE, PHASE3_RESULTS_FILE

        res = self.results.set_index("model_key")
        p1 = pd.read_csv(PHASE1_RESULTS_FILE).set_index(["classifier", "representation"])
        for key, combo in (("nbsvm_tfidf_char", ("nbsvm", "tfidf_char")), ("logreg_tfidf_word_char", ("logreg", "tfidf_word_char"))):
            self.assertAlmostEqual(res.loc[key, "val_f1_macro"], p1.loc[combo, "val_f1_macro"], places=5)
            self.assertIn(p1.loc[combo, "params"], res.loc[key, "notes"])
        p2 = pd.read_csv(PHASE2_SEEDS_FILE)
        p2 = p2[p2["seed"] == 42].set_index("model_key")
        for key in ("e5_base", "setfit_e5", "bertimbau_large", "bertimbau_base", "bertabaporu"):
            self.assertAlmostEqual(res.loc[key, "val_f1_macro"], p2.loc[key, "val_f1_macro"], places=5)
        p3 = pd.read_csv(PHASE3_RESULTS_FILE).set_index(["model_key", "setting"])
        for key, combo in (("sabia_few_shot", ("sabia", "few_shot")), ("gpt_zero_shot", ("gpt", "zero_shot"))):
            self.assertAlmostEqual(res.loc[key, "val_f1_macro"], p3.loc[combo, "f1_macro"], places=5)

    def test_selection_flags(self):
        ms = self.report["model_selection"]
        self.assertTrue(ms["test_leader_individual"]["selected_on_test"])
        self.assertTrue(ms["a_priori_validation_choice"]["test_estimate_unbiased_by_selection"])
        self.assertEqual(ms["test_leader_individual"]["model_type"], "individual")

    def test_invalid_llm_predictions_are_missing(self):
        inv = self.preds[~self.preds["valid"].astype(bool)]
        self.assertTrue(inv["y_pred"].isna().all())
        n_inv = self.results.set_index("model_key")["n_invalid"]
        for key, g in self.preds.groupby("model_key"):
            self.assertEqual(int((~g["valid"].astype(bool)).sum()), int(n_inv[key]))


@unittest.skipUnless((METRICS_DIR / "phase2_setfit_nested_cv.csv").exists(), "CV aninhada do SetFit ainda não executada")
class TestSetFitNested(unittest.TestCase):
    def test_outer_folds_and_grid(self):
        from src.config import SETFIT_CONFIG

        outer = pd.read_csv(METRICS_DIR / "phase2_setfit_nested_cv.csv")
        inner = pd.read_csv(METRICS_DIR / "phase2_setfit_nested_inner_scores.csv")
        self.assertEqual(len(outer), 15)
        self.assertEqual(outer["outer_fold_id"].nunique(), 15)
        n_cfg = len(SETFIT_CONFIG["num_iterations_grid"]) * len(SETFIT_CONFIG["head_C_grid"])
        self.assertTrue((inner.groupby("outer_fold_id").size() == 3 * n_cfg).all())
        self.assertTrue(set(outer["chosen_num_iterations"]) <= set(SETFIT_CONFIG["num_iterations_grid"]))
        rep = json.loads(PHASE1_NESTED_REPORT_FILE.read_text(encoding="utf-8"))
        self.assertEqual(rep["family_b_setfit"]["n_outer_folds"], 15)


@unittest.skipUnless((METRICS_DIR / "phase5_error_manual_coding.csv").exists(), "codificação ainda não gerada")
class TestErrorCoding(unittest.TestCase):
    def test_every_error_text_is_coded(self):
        from src.error_coding import build_manual_coding

        coding = build_manual_coding()
        self.assertFalse(coding["category"].isna().any())
        self.assertTrue(set(coding["style"]) <= {"explícito", "sutil"})


class TestApplicationRecipe(unittest.TestCase):
    def test_text_matches_application_format(self):
        # Mesmo formato de `misobr_to_model_text`
        from src.application_recipe import to_application_text

        self.assertEqual(to_application_text("USER Que MULHER url burra URL"), "user que mulher burra")
        self.assertEqual(to_application_text("urls e curl ficam"), "urls e curl ficam")

    def test_fixed_epochs_out_of_range_is_rejected(self):
        try:
            from src.train_encoder import fine_tune_single_encoder
        except ImportError as exc:  # torch/transformers ausentes
            self.skipTest(str(exc))
        with self.assertRaises(ValueError):  # recusa antes de carregar qualquer modelo
            fine_tune_single_encoder("modelo-inexistente", [], np.array([]), [], np.array([]),
                                     learning_rate=2e-5, max_epochs=10, fixed_epochs=11)


@unittest.skipUnless((ROOT / "outputs" / "reproducibility_manifest.json").exists(), "manifesto ainda não gerado")
class TestManifest(unittest.TestCase):
    def test_splits_unchanged_since_manifest(self):
        from src.config import SPLITS_DIR
        from src.reproducibility import sha256_file

        manifest = json.loads((ROOT / "outputs" / "reproducibility_manifest.json").read_text(encoding="utf-8"))
        for name in ("train.csv", "val.csv", "test.csv", "cv_5x3_folds.json"):
            self.assertEqual(sha256_file(SPLITS_DIR / name), manifest["data"][name]["sha256"], name)


if __name__ == "__main__":
    unittest.main()
