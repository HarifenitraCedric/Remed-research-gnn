"""Tests minimaux des invariants nécessaires au mémoire."""

import sys
import unittest
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "03_pipeline_symbolique"))
sys.path.insert(0, str(ROOT / "05_api_deploiement"))

from atc_features import construire_matrice  # noqa: E402
from run_pipeline_reel import calculate_coverage  # noqa: E402


class CoverageTests(unittest.TestCase):
    def test_posology_duration_and_half_open_interval(self):
        frame = pd.DataFrame([
            {
                "date_achat": "2026-01-01 08:00:00",
                "quantity": 1,
                "duration_days": 0,
                "dose_morning": 1,
                "dose_noon": 0,
                "dose_evening": 0,
                "dose_night": 0,
            },
            {
                "date_achat": "2026-01-01 08:00:00",
                "quantity": 0,
                "duration_days": 0,
                "dose_morning": 0,
                "dose_noon": 0,
                "dose_evening": 0,
                "dose_night": 0,
            },
        ])
        result = calculate_coverage(frame)
        self.assertEqual(result.loc[0, "couverture_source"], "posologie_reelle")
        self.assertAlmostEqual(result.loc[0, "duree_couverture_jours"], 1.0)
        self.assertEqual(
            result.loc[0, "date_fin_reel"] - result.loc[0, "date_debut_reel"],
            pd.Timedelta(days=1),
        )
        self.assertEqual(result.loc[1, "couverture_source"], "default_30_days")
        self.assertEqual(result.loc[1, "duree_couverture_jours"], 30.0)


class FeatureTests(unittest.TestCase):
    def test_atc_features_are_deterministic_and_index_aligned(self):
        mapping = {"N02BE01": 0, "N02BE02": 1, "C10AA05": 2}
        matrix, vocab = construire_matrice(mapping)
        self.assertEqual(matrix.shape[0], 3)
        self.assertGreater(matrix.shape[1], 0)
        self.assertEqual(len(vocab), matrix.shape[1])
        self.assertGreater(float(matrix.std()), 0.0)
        self.assertTrue((matrix[0] == matrix[1]).any())


class ApiArtifactTests(unittest.TestCase):
    def test_deployment_artifacts_are_compatible(self):
        graph = ROOT / "05_api_deploiement" / "graphe_gnn_deploiement.pt"
        weights = ROOT / "05_api_deploiement" / "remed_gnn_weights.pt"
        mapping = ROOT / "05_api_deploiement" / "mappings_remed.json"
        if not (graph.exists() and weights.exists() and mapping.exists()):
            self.skipTest("Artefacts de déploiement absents")
        from app_api import service  # noqa: E402

        service.load_artifacts()
        self.assertEqual(service.graph_file, "graphe_gnn_deploiement.pt")
        self.assertEqual(service.data_bidirect["medicament"].x.shape[1], 307)
        self.assertEqual(len(service.med_to_idx), service.data_bidirect["medicament"].num_nodes)


if __name__ == "__main__":
    unittest.main()
