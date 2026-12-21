import json
import tempfile
import unittest
from pathlib import Path

from mlscience.api import PredictionRequest, _features, metrics
from mlscience.data import generate_dataset, read_csv
from mlscience.monitor import psi
from mlscience.train import train


class PipelineTests(unittest.TestCase):
    def test_end_to_end_artifacts_and_api_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = generate_dataset(root / "data.csv", hours=240)
            report = train(data, root / "model")
            self.assertLess(report["metrics"]["test"]["mae"], 20)
            self.assertTrue((root / "model/model.pkl").exists())
            req = PredictionRequest(timestamp="2024-02-01T12:00:00+00:00", temperature_c=24, humidity_pct=55, lag_1=260, lag_24=235, rolling_24=240)
            self.assertEqual(_features(req).shape, (1, 10))
            self.assertTrue(report["quality_gate"]["beats_mean_baseline"])

    def test_prometheus_metrics_shape(self):
        payload = metrics()
        self.assertIn("mlscience_requests_total", payload)
        self.assertTrue(payload.endswith("\n"))

    def test_data_is_deterministic_and_psi_detects_shift(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.csv", Path(tmp) / "b.csv"
            generate_dataset(a, hours=48, seed=7); generate_dataset(b, hours=48, seed=7)
            self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertGreater(psi([1, 1, 1, 1], [10, 10, 10, 10]), 0)


if __name__ == "__main__":
    unittest.main()
