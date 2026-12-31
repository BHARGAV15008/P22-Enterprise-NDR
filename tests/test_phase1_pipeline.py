import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure encryptedTrafficIDS is on sys.path
PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from encryptedTrafficIDS.pipelines.trainingPipeline.trainingPipeline import (
    TrainingPipeline,
    TrainingPipelineConfig,
)
from encryptedTrafficIDS.pipelines.inferencePipeline.inferencePipeline import (
    InferencePipeline,
    InferencePipelineConfig,
)
from encryptedTrafficIDS.preprocessing.encoders.dataEncoder import OneHotEncoder


class TestPhase1CorePipeline(unittest.TestCase):
    def _make_synthetic_csv(self, path: Path, num_classes: int = 2, n_rows: int = 120) -> None:
        rng = np.random.default_rng(42)
        data = {
            f"feat_{i}": rng.normal(loc=float(i), scale=1.0, size=n_rows)
            for i in range(12)
        }
        data["label"] = rng.integers(0, num_classes, size=n_rows)
        pd.DataFrame(data).to_csv(path, index=False)

    def test_one_hot_encoder_no_fragmentation(self):
        s = pd.Series([f"cat_{i}" for i in range(50)] * 2, name="proto")
        enc = OneHotEncoder()
        df = enc.fitTransform(s)
        self.assertEqual(df.shape, (100, 50))

    def test_binary_training_and_inference_pipeline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "binary_traffic.csv"
            self._make_synthetic_csv(csv_path, num_classes=2, n_rows=120)

            out_dir = tmp / "train_out"
            train_cfg = TrainingPipelineConfig(
                dataPath=str(csv_path),
                dataType="csv",
                modelType="hybrid_cnn_bilstm_attention",
                epochs=1,
                batchSize=16,
                extractFeatures=False,
                selectFeatures=False,
                outputDir=str(out_dir),
                saveBestModel=True,
                generateReport=True,
            )
            train_result = TrainingPipeline(train_cfg).run()
            self.assertTrue(train_result.success, f"Training failed: {train_result.errors}")
            self.assertEqual(train_result.modelType, "hybrid_cnn_bilstm_attention")
            self.assertIsNotNone(train_result.modelPath)
            self.assertTrue(Path(train_result.modelPath).exists())

            # Verify results.json reflects success=True and non-null training_time
            with open(out_dir / "results.json") as f:
                saved = json.load(f)
            self.assertTrue(saved["success"])
            self.assertEqual(saved["model_type"], "hybrid_cnn_bilstm_attention")
            self.assertIsNotNone(saved["training_time"])
            self.assertIn("accuracy", saved["test_metrics"])

            # Run InferencePipeline on the trained checkpoint
            pred_out = tmp / "preds" / "predictions.json"
            inf_cfg = InferencePipelineConfig(
                modelPath=str(train_result.modelPath),
                modelType="hybrid_cnn_bilstm_attention",
                dataPath=str(csv_path),
                dataType="csv",
                selectedFeatures=[f"feat_{i}" for i in range(12)],
                outputPath=str(pred_out),
                outputFormat="json",
                batchSize=16,
            )
            inf_result = InferencePipeline(inf_cfg).run()
            self.assertTrue(inf_result.success, f"Inference failed: {inf_result.errors}")
            self.assertEqual(len(inf_result.predictions), 120)
            self.assertGreater(inf_result.samplesPerSecond, 0.0)

            with open(pred_out.parent / "inference_summary.json") as f:
                summary = json.load(f)
            self.assertIsNotNone(summary["inference_time"])
            self.assertGreater(summary["samples_per_second"], 0.0)


if __name__ == "__main__":
    unittest.main()
