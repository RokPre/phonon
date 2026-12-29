from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "docker-phonon2"))
import convert_dense_fp16 as converter  # noqa: E402
import benchmark_checkpoint_paths as checkpoint_benchmark  # noqa: E402
from phonon2_cuda_engine import _configured_checkpoint_format  # noqa: E402
from phonon2_cuda_engine import _require_dense_checkpoint  # noqa: E402
from phonon2_cuda_engine import _validate_dense_checkpoint  # noqa: E402


class DenseCheckpointConversionTests(unittest.TestCase):
    def test_checkpoint_format_selection_defaults_to_packed_and_requires_explicit_dense(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_configured_checkpoint_format(), "packed")

        with patch.dict(os.environ, {"PHONON2_CHECKPOINT_FORMAT": "dense-fp16"}):
            self.assertEqual(_configured_checkpoint_format(), "dense-fp16")

        with patch.dict(os.environ, {"PHONON2_CHECKPOINT_FORMAT": "dense-fp16-auto"}):
            with self.assertRaisesRegex(SystemExit, "unsupported checkpoint format"):
                _configured_checkpoint_format()

    def test_cache_classification_uses_unrounded_residency(self) -> None:
        self.assertEqual(
            checkpoint_benchmark.classify_cache_condition("cold", {"weights": 5.0001}),
            "cold_not_confirmed",
        )
        self.assertEqual(
            checkpoint_benchmark.classify_cache_condition("warm", {"weights": 98.9999}),
            "warm_not_confirmed",
        )
        self.assertEqual(
            checkpoint_benchmark.classify_cache_condition("cold", {"weights": 5.0}),
            "cold",
        )

    def setUp(self) -> None:
        cache_tmp = ROOT / ".cache" / "tmp"
        cache_tmp.mkdir(parents=True, exist_ok=True)
        self.model_dir = Path(tempfile.mkdtemp(prefix="dense-conversion-test-", dir=cache_tmp))
        self.source = self.model_dir / "model.fermion"
        self.destination = self.model_dir / converter.OUTPUT_NAME
        entries = [
            {"k": "fp16", "n": "encoder.layers.0.conv.pointwise_conv1.weight", "shape": [2, 2], "b": 8},
            {"k": "fp16", "n": "encoder.test.num_batches_tracked", "shape": [], "b": 2},
        ]
        header = json.dumps({"format": "fermion-five-value-parakeet-v1", "index": entries}).encode()
        values = np.asarray([[1.0, -2.0], [0.5, 4.0]], dtype="<f2")
        counter = np.asarray(7, dtype="<f2")
        self.source.write_bytes(len(header).to_bytes(8, "little") + header + values.tobytes() + counter.tobytes())
        source_sha256 = hashlib.sha256(self.source.read_bytes()).hexdigest()
        (self.model_dir / "packed_manifest.json").write_text(json.dumps({
            "format": "fermion-five-value-parakeet-v1",
            "container_sha256": source_sha256,
            "container_bytes": self.source.stat().st_size,
        }), encoding="utf-8")
        self.source_before = self.source.read_bytes()

    def tearDown(self) -> None:
        for path in self.model_dir.iterdir():
            path.unlink()
        self.model_dir.rmdir()

    def test_conversion_preserves_fp16_weights_and_integer_counter(self) -> None:
        result = converter.convert(self.model_dir)
        dense = load_file(str(self.destination))
        np.testing.assert_array_equal(
            dense["encoder.layers.0.conv.pointwise_conv1.weight"],
            np.asarray([[[1.0], [-2.0]], [[0.5], [4.0]]], dtype=np.float16),
        )
        self.assertEqual(dense["encoder.test.num_batches_tracked"].dtype, np.dtype("int64"))
        self.assertEqual(int(dense["encoder.test.num_batches_tracked"]), 7)
        self.assertEqual(result["tensor_count"], 2)
        self.assertEqual(self.source.read_bytes(), self.source_before)
        with safe_open(str(self.destination), framework="np", device="cpu") as checkpoint:
            self.assertEqual(checkpoint.metadata()["format"], converter.FORMAT)
            self.assertEqual(set(checkpoint.keys()), set(dense))

    def test_directory_fsync_error_reports_published_sidecar(self) -> None:
        with patch.object(converter.os, "fsync", side_effect=[None, OSError("simulated directory fsync failure")]):
            with self.assertRaisesRegex(RuntimeError, "was published.*durability is unconfirmed"):
                converter.convert(self.model_dir)
        self.assertTrue(self.destination.is_file())
        self.assertEqual(self.source.read_bytes(), self.source_before)

    def test_dense_request_fails_for_missing_or_corrupt_sidecar(self) -> None:
        missing_path = self.model_dir / converter.OUTPUT_NAME
        with self.assertRaisesRegex(SystemExit, "dense-fp16 checkpoint not found"):
            _require_dense_checkpoint(missing_path)

        corrupt_path = self.model_dir / "corrupt.safetensors"
        corrupt_path.write_bytes(b"not a safetensors checkpoint")
        manifest = json.loads((self.model_dir / "packed_manifest.json").read_text())
        with self.assertRaisesRegex(SystemExit, "invalid dense-fp16 checkpoint"):
            _validate_dense_checkpoint(corrupt_path, manifest)

    def test_loader_checks_sidecar_provenance_and_dtypes(self) -> None:
        dense_path = self.model_dir / "validated.safetensors"
        source_sha256 = json.loads((self.model_dir / "packed_manifest.json").read_text())["container_sha256"]
        metadata = {
            "format": converter.FORMAT,
            "source_sha256": source_sha256,
            "tensor_count": "2",
        }
        tensors = {
            "encoder.weight": np.ones((2, 2), dtype=np.float16),
            "encoder.num_batches_tracked": np.asarray(1, dtype=np.int64),
        }
        save_file(tensors, str(dense_path), metadata=metadata)
        manifest = json.loads((self.model_dir / "packed_manifest.json").read_text())
        _validate_dense_checkpoint(dense_path, manifest)

        wrong_source = manifest | {"container_sha256": "0" * 64}
        with self.assertRaisesRegex(SystemExit, "does not match"):
            _validate_dense_checkpoint(dense_path, wrong_source)

        save_file(
            {"encoder.weight": np.ones((2, 2), dtype=np.float32),
             "encoder.num_batches_tracked": np.asarray(1, dtype=np.int64)},
            str(dense_path),
            metadata=metadata,
        )
        with self.assertRaisesRegex(SystemExit, "expected F16"):
            _validate_dense_checkpoint(dense_path, manifest)

    def test_failed_conversion_keeps_existing_dense_and_packed_files_unchanged(self) -> None:
        existing = b"previous complete dense checkpoint"
        self.destination.write_bytes(existing)

        def fail_after_partial_write(_tensors, temporary_path, **_kwargs) -> None:
            Path(temporary_path).write_bytes(b"interrupted temporary output")
            raise RuntimeError("simulated interrupted conversion")

        with patch.object(converter, "save_file", side_effect=fail_after_partial_write):
            with self.assertRaisesRegex(RuntimeError, "simulated interrupted"):
                converter.convert(self.model_dir)

        self.assertEqual(self.destination.read_bytes(), existing)
        self.assertEqual(self.source.read_bytes(), self.source_before)
        self.assertEqual(list(self.model_dir.glob(f".{converter.OUTPUT_NAME}.*.partial")), [])


if __name__ == "__main__":
    unittest.main()
