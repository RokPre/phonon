#!/usr/bin/env python3
"""Convert the cached Phonon-2 packed container to an atomic dense FP16 sidecar."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL_DIR = ROOT / ".cache" / "phonon" / "models" / "phonon-2"
OUTPUT_NAME = "model.dense.fp16.safetensors"
FORMAT = "phonon2-dense-fp16-v1"
sys.path.insert(0, str(ROOT / "docker-phonon2"))
from fermion_container import read_container  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_save(
    tensors: dict[str, np.ndarray],
    destination: Path,
    metadata: dict[str, str],
    source: Path,
    source_sha256: str,
) -> tuple[str, int]:
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".partial", dir=destination.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        save_file(tensors, str(temporary), metadata=metadata)
        with safe_open(str(temporary), framework="np", device="cpu") as dense:
            if set(dense.keys()) != set(tensors):
                raise RuntimeError("dense checkpoint key validation failed")
            if dense.metadata() != metadata:
                raise RuntimeError("dense checkpoint metadata validation failed")
            for key, tensor in tensors.items():
                if dense.get_slice(key).get_shape() != list(tensor.shape):
                    raise RuntimeError(f"dense checkpoint shape mismatch for {key}")
        if sha256_file(source) != source_sha256:
            raise RuntimeError("packed source changed during conversion; refusing to publish sidecar")
        dense_sha256 = sha256_file(temporary)
        dense_bytes = temporary.stat().st_size
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        except OSError as exc:
            raise RuntimeError(
                f"dense sidecar was published at {destination}, but directory durability is unconfirmed: {exc}"
            ) from exc
        return dense_sha256, dense_bytes
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def convert(model_dir: Path = MODEL_DIR) -> dict:
    started = time.perf_counter()
    model_dir = model_dir.resolve()
    model_dir.relative_to(ROOT)
    source = model_dir / "model.fermion"
    manifest_path = model_dir / "packed_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "fermion-five-value-parakeet-v1":
        raise RuntimeError(f"unsupported packed manifest format: {manifest.get('format')!r}")
    source_sha256 = sha256_file(source)
    if source_sha256 != manifest.get("container_sha256"):
        raise RuntimeError("packed container SHA-256 does not match packed_manifest.json")
    if source.stat().st_size != manifest.get("container_bytes"):
        raise RuntimeError("packed container size does not match packed_manifest.json")

    tensors, index = read_container(str(source))
    expected_keys = [
        entry["n"] + ".weight" if entry["k"] == "five_value" else entry["n"]
        for entry in index
    ]
    if len(expected_keys) != len(set(expected_keys)) or set(tensors) != set(expected_keys):
        raise RuntimeError("packed container keys are duplicated or do not match its index")

    for key in tuple(tensors):
        value = tensors[key]
        if key.endswith("num_batches_tracked"):
            count = float(np.asarray(value, dtype=np.float32).reshape(-1)[0])
            tensors[key] = np.asarray(int(count) if np.isfinite(count) else 0, dtype=np.int64)
        else:
            value = np.ascontiguousarray(value, dtype=np.float16)
            if value.ndim == 2 and re.search(r"\.conv\.pointwise_conv[12]\.weight$", key):
                value = value[:, :, None]
            tensors[key] = value

    metadata = {
        "format": FORMAT,
        "source_sha256": source_sha256,
        "tensor_count": str(len(tensors)),
    }
    destination = model_dir / OUTPUT_NAME
    source_path = str(source.relative_to(ROOT))
    destination_path = str(destination.relative_to(ROOT))
    source_bytes = source.stat().st_size
    dense_sha256, dense_bytes = _atomic_save(tensors, destination, metadata, source, source_sha256)
    return {
        "format": FORMAT,
        "source_path": source_path,
        "source_sha256": source_sha256,
        "source_bytes": source_bytes,
        "dense_path": destination_path,
        "dense_sha256": dense_sha256,
        "dense_bytes": dense_bytes,
        "tensor_count": len(tensors),
        "fp16_weight_bytes": sum(
            tensor.nbytes for key, tensor in tensors.items() if not key.endswith("num_batches_tracked")
        ),
        "counter_buffer_count": sum(key.endswith("num_batches_tracked") for key in tensors),
        "conversion_seconds": round(time.perf_counter() - started, 3),
        "process_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
    }


def main() -> None:
    result = convert()
    result_path = HERE / "conversion-results.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
