#!/usr/bin/env python3
"""Compare packed and dense-FP16 CUDA checkpoint startup in fresh processes."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import mmap
import os
import platform
import re
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
MODEL_DIR = ROOT / ".cache" / "phonon" / "models" / "phonon-2"
AUDIO = HERE / "fixtures" / "jfk-16k-mono.wav"
LAUNCH_REPEATS = 3
STEADY_REPEATS = 1
COLD_RESIDENCY_LIMIT_PERCENT = 5.0
WARM_RESIDENCY_MIN_PERCENT = 99.0
CHUNK_BYTES = 8 * 1024 * 1024
sys.path.insert(0, str(HERE))
import benchmark as baseline  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_files(checkpoint_format: str) -> list[Path]:
    weights = MODEL_DIR / (
        "model.fermion" if checkpoint_format == "packed" else "model.dense.fp16.safetensors"
    )
    return [weights, MODEL_DIR / "config.json"]


def file_cache_residency_percent(path: Path) -> float:
    size = path.stat().st_size
    if not size:
        return 100.0
    page_size = os.sysconf("SC_PAGE_SIZE")
    pages = (size + page_size - 1) // page_size
    libc = ctypes.CDLL(None, use_errno=True)
    mincore = libc.mincore
    mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    mincore.restype = ctypes.c_int
    with path.open("rb") as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
            address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
            resident = (ctypes.c_ubyte * pages)()
            if mincore(address, size, resident) != 0:
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error), str(path))
            return 100.0 * sum(bool(page & 1) for page in resident) / pages


def classify_cache_condition(requested: str, residency_percent: dict[str, float]) -> str:
    if requested == "cold":
        confirmed = all(value <= COLD_RESIDENCY_LIMIT_PERCENT for value in residency_percent.values())
    elif requested == "warm":
        confirmed = all(value >= WARM_RESIDENCY_MIN_PERCENT for value in residency_percent.values())
    else:
        raise ValueError(requested)
    return requested if confirmed else f"{requested}_not_confirmed"


def prepare_file_cache(paths: list[Path], condition: str) -> dict:
    if condition == "cold":
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            for path in paths:
                try:
                    with path.open("rb") as stream:
                        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
    elif condition == "warm":
        for path in paths:
            with path.open("rb") as stream:
                while stream.read(CHUNK_BYTES):
                    pass
    else:
        raise ValueError(condition)
    residency = {path.name: file_cache_residency_percent(path) for path in paths}
    actual = classify_cache_condition(condition, residency)
    return {"requested": condition, "actual": actual, "file_residency_percent": residency}


def current_rss_mib() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return round(int(line.split()[1]) / 1024, 2)
    raise RuntimeError("VmRSS is absent from /proc/self/status")


def gpu_snapshot(torch) -> dict:
    process_rows = baseline.own_gpu_memory_rows()
    if not process_rows:
        raise RuntimeError("nvidia-smi did not report this benchmark process")
    return {
        "device": baseline.smi("gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu"),
        "process_memory_mib": int(process_rows[0].rsplit(",", 1)[1].strip().split()[0]),
        "torch_allocated_mib": round(torch.cuda.memory_allocated() / (1024 ** 2), 2),
    }


def synchronized_transcription(engine, torch, audio, duration_s: float) -> dict:
    torch.cuda.synchronize()
    started = time.perf_counter()
    transcript = engine.transcribe(audio)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if not transcript.strip():
        raise RuntimeError("CUDA inference produced an empty transcript")
    return {"transcript": transcript, "inference_s": round(elapsed, 6), "rtf": round(elapsed / duration_s, 6)}


def worker(checkpoint_format: str) -> None:
    env = baseline.local_environment()
    env["PHONON2_CHECKPOINT_FORMAT"] = checkpoint_format
    os.environ.update(env)

    import numpy as np
    import soundfile as sf

    audio, sample_rate = sf.read(AUDIO, dtype="float32")
    if sample_rate != 16_000 or audio.ndim != 1 or not len(audio):
        raise RuntimeError(f"fixture must be mono 16 kHz audio, got {sample_rate} Hz, shape={audio.shape}")
    duration_s = len(audio) / sample_rate
    init_started = time.perf_counter()
    import torch
    sys.path.insert(0, str(ROOT / "docker-phonon2"))
    from phonon2_cuda_engine import Transcriber

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if torch.cuda.get_device_capability(0) != (6, 1) or "GTX 1070" not in torch.cuda.get_device_name(0):
        raise RuntimeError("benchmark is not running on the expected GTX 1070 SM 6.1")
    gpu_before = baseline.smi("gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu")
    engine = Transcriber("phonon-2", MODEL_DIR)
    torch.cuda.synchronize()
    constructor_s = time.perf_counter() - init_started
    parameters = list(engine.model.parameters())
    devices = sorted({str(parameter.device) for parameter in parameters})
    dtypes = sorted({str(parameter.dtype) for parameter in parameters})
    if not parameters or any(parameter.device.type != "cuda" for parameter in parameters):
        raise RuntimeError(f"model parameters are not all on CUDA: {devices}")
    if any(parameter.dtype != torch.float16 for parameter in parameters):
        raise RuntimeError(f"model parameters are not all FP16: {dtypes}")
    if engine.checkpoint_format != checkpoint_format:
        raise RuntimeError(f"requested {checkpoint_format}, loaded {engine.checkpoint_format}")
    gpu_after_load = gpu_snapshot(torch)
    torch.cuda.reset_peak_memory_stats()
    ready = {
        "pid": os.getpid(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "checkpoint_format": engine.checkpoint_format,
        "dtype": dtypes,
        "parameter_devices": devices,
        "constructor_s": round(constructor_s, 6),
        "engine_load_s": round(engine.load_s, 6),
        "silent_warmup_s": round(engine.warm_s, 6),
        "process_rss_mib_at_ready": current_rss_mib(),
        "gpu_before_load": gpu_before,
        "gpu_after_load": gpu_after_load,
    }
    print("READY " + json.dumps(ready), flush=True)

    first = synchronized_transcription(engine, torch, audio, duration_s)
    rss_after_first = current_rss_mib()
    gpu_after_first = gpu_snapshot(torch)
    steady = [synchronized_transcription(engine, torch, audio, duration_s) for _ in range(STEADY_REPEATS)]
    gpu_after_steady = gpu_snapshot(torch)
    result = {
        "first_speech": first,
        "steady_speech": steady,
        "process_rss_mib_after_first_speech": rss_after_first,
        "process_peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2),
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        "gpu_after_first_speech": gpu_after_first,
        "gpu_after_steady_speech": gpu_after_steady,
    }
    print("RESULT " + json.dumps(result), flush=True)


def launch_worker(checkpoint_format: str, env: dict[str, str]) -> tuple[dict, dict, float, str]:
    command = [
        "/usr/bin/time", "--format=PROCESS_MAX_RSS_KIB=%M",
        sys.executable, str(Path(__file__).resolve()), "--worker", checkpoint_format,
    ]
    started = time.perf_counter()
    process = subprocess.Popen(
        command, cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, bufsize=1,
    )
    ready_line = process.stdout.readline()
    spawn_to_ready_s = time.perf_counter() - started
    remaining_stdout, stderr = process.communicate(timeout=300)
    if process.returncode:
        safe_stderr = stderr.replace(str(ROOT), "$REPO")
        raise RuntimeError(f"{checkpoint_format} worker exited {process.returncode}: {safe_stderr[-4000:]}")
    if not ready_line.startswith("READY "):
        raise RuntimeError(f"worker did not report READY: {ready_line!r} {stderr[-2000:]!r}")
    result_lines = [line for line in remaining_stdout.splitlines() if line.startswith("RESULT ")]
    if len(result_lines) != 1:
        raise RuntimeError(f"worker emitted {len(result_lines)} RESULT records")
    ready = json.loads(ready_line.removeprefix("READY "))
    result = json.loads(result_lines[0].removeprefix("RESULT "))
    rss = re.search(r"PROCESS_MAX_RSS_KIB=(\d+)", stderr)
    if not rss:
        raise RuntimeError("GNU time did not report per-process peak RSS")
    result["process_peak_rss_mib"] = round(int(rss.group(1)) / 1024, 2)
    return ready, result, round(spawn_to_ready_s, 6), stderr


def summarize(runs: list[dict], checkpoint_format: str, cache_condition: str) -> dict:
    selected = [run for run in runs if run["checkpoint_format"] == checkpoint_format and run["cache_condition"] == cache_condition]
    if not selected:
        return {"launch_repeats": 0, "available": False}
    return {
        "launch_repeats": len(selected),
        "median_model_ready_s": round(statistics.median(run["model_ready_s"] for run in selected), 6),
        "median_constructor_s": round(statistics.median(run["constructor_s"] for run in selected), 6),
        "median_engine_load_s": round(statistics.median(run["engine_load_s"] for run in selected), 6),
        "median_silent_warmup_s": round(statistics.median(run["silent_warmup_s"] for run in selected), 6),
        "median_first_speech_s": round(statistics.median(run["first_speech"]["inference_s"] for run in selected), 6),
        "median_second_speech_s": round(statistics.median(run["steady_speech"][0]["inference_s"] for run in selected), 6),
        "peak_process_rss_mib": max(run["process_peak_rss_mib"] for run in selected),
        "max_process_gpu_memory_after_ready_mib": max(run["gpu_after_load"]["process_memory_mib"] for run in selected),
        "max_process_gpu_memory_after_first_speech_mib": max(run["gpu_after_first_speech"]["process_memory_mib"] for run in selected),
        "max_process_gpu_memory_after_second_speech_mib": max(run["gpu_after_steady_speech"]["process_memory_mib"] for run in selected),
        "max_torch_peak_allocated_mib": max(run["peak_cuda_allocated_mib"] for run in selected),
    }


def run_suite() -> dict:
    env = baseline.local_environment()
    conversion_path = HERE / "conversion-results.json"
    if not conversion_path.is_file():
        raise RuntimeError(f"missing conversion evidence; run convert_dense_fp16.py first: {conversion_path}")
    conversion = json.loads(conversion_path.read_text(encoding="utf-8"))
    packed_manifest = json.loads((MODEL_DIR / "packed_manifest.json").read_text(encoding="utf-8"))
    packed = MODEL_DIR / "model.fermion"
    dense = MODEL_DIR / "model.dense.fp16.safetensors"
    if not dense.is_file():
        raise RuntimeError(f"missing dense checkpoint; run convert_dense_fp16.py first: {dense}")
    config_bytes = (MODEL_DIR / "config.json").stat().st_size
    manifest_bytes = (MODEL_DIR / "packed_manifest.json").stat().st_size
    artifacts = {
        "packed": {
            "weights_bytes": packed.stat().st_size,
            "config_bytes": config_bytes,
            "packed_manifest_bytes": manifest_bytes,
            "runtime_files_bytes": packed.stat().st_size + config_bytes,
            "directory_files_bytes": packed.stat().st_size + config_bytes + manifest_bytes,
            "sha256": sha256_file(packed),
            "manifest_sha256": packed_manifest.get("container_sha256"),
        },
        "dense-fp16": {
            "weights_bytes": dense.stat().st_size,
            "config_bytes": config_bytes,
            "packed_manifest_bytes": manifest_bytes,
            "runtime_files_bytes": dense.stat().st_size + config_bytes,
            "directory_files_bytes": dense.stat().st_size + config_bytes + manifest_bytes,
            "sha256": sha256_file(dense),
        },
    }
    if artifacts["packed"]["sha256"] != artifacts["packed"]["manifest_sha256"]:
        raise RuntimeError("packed checkpoint changed or fails its published manifest SHA-256")
    if conversion.get("dense_sha256") != artifacts["dense-fp16"]["sha256"]:
        raise RuntimeError("dense checkpoint does not match conversion-results.json")
    audio_sha256 = sha256_file(AUDIO)
    sf = __import__("soundfile")
    info = sf.info(AUDIO)
    if info.samplerate != 16_000 or info.channels != 1:
        raise RuntimeError(f"unexpected benchmark audio format: {info.samplerate} Hz, {info.channels} channels")
    duration_s = info.frames / info.samplerate

    runs = []
    log_path = HERE / "checkpoint-benchmark.log"
    with log_path.open("w", encoding="utf-8") as run_log:
        run_log.write("$ ./.venv/bin/python experiments/phonon2-gpu/benchmark_checkpoint_paths.py\n")
        local_cache_env = {
            name: str(Path(env[name]).relative_to(ROOT))
            for name in ("HF_HOME", "FERMION_CACHE_DIR", "PIP_CACHE_DIR", "TMPDIR", "PHONON_HOME", "CUDA_CACHE_PATH")
        }
        run_log.write("Repository-local cache environment: " + json.dumps(local_cache_env) + "\n")
        run_log.write("PHONON2_CUDA_DTYPE=float16 PHONON2_CUDA_WARMUP=first PHONON2_CUDA_PAD_S=5\n")
        for repeat in range(1, LAUNCH_REPEATS + 1):
            formats = ("packed", "dense-fp16") if repeat % 2 else ("dense-fp16", "packed")
            for cache_condition in ("cold", "warm"):
                for checkpoint_format in formats:
                    file_state = prepare_file_cache(artifact_files(checkpoint_format), cache_condition)
                    child_env = env | {"PHONON2_CHECKPOINT_FORMAT": checkpoint_format}
                    run_log.write(
                        f"trial repeat={repeat} format={checkpoint_format} requested_cache={file_state['requested']} "
                        f"actual_cache={file_state['actual']} residency={json.dumps(file_state['file_residency_percent'])}\n"
                    )
                    ready, result, model_ready_s, worker_stderr = launch_worker(checkpoint_format, child_env)
                    if ready["torch"] != "2.7.1+cu126" or ready["cuda_runtime"] != "12.6":
                        raise RuntimeError(f"unexpected PyTorch/CUDA in worker: {ready['torch']} / {ready['cuda_runtime']}")
                    run = {
                        "checkpoint_format": checkpoint_format,
                        "cache_condition_requested": file_state["requested"],
                        "cache_condition": file_state["actual"],
                        "repeat": repeat,
                        "file_cache_residency_before_percent": file_state["file_residency_percent"],
                        "model_ready_s": model_ready_s,
                        "spawn_to_ready_s": model_ready_s,
                        **ready,
                        **result,
                        "first_speech_wer": baseline.word_error_rate(baseline.REFERENCE, result["first_speech"]["transcript"]),
                        "second_speech_wer": baseline.word_error_rate(baseline.REFERENCE, result["steady_speech"][0]["transcript"]),
                    }
                    runs.append(run)
                    run_log.write(worker_stderr.replace(str(ROOT), "$REPO"))
                    run_log.write("READY " + json.dumps(ready) + "\n")
                    run_log.write("RESULT " + json.dumps(result) + "\n")
                    run_log.flush()
                    print(
                        f"{file_state['requested']}->{file_state['actual']} {checkpoint_format:10} "
                        f"repeat={repeat} ready={model_ready_s:.3f}s "
                        f"first={result['first_speech']['inference_s']:.5f}s "
                        f"second={result['steady_speech'][0]['inference_s']:.5f}s "
                        f"peak_rss={result['process_peak_rss_mib']:.1f}MiB",
                        flush=True,
                    )

    transcripts = [
        item["transcript"]
        for run in runs
        for item in [run["first_speech"], *run["steady_speech"]]
    ]
    by_format = {
        checkpoint_format: [
            text for run in runs if run["checkpoint_format"] == checkpoint_format
            for text in [run["first_speech"]["transcript"], *(item["transcript"] for item in run["steady_speech"])]
        ]
        for checkpoint_format in ("packed", "dense-fp16")
    }
    summary = {
        checkpoint_format: {
            condition: summarize(runs, checkpoint_format, condition)
            for condition in ("cold", "cold_not_confirmed", "warm", "warm_not_confirmed")
        }
        for checkpoint_format in ("packed", "dense-fp16")
    }
    return {
        "environment": {
            "python": platform.python_version(),
            "torch": runs[0]["torch"],
            "cuda_runtime": runs[0]["cuda_runtime"],
            "device": runs[0]["device"],
            "compute_capability": runs[0]["compute_capability"],
            "dtype": "float16",
            "model_cache": str(MODEL_DIR.relative_to(ROOT)),
            "cache_environment": {
                name: str(Path(env[name]).relative_to(ROOT))
                for name in ("HF_HOME", "FERMION_CACHE_DIR", "PIP_CACHE_DIR", "TMPDIR", "PHONON_HOME", "CUDA_CACHE_PATH")
            },
        },
        "audio": {
            "path": str(AUDIO.relative_to(ROOT)),
            "sha256": audio_sha256,
            "duration_s": duration_s,
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "reference": baseline.REFERENCE,
        },
        "artifacts": artifacts,
        "conversion": conversion,
        "protocol": {
            "fresh_process_launches_per_format_per_requested_condition": LAUNCH_REPEATS,
            "first_speech_runs_per_launch": 1,
            "second_same_shape_speech_runs_per_launch": STEADY_REPEATS,
            "cold_definition": "one POSIX_FADV_DONTNEED advisory call for each selected checkpoint/config file, then mincore measures residency; confirmed cold requires no more than 5% resident pages",
            "warm_definition": "selected checkpoint/config files are read once before spawn; confirmed warm requires at least 99% resident pages",
            "failed_cache_condition_definition": "a trial that misses the residency threshold remains in the raw runs as cold_not_confirmed or warm_not_confirmed and is excluded from the confirmed-condition median",
            "model_ready_definition": "parent monotonic time from before process spawn to READY; includes child startup, fixture read, torch/transformers imports, pre-load GPU query, constructor/load/device setup, silent warm-up, parameter checks, post-load NVML/RSS samples, and CUDA synchronization",
            "constructor_components": "constructor_s starts before torch/engine imports and includes the pre-load nvidia-smi query, Transcriber construction, and synchronization; engine_load_s ends before silent warm-up; model_ready_s additionally includes process startup, fixture read, and post-load checks/sampling",
            "first_speech_definition": "CUDA-synchronized duration of the first real JFK transcribe after normal silent warm-up; includes the 11-second input's first CUDA graph capture",
            "second_speech_definition": "CUDA-synchronized duration of the second call on the same JFK audio shape in the same fresh process",
            "peak_rss_definition": "GNU time maximum RSS for the fresh child process; current RSS is sampled at model-ready and after first speech, separately from NVML process VRAM and PyTorch peak allocated bytes",
            "cache_scope_note": "no global OS page-cache clearing; unrelated files and services were left untouched",
        },
        "summary": summary,
        "wer_all_transcripts": [baseline.word_error_rate(baseline.REFERENCE, text) for text in transcripts],
        "all_exact_transcripts_equal": len(set(transcripts)) == 1,
        "packed_dense_transcripts_equal": len(set(by_format["packed"] + by_format["dense-fp16"])) == 1,
        "transcript": transcripts[0] if transcripts else "",
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", choices=("packed", "dense-fp16"))
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    result = run_suite()
    output = HERE / "checkpoint-results.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output.relative_to(ROOT)}")
    print(json.dumps(result["summary"], indent=2))
    print({"all_exact_transcripts_equal": result["all_exact_transcripts_equal"], "wer_values": sorted(set(result["wer_all_transcripts"]))})


if __name__ == "__main__":
    main()
