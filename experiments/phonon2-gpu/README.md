# Phonon-2 GTX 1070 feasibility prototype

This is a contained local feasibility test. It does not change WhisperFlow or run a server.

## Runtime decision

Fermion documents NVIDIA inference through `ghcr.io/fermionresearch/phonon-cuda:1.0.8`, built from `docker-phonon2/` with PyTorch 2.9.1 and CUDA 12.8. The host has Docker Engine 29.7.2 but exposes only the `runc` runtimes, has no `nvidia-container-cli`/`nvidia-ctk`, and has no cached Phonon CUDA image. The installed host PyTorch 2.9.1+cu128 excludes SM 6.1 (`torch.cuda.get_arch_list()` lists SM 7.0 and newer); an FP16 matrix multiply fails with `no kernel image is available for execution on the device`. No image was pulled and no Docker or host configuration was changed.

For feasibility, this prototype runs `docker-phonon2/phonon2_cuda_engine.py` directly in a repository-local environment with the PyTorch 2.7.1+cu126 wheel. The packed loader remains the reference path. An optional dense FP16 sidecar path loads weights directly onto CUDA into a meta-initialized model, avoiding construction of a full FP32 model. The wheel includes SM 6.0 kernels and passed an FP16 CUDA operation on the GTX 1070. The engine is explicitly set to `PHONON2_CUDA_DTYPE=float16`; it has no CPU fallback. This is an experimental local source run, **not a Fermion-documented or supported deployment path**.

## Setup and run

```bash
./experiments/phonon2-gpu/setup.sh
./experiments/phonon2-gpu/run.sh
```

All Python packages, Hugging Face downloads, Fermion model data, temporary files, and pip cache are placed under this repository in `.venv/` and `.cache/`. Those generated directories are ignored by Git. The setup uses Python 3.12, PyTorch 2.7.1+cu126, Transformers 5.17.0, and `fermion-research` 0.2.12; exact package pins are in `requirements.lock`.

The fixture is OpenAI Whisper's public `tests/jfk.flac` (11 seconds, originally stereo 44.1 kHz). It was converted with:

```bash
ffmpeg -hide_banner -loglevel error -i experiments/phonon2-gpu/fixtures/jfk.flac \
  -map_metadata -1 -ac 1 -ar 16000 -c:a pcm_f32le \
  experiments/phonon2-gpu/fixtures/jfk-16k-mono.wav
```

Both engines read that exact mono 16 kHz WAV. The CPU path is the `fermion-research==0.2.12` CLI pinned to CPU, four threads. The CUDA path asserts the GTX 1070, SM 6.1, and CUDA-resident FP16 parameters. CUDA is synchronized before and after each timed inference. The original CPU/GPU comparison records a first input run (which captures the 11-second input's CUDA graph) plus three steady-state transcriptions and a separate untimed CUDA profiler run. Loading, engine warm-up, and audio inference are timed separately.

## Evidence files

- `results.json` — environment, audio hashes, every run, load/warm-up/inference times, RTF, process RAM, CUDA allocation and profiler events, transcripts, and WER.
- `summary.md` — concise benchmark results, CUDA execution proof, accuracy, and support boundary.
- `cpu.log`, `gpu.log` — captured CLI/engine output, per-process GPU memory, and CUDA profiler table. Absolute repository and executable paths are redacted.
- `fixtures/jfk.flac` and `fixtures/jfk-16k-mono.wav` — public source clip and the shared benchmark input.

## Dense FP16 checkpoint experiment

The packed `model.fermion` remains the reference and default artifact. `convert_dense_fp16.py` writes a separate `model.dense.fp16.safetensors` sidecar in the ignored repo-local model cache. It converts packed weights to FP16, preserves batch counters as INT64, validates keys/shapes/source hash, and publishes with a same-directory temporary file plus atomic replace. A failed conversion does not replace an existing sidecar or modify the packed source.

The loader defaults to `PHONON2_CHECKPOINT_FORMAT=packed`; the original benchmark also forces and verifies this reference path. Set `PHONON2_CHECKPOINT_FORMAT=dense-fp16` to opt in to the sidecar. An explicit dense request fails if the sidecar is missing, invalid, mismatched with the packed source manifest, or used with a non-FP16 dtype; it does not fall back.

Reproduce the dense-path checks and benchmark after setup:

```bash
./.venv/bin/python -m unittest discover -s experiments/phonon2-gpu -p 'test_dense_checkpoint.py'
./.venv/bin/python experiments/phonon2-gpu/convert_dense_fp16.py
./.venv/bin/python experiments/phonon2-gpu/benchmark_checkpoint_paths.py
```

The runner uses `OMP_NUM_THREADS=4`, disables tokenizer parallelism, pins `PHONON2_CUDA_DTYPE=float16`, and places Hugging Face, Fermion, pip, temp, and CUDA caches under `.cache/` in this repository.

For the local i3 CUDA service, generate the sidecar once after `model.fermion` and `packed_manifest.json` are present, before the first dense-enabled server start. Do not invoke the converter from the shortcut or server startup: the service selects `dense-fp16`, and the loader validates the sidecar and fails clearly if it is missing or invalid rather than using packed weights.

The benchmark starts a fresh process for every packed/dense × requested cold/warm trial. It reports model-ready time, the first real JFK call after the engine's normal silent warm-up, and the second same-shape call. Cold is confirmed only when `mincore` reports at most 5% of the selected checkpoint/config pages resident after one file-specific `POSIX_FADV_DONTNEED` advisory; warm is confirmed at 99% or higher after a parent pre-read. Failed residency thresholds are retained under `cold_not_confirmed` or `warm_not_confirmed` and excluded from confirmed-condition medians. No global page-cache clear is used. Current RSS and process-attributed NVIDIA memory are sampled at model-ready and after first speech; peak RSS and PyTorch peak allocated bytes are also recorded.

- `conversion-results.json` — converter time, peak RSS, source/dense hashes, and output size from the published sidecar conversion.
- `checkpoint-results.json` — raw per-launch timings, cache residency, transcript/WER, host/GPU memory, artifact sizes, and the linked conversion evidence.
- `checkpoint-summary.md` — readable results and exact measurement definitions.
- `checkpoint-benchmark.log` — commands, local cache environment, engine logs, and per-launch records.

The reference phrase is JFK's closing sentence from the [Wikisource transcript](https://en.wikisource.org/wiki/John_F._Kennedy's_Inaugural_Address). WER ignores case and punctuation. The official Docker path remains untested because the required NVIDIA container runtime is not present; this prototype did not modify host services or require external system changes.
