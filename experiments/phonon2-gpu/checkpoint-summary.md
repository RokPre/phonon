# Packed vs dense FP16 checkpoint comparison

**Result:** both checkpoint paths transcribed the same public JFK fixture on the GTX 1070. The dense sidecar cut model-ready time by about 7× and peak host RSS by about 75%, while its checkpoint file is about 7.07× larger. The packed file was not modified.

## Setup and protocol

- GPU: NVIDIA GeForce GTX 1070, compute capability 6.1; driver 580.196.07.
- Runtime: Python 3.12.3, PyTorch 2.7.1+cu126, CUDA runtime 12.6, FP16 model parameters.
- Audio: `fixtures/jfk-16k-mono.wav`, mono 16 kHz, 11.0 s, SHA-256 `b993778cb8e3b1cff6e67e763d5aec2914dfe59da3280baeabc24339edf4f5a0`.
- Each format (`packed`, `dense-fp16`) ran in three fresh processes for each requested cache state (12 processes total). Each process did the constructor's normal silent 2-second warm-up, then one timed real JFK call and one timed second call on the same shape. CUDA was synchronized immediately before and after each speech call.
- **Model-ready** is parent monotonic time from before process spawn to the child's `READY`. It includes child startup, fixture read, Torch/Transformers imports, pre-load GPU query, constructor/load/device setup, silent warm-up, parameter checks, post-load NVML/RSS samples, and CUDA synchronization. `constructor_s` starts before Torch/engine imports; `engine_load_s` ends before silent warm-up.
- **Cold** used one file-specific `POSIX_FADV_DONTNEED` advisory on the selected checkpoint and `config.json`. **Warm** read those files once before spawning. `mincore` measured 0.0% resident for every cold trial and 100.0% for every warm trial. All trials met their requested state; there were no unconfirmed trials. No global page-cache clear was used.
- GNU `time` measured per-process peak RSS. `/proc/self/status` supplied current RSS at model-ready and after first speech. `nvidia-smi` process memory was sampled after model-ready, first speech, and second speech; PyTorch peak allocated memory was reset after model-ready and covers the two real speech calls.
- Every worker verified that all model parameters were on `cuda:0` and `torch.float16`; each real call used CUDA synchronization. `nvidia-smi` reported this process's GPU memory in all 12 launches.

## Timings

Medians are over three fresh processes for that format/cache condition. First/second RTF is inference seconds divided by the 11-second clip duration.

| Cache | Checkpoint | Model-ready | Constructor | Engine load | Silent warm-up | First JFK call (RTF) | Second JFK call (RTF) |
|---|---|---:|---:|---:|---:|---:|---:|
| Cold | Packed | 34.048 s | 33.922 s | 30.156 s | 0.380 s | 0.299 s (0.027168) | 0.153 s (0.013866) |
| Cold | Dense FP16 | 4.723 s | 4.575 s | 0.860 s | 0.519 s | 0.273 s (0.024792) | 0.142 s (0.012881) |
| Warm | Packed | 33.599 s | 33.477 s | 29.938 s | 0.414 s | 0.289 s (0.026276) | 0.147 s (0.013374) |
| Warm | Dense FP16 | 4.525 s | 4.373 s | 0.519 s | 0.524 s | 0.270 s (0.024574) | 0.143 s (0.012989) |

The first real call includes the 11-second input's shape-specific CUDA graph capture. The second call is the same input after that capture. Dense is about 7.2–7.4× faster to model-ready; first and second speech-call latencies remain in the same range across formats.

## Memory and disk

Peak RSS and GPU/PyTorch memory columns show the maximum across the three fresh processes in each cell. RSS-at-ready and RSS-after-first are ranges across those processes. NVML values are this process's reported MiB, not total device use.

| Cache | Checkpoint | Peak host RSS | RSS ready → after first | NVML VRAM ready → after first → after second | PyTorch peak allocated |
|---|---|---:|---:|---:|---:|
| Cold | Packed | 7,999.26 MiB | 3,351.17–3,374.66 → 3,351.56–3,375.05 MiB | 1,404 → 1,436 → 1,510 MiB | 1,277.98 MiB |
| Cold | Dense FP16 | 1,953.19 MiB | 1,384.89–1,385.48 → 1,394.68–1,395.27 MiB | 1,410 → 1,444 → 1,496 MiB | 1,277.61 MiB |
| Warm | Packed | 7,999.23 MiB | 3,369.56–3,374.48 → 3,369.95–3,374.87 MiB | 1,404 → 1,436 → 1,510 MiB | 1,277.98 MiB |
| Warm | Dense FP16 | 1,953.12 MiB | 1,385.26–1,385.35 → 1,395.05–1,395.14 MiB | 1,410 → 1,444 → 1,496 MiB | 1,277.61 MiB |

| Artifact | Weight file bytes | Decimal MB | Runtime weight + config bytes | SHA-256 |
|---|---:|---:|---:|---|
| Packed `model.fermion` | 177,438,361 | 177.44 MB | 177,715,854 | `4b6bfa3a12cc3c4e0a54f2ab3ec4ca7a842b09e5c7ecfc8e7ca0ac6cc8c11468` |
| Dense `model.dense.fp16.safetensors` | 1,254,196,060 | 1,254.20 MB | 1,254,473,553 | `b946bddc0bc7684b2803a83140271cf605607425c9726efcb29090836ec265a4` |

The dense file is 7.068× the packed file. Its larger on-disk size trades for direct CUDA loading without constructing a full FP32 model on the host. The conversion took 21.692 s and peaked at 1,463.04 MiB process RSS; it left the packed SHA-256 equal to the existing manifest. The exact converter record is [`conversion-results.json`](conversion-results.json).

## Transcript and WER

All 24 timed outputs (12 first calls plus 12 second calls) were byte-for-byte identical across both formats and both cache states. Every output had WER `0.000` against the reference after case/punctuation normalization. The transcript was:

> And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.

## Reproduction and raw evidence

```bash
./.venv/bin/python -m unittest discover -s experiments/phonon2-gpu -p 'test_dense_checkpoint.py'
./.venv/bin/python experiments/phonon2-gpu/convert_dense_fp16.py
./.venv/bin/python experiments/phonon2-gpu/benchmark_checkpoint_paths.py
```

- [`checkpoint-results.json`](checkpoint-results.json) contains every launch's cache residency, timings, transcripts/WER, RSS and GPU memory samples, and artifact sizes.
- [`checkpoint-benchmark.log`](checkpoint-benchmark.log) contains the command, repo-local cache environment, engine output, and raw per-launch records.
- [`conversion-results.json`](conversion-results.json) records the source and sidecar hashes, sizes, tensor count, conversion time, and converter peak RSS.
- [`convert_dense_fp16.py`](convert_dense_fp16.py) writes and validates the dense sidecar through a same-directory temporary file and atomic replacement. Packed is the default/reference path; `PHONON2_CHECKPOINT_FORMAT=dense-fp16` explicitly opts in, and an explicit dense request never falls back.
