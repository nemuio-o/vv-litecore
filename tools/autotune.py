#!/usr/bin/env python3
"""
Cross-OS CPU / GPU / Hybrid / Dual auto-tuner for vv-litecore (v0.2.1).
Probes available execution providers and GPU hardware metadata, adapts the
search grid to the host tier, optionally runs Phase 4 per-GPU deep calibration
(dynamic chunk tradeoff sweep, ORT I/O Binding, CUDA Graph, optional TensorRT
FP16 with persistent disk cache and audio-length sanity guard), and saves the
winning profile to vv-ttfa.env.
Zero external dependencies (Python 3 stdlib only).
"""
import argparse
import json
import os
import platform
import re
import statistics
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TEST_TEXTS = [
    ("len20", "今日はいい天気ですね。お散歩に行きましょう。"),
    ("len20_no_punc", "今日はいい天気なのでこれから公園に行きます"),
    (
        "len100",
        "人工知能や音声合成技術の進歩により、私たちの生活はますます便利になっています。"
        "特にCPUだけで動く低遅延なリアルタイム読み上げは、サーバーコストを抑えながら快適な会話体験を実現するために非常に重要です。",
    ),
]

SERVE_RE = re.compile(
    r"serve #(\d+) TTFA=([\d.]+) ms \| total=([\d.]+) ms \| audio=([\d.]+) ms"
)

CLEAR_ENV_KEYS = (
    "VV_THREADS",
    "VV_DEVICE",
    "VV_PROFILE",
    "VV_GPU_BACKEND",
    "VV_GPU_DEVICE_ID",
    "VV_GPU_GFI",
    "VV_GPU_SEGMENT_SECS",
    "VV_GPU_UNIT_MORAS",
    "VV_GPU_IO_BINDING",
    "VV_GPU_CUDA_GRAPH",
    "VV_GPU_TRT",
    "VV_GPU_FP16",
    "VV_GPU_TRT_CACHE_DIR",
    "VV_TTFA_DECODE_THREADS",
    "VV_TTFA_FORCE_STOP",
    "VV_TTFA_NO_CPU_ARENA",
)

PERSIST_GPU_KEYS = (
    "VV_GPU_GFI",
    "VV_GPU_SEGMENT_SECS",
    "VV_GPU_UNIT_MORAS",
    "VV_GPU_IO_BINDING",
    "VV_GPU_CUDA_GRAPH",
    "VV_GPU_TRT",
    "VV_GPU_FP16",
    "VV_GPU_TRT_CACHE_DIR",
)


def default_bin_path() -> Path:
    exe = "bot_stream.exe" if os.name == "nt" else "bot_stream"
    release_root = ROOT / exe
    if release_root.is_file():
        return release_root
    return ROOT / "voicevox_core" / "target" / "release" / "examples" / exe


def probe_devices(bin_path: Path, ort_path: Path | None) -> dict[str, bool]:
    cmd = [str(bin_path), "--list-devices"]
    if ort_path:
        cmd += ["--onnxruntime", str(ort_path)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(ROOT),
            timeout=30,
        )
        if proc.returncode != 0:
            return {"cpu": True, "cuda": False, "dml": False}
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        return {
            "cpu": bool(data.get("cpu", True)),
            "cuda": bool(data.get("cuda", False)),
            "dml": bool(data.get("dml", False)),
        }
    except Exception:
        return {"cpu": True, "cuda": False, "dml": False}


def probe_gpu_info() -> list[dict[str, str]] | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        gpus: list[dict[str, str]] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                gpus.append({"name": parts[0], "memory": parts[1], "compute_cap": parts[2]})
            elif parts:
                gpus.append({"name": parts[0]})
        return gpus or None
    except Exception:
        return None


def is_audio_sane(candidate: dict, baseline: dict) -> bool:
    for name, _ in TEST_TEXTS:
        cand_audio = candidate["summary"][name].get("audio_med", 0.0)
        base_audio = baseline["summary"][name].get("audio_med", 0.0)
        if cand_audio <= 200.0:
            return False
        if base_audio > 0.0:
            ratio = cand_audio / base_audio
            if ratio < 0.85 or ratio > 1.15:
                return False
    return True


def run_candidate(
    bin_path: Path,
    ort_path: Path | None,
    vvm_path: Path | None,
    dict_dir: Path | None,
    style_id: int,
    device: str,
    profile: str,
    threads: int,
    gpu_backend: str | None,
    gpu_device_id: int | None,
    extra_env: dict[str, str],
    runs: int,
    ready_timeout: float = 90.0,
) -> dict:
    cmd = [
        str(bin_path),
        "--serve-stdio",
        "--style-id",
        str(style_id),
        "--device",
        device,
        "--profile",
        profile,
        "--threads",
        str(threads),
    ]
    if ort_path:
        cmd += ["--onnxruntime", str(ort_path)]
    if vvm_path:
        cmd += ["--vvm", str(vvm_path)]
    if dict_dir:
        cmd += ["--dict-dir", str(dict_dir)]
    if gpu_backend and gpu_backend != "auto":
        cmd += ["--gpu-backend", gpu_backend]
    if gpu_device_id is not None:
        cmd += ["--gpu-device-id", str(gpu_device_id)]

    env = os.environ.copy()
    # Prevent an old vv-ttfa.env from biasing the sweep.
    env["VV_PROFILE_ENV"] = str(ROOT / "__nonexistent_profile__.env")
    for k in CLEAR_ENV_KEYS:
        env.pop(k, None)
    env.update(extra_env)

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        cwd=str(ROOT),
    )

    ready_evt = threading.Event()
    metrics: list[tuple[int, float, float, float]] = []
    stderr_lines: list[str] = []

    def stderr_reader() -> None:
        assert proc.stderr is not None
        for raw in proc.stderr:
            line = raw.decode("utf-8", errors="replace").strip()
            stderr_lines.append(line)
            if "serve ready" in line:
                ready_evt.set()
            m = SERVE_RE.search(line)
            if m:
                metrics.append(
                    (int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))
                )

    t_err = threading.Thread(target=stderr_reader, daemon=True)
    t_err.start()

    if not ready_evt.wait(timeout=ready_timeout):
        proc.kill()
        raise RuntimeError(
            f"bot_stream failed to become ready (device={device}, profile={profile}, threads={threads}, env={extra_env}):\n"
            + "\n".join(stderr_lines[-20:])
        )
    ready_ms = (time.perf_counter() - t0) * 1000.0

    def read_exact(n: int) -> bytes:
        assert proc.stdout is not None
        chunks = []
        rem = n
        while rem > 0:
            part = proc.stdout.read(rem)
            if not part:
                raise RuntimeError("Unexpected EOF from bot_stream stdout")
            chunks.append(part)
            rem -= len(part)
        return b"".join(chunks)

    def synthesize_one(text: str) -> tuple[float, float, float]:
        assert proc.stdin is not None
        before = len(metrics)
        proc.stdin.write((text + "\n").encode("utf-8"))
        proc.stdin.flush()
        while True:
            hdr = read_exact(4)
            length = struct.unpack("<I", hdr)[0]
            if length == 0:
                break
            read_exact(length)
        for _ in range(50):
            if len(metrics) > before:
                break
            time.sleep(0.002)
        if len(metrics) == before:
            raise RuntimeError("Missing stderr timing line from bot_stream")
        _, ttfa, total, audio = metrics[-1]
        return ttfa, total, audio

    try:
        # Warmup once per sentence
        for _, txt in TEST_TEXTS:
            synthesize_one(txt)

        buckets: dict[str, dict[str, list[float]]] = {
            name: {"ttfa": [], "total": [], "audio": [], "rtf": []}
            for name, _ in TEST_TEXTS
        }
        for _ in range(runs):
            for name, txt in TEST_TEXTS:
                ttfa, total, audio = synthesize_one(txt)
                buckets[name]["ttfa"].append(ttfa)
                buckets[name]["total"].append(total)
                buckets[name]["audio"].append(audio)
                buckets[name]["rtf"].append(total / max(1.0, audio))
    finally:
        if proc.stdin:
            try:
                proc.stdin.close()
            except OSError:
                pass
        proc.wait(timeout=15)
        t_err.join(timeout=2)

    summary = {}
    for name, b in buckets.items():
        summary[name] = {
            "ttfa_med": round(statistics.median(b["ttfa"]), 2),
            "ttfa_min": round(min(b["ttfa"]), 2),
            "ttfa_max": round(max(b["ttfa"]), 2),
            "total_med": round(statistics.median(b["total"]), 1),
            "audio_med": round(statistics.median(b["audio"]), 1),
            "rtf_med": round(statistics.median(b["rtf"]), 3),
        }

    return {
        "device": device,
        "profile": profile,
        "threads": threads,
        "extra_env": dict(extra_env),
        "ready_ms": round(ready_ms),
        "summary": summary,
    }


def score_candidate(c: dict, target_ttfa: float) -> tuple:
    s = c["summary"]
    ttfa_20 = s["len20"]["ttfa_med"]
    ttfa_np = s["len20_no_punc"]["ttfa_med"]
    total_20 = s["len20"]["total_med"]
    total_100 = s["len100"]["total_med"]
    worst_20 = max(ttfa_20, ttfa_np)
    # Prefer configs meeting target TTFA with lowest total latency.
    meets = 0 if worst_20 <= target_ttfa else 1
    if meets == 0:
        return (0, total_20 + total_100 * 0.2, worst_20)
    return (1, worst_20, total_20 + total_100 * 0.1)


def print_result(r: dict, tag: str = "") -> None:
    s = r["summary"]
    prefix = f"[{tag}] " if tag else ""
    print(
        f"    -> {prefix}[{r['device']}/{r['profile']}] len20 TTFA={s['len20']['ttfa_med']:.1f}ms Total={s['len20']['total_med']:.0f}ms | "
        f"no_punc={s['len20_no_punc']['ttfa_med']:.1f}ms | len100={s['len100']['ttfa_med']:.1f}ms ({s['len100']['total_med']:.0f}ms)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Auto-tune vv-litecore CPU / GPU / Hybrid / Dual settings for this machine."
    )
    parser.add_argument("--bin", type=Path, default=default_bin_path())
    parser.add_argument("--ort", type=Path, default=None)
    parser.add_argument("--vvm", type=Path, default=None)
    parser.add_argument("--dict-dir", type=Path, default=None)
    parser.add_argument("--style-id", type=int, default=3)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--target-ttfa-ms", type=float, default=40.0)
    parser.add_argument("--sample-rate", type=int, choices=[24000, 48000], default=24000)
    parser.add_argument("--device", choices=["auto", "cpu", "gpu", "dual"], default="auto")
    parser.add_argument("--gpu-backend", choices=["auto", "cuda", "dml"], default="auto")
    parser.add_argument("--gpu-device-id", type=int, default=None)
    parser.add_argument(
        "--profile",
        choices=["auto", "low-ram", "balanced", "max-speed", "hybrid", "gpu", "dual"],
        default="auto",
    )
    parser.add_argument(
        "--gpu-deep",
        action="store_true",
        help="Run Phase 4 per-GPU calibration (chunk sweep, I/O Binding, CUDA Graph) during initial setup.",
    )
    parser.add_argument(
        "--try-trt",
        action="store_true",
        help="Also benchmark TensorRT FP16 (with persistent disk cache dl/_trt_cache) in Phase 4.",
    )
    parser.add_argument("--out-env", type=Path, default=ROOT / "vv-ttfa.env")
    parser.add_argument("--out-json", type=Path, default=ROOT / "vv-ttfa-profile.json")
    args = parser.parse_args()

    if not args.bin.is_file():
        print(f"Error: binary not found: {args.bin}", file=sys.stderr)
        return 1

    cores = os.cpu_count() or 4
    devices = probe_devices(args.bin, args.ort)
    gpu_info = probe_gpu_info()
    gpu_available = devices["cuda"] or devices["dml"]
    if args.gpu_backend == "cuda":
        gpu_available = devices["cuda"]
    elif args.gpu_backend == "dml":
        gpu_available = devices["dml"]

    print(
        f"[autotune] Detected {cores} logical CPUs on {platform.system()} ({platform.machine()}) | "
        f"devices={devices} | gpu_info={gpu_info} | requested device={args.device} profile={args.profile}"
    )

    if cores <= 4:
        thread_grid = sorted({1, max(1, cores // 2), cores})
    else:
        thread_grid = sorted({max(2, cores // 2), max(2, (cores * 3) // 4), min(16, cores)})

    if args.profile == "low-ram":
        thread_grid = sorted({t for t in thread_grid if t <= 4} or {min(4, cores)})

    results: list[dict] = []
    cpu_results: list[dict] = []
    gpu_results: list[dict] = []

    want_cpu = args.device in ("auto", "cpu") or (args.device in ("gpu", "dual") and not gpu_available)
    if args.device in ("gpu", "dual") and not gpu_available:
        print(f"[autotune] WARNING: Requested {args.device} mode requires GPU backend, not available in loaded ORT; falling back to CPU.")

    if want_cpu:
        cpu_profile = args.profile if args.profile in ("low-ram", "balanced", "max-speed") else "balanced"
        print(
            f"[autotune] Phase 1 CPU thread grid: {thread_grid} "
            f"(profile={cpu_profile}, runs={args.runs}, target<={args.target_ttfa_ms:.0f} ms)"
        )
        for t in thread_grid:
            env_cfg: dict[str, str] = {"VV_TTFA_FORCE_STOP": "0" if cpu_profile == "max-speed" else "1"}
            if cpu_profile == "low-ram":
                env_cfg["VV_TTFA_NO_CPU_ARENA"] = "1"
            print(f"  Testing cpu threads={t}, env={env_cfg} ...", flush=True)
            r = run_candidate(
                args.bin,
                args.ort,
                args.vvm,
                args.dict_dir,
                args.style_id,
                "cpu",
                cpu_profile,
                t,
                None,
                None,
                env_cfg,
                args.runs,
            )
            results.append(r)
            cpu_results.append(r)
            print_result(r)

        best_cpu = min(cpu_results, key=lambda c: score_candidate(c, args.target_ttfa_ms))
        best_t = best_cpu["threads"]

        phase2: list[dict[str, str]] = []
        if cpu_profile != "low-ram":
            alt_fs = "1" if cpu_profile == "max-speed" else "0"
            phase2.append({"VV_TTFA_FORCE_STOP": alt_fs})
        if cores <= 4 and cpu_profile != "low-ram":
            phase2.append({"VV_TTFA_FORCE_STOP": "1", "VV_TTFA_NO_CPU_ARENA": "1"})
        if cores > 4 and best_t + 2 <= cores:
            phase2.append({"VV_TTFA_FORCE_STOP": "1", "VV_TTFA_DECODE_THREADS": str(best_t + 2)})
        if cores > 4 and best_t - 2 >= 2:
            phase2.append({"VV_TTFA_FORCE_STOP": "1", "VV_TTFA_DECODE_THREADS": str(best_t - 2)})

        if phase2:
            print(f"[autotune] Phase 2 CPU fine-tuning around threads={best_t} ...")
            for env_cfg in phase2:
                print(f"  Testing cpu threads={best_t}, env={env_cfg} ...", flush=True)
                r = run_candidate(
                    args.bin,
                    args.ort,
                    args.vvm,
                    args.dict_dir,
                    args.style_id,
                    "cpu",
                    cpu_profile,
                    best_t,
                    None,
                    None,
                    env_cfg,
                    args.runs,
                )
                results.append(r)
                cpu_results.append(r)
                print_result(r)

    want_gpu = gpu_available and args.device in ("auto", "gpu", "dual")
    if want_gpu:
        gpu_threads = (
            min(cpu_results, key=lambda c: score_candidate(c, args.target_ttfa_ms))["threads"]
            if cpu_results
            else max(1, min(12, (cores * 3) // 4))
        )
        gpu_modes: list[tuple[str, str, str]] = []
        if args.device == "dual" or args.profile == "dual":
            gpu_modes = [("dual", "dual", "0")]
        elif args.profile == "hybrid":
            gpu_modes = [("gpu", "hybrid", "0")]
        elif args.profile == "gpu":
            gpu_modes = [("gpu", "gpu", "1")]
        else:
            gpu_modes = [("gpu", "hybrid", "0"), ("gpu", "gpu", "1"), ("dual", "dual", "0")]

        print(f"[autotune] Phase 3 GPU / Hybrid / Dual benchmark (threads={gpu_threads}, backend={args.gpu_backend}) ...")
        for dev_mode, prof_name, gfi_flag in gpu_modes:
            env_cfg = {"VV_GPU_GFI": gfi_flag, "VV_TTFA_FORCE_STOP": "1"}
            print(f"  Testing device={dev_mode} profile={prof_name} (VV_GPU_GFI={gfi_flag}) ...", flush=True)
            try:
                r = run_candidate(
                    args.bin,
                    args.ort,
                    args.vvm,
                    args.dict_dir,
                    args.style_id,
                    dev_mode,
                    prof_name,
                    gpu_threads,
                    args.gpu_backend,
                    args.gpu_device_id,
                    env_cfg,
                    args.runs,
                )
                results.append(r)
                gpu_results.append(r)
                print_result(r)
            except Exception as exc:
                print(f"    -> skipped ({dev_mode}/{prof_name} init failed): {exc}")

    # Phase 4: Per-GPU real-hardware deep calibration (initial setup only)
    if (args.gpu_deep or args.try_trt) and gpu_results:
        base = min(gpu_results, key=lambda c: score_candidate(c, args.target_ttfa_ms))
        best_gpu = base
        base_dev = base["device"]
        base_prof = base["profile"]
        base_threads = base["threads"]
        cur_env = dict(base["extra_env"])
        is_cuda = devices["cuda"] and args.gpu_backend != "dml"

        print(
            f"[autotune] Phase 4 Per-GPU deep calibration "
            f"(baseline={base_dev}/{base_prof}, cuda={is_cuda}, try_trt={args.try_trt}) ..."
        )

        # 4a: Dynamic chunk tradeoff sweep
        chunk_grid = [("0.6", "24"), ("1.2", "48"), ("2.0", "64")]
        chunk_best = best_gpu
        for seg_s, moras in chunk_grid:
            test_env = dict(cur_env)
            test_env["VV_GPU_SEGMENT_SECS"] = seg_s
            test_env["VV_GPU_UNIT_MORAS"] = moras
            print(f"  [4a chunk] seg={seg_s}s moras={moras} ...", flush=True)
            try:
                r = run_candidate(
                    args.bin,
                    args.ort,
                    args.vvm,
                    args.dict_dir,
                    args.style_id,
                    base_dev,
                    base_prof,
                    base_threads,
                    args.gpu_backend,
                    args.gpu_device_id,
                    test_env,
                    args.runs,
                )
                if is_audio_sane(r, base):
                    results.append(r)
                    print_result(r, f"chunk {seg_s}s/{moras}m")
                    if score_candidate(r, args.target_ttfa_ms) < score_candidate(chunk_best, args.target_ttfa_ms):
                        chunk_best = r
                else:
                    print("    -> rejected (audio length sanity check failed)")
            except Exception as exc:
                print(f"    -> skipped (chunk {seg_s}s/{moras}m failed): {exc}")
        best_gpu = chunk_best
        cur_env = dict(best_gpu["extra_env"])

        # 4b: ORT I/O Binding
        io_env = dict(cur_env)
        io_env["VV_GPU_IO_BINDING"] = "1"
        print("  [4b I/O Binding] VV_GPU_IO_BINDING=1 ...", flush=True)
        try:
            r = run_candidate(
                args.bin,
                args.ort,
                args.vvm,
                args.dict_dir,
                args.style_id,
                base_dev,
                base_prof,
                base_threads,
                args.gpu_backend,
                args.gpu_device_id,
                io_env,
                args.runs,
            )
            if is_audio_sane(r, base):
                results.append(r)
                print_result(r, "io_binding")
                if score_candidate(r, args.target_ttfa_ms) < score_candidate(best_gpu, args.target_ttfa_ms):
                    best_gpu = r
                    cur_env = dict(best_gpu["extra_env"])
            else:
                print("    -> rejected (audio length sanity check failed)")
        except Exception as exc:
            print(f"    -> skipped (I/O Binding failed): {exc}")

        # 4c: CUDA Graph (CUDA only)
        if is_cuda:
            cg_env = dict(cur_env)
            cg_env["VV_GPU_CUDA_GRAPH"] = "1"
            print("  [4c CUDA Graph] VV_GPU_CUDA_GRAPH=1 ...", flush=True)
            try:
                r = run_candidate(
                    args.bin,
                    args.ort,
                    args.vvm,
                    args.dict_dir,
                    args.style_id,
                    base_dev,
                    base_prof,
                    base_threads,
                    args.gpu_backend,
                    args.gpu_device_id,
                    cg_env,
                    args.runs,
                )
                if is_audio_sane(r, base):
                    results.append(r)
                    print_result(r, "cuda_graph")
                    if score_candidate(r, args.target_ttfa_ms) < score_candidate(best_gpu, args.target_ttfa_ms):
                        best_gpu = r
                        cur_env = dict(best_gpu["extra_env"])
                else:
                    print("    -> rejected (audio length sanity check failed)")
            except Exception as exc:
                print(f"    -> skipped (CUDA Graph failed): {exc}")

        # 4d: TensorRT + FP16 with persistent disk cache (opt-in --try-trt)
        if args.try_trt and is_cuda:
            trt_env = dict(cur_env)
            trt_env["VV_GPU_TRT"] = "1"
            trt_env["VV_GPU_FP16"] = "1"
            trt_env["VV_GPU_TRT_CACHE_DIR"] = "dl/_trt_cache"
            print("  [4d TensorRT FP16] compiling/loading engine cache (timeout=180s) ...", flush=True)
            try:
                r = run_candidate(
                    args.bin,
                    args.ort,
                    args.vvm,
                    args.dict_dir,
                    args.style_id,
                    base_dev,
                    base_prof,
                    base_threads,
                    args.gpu_backend,
                    args.gpu_device_id,
                    trt_env,
                    args.runs,
                    ready_timeout=180.0,
                )
                if is_audio_sane(r, base):
                    results.append(r)
                    print_result(r, "trt_fp16")
                    if score_candidate(r, args.target_ttfa_ms) < score_candidate(best_gpu, args.target_ttfa_ms):
                        best_gpu = r
                else:
                    print("    -> rejected (audio length sanity check failed)")
            except Exception as exc:
                print(f"    -> skipped (TensorRT FP16 failed): {exc}")

    if not results:
        print("Error: no benchmark candidates succeeded.", file=sys.stderr)
        return 1

    winner = min(results, key=lambda c: score_candidate(c, args.target_ttfa_ms))
    ws = winner["summary"]
    wt = winner["threads"]
    wdev = winner["device"]
    wprof = winner["profile"]
    wenv = winner["extra_env"]

    env_lines = [
        f"# Generated by tools/autotune.py on {platform.system()} ({platform.machine()}, {cores} logical CPUs)",
    ]
    if gpu_info:
        env_lines.append(f"# GPU: {gpu_info}")
    env_lines += [
        f"# device={wdev} profile={wprof} | len20 TTFA={ws['len20']['ttfa_med']:.1f} ms | Total={ws['len20']['total_med']:.1f} ms | RTF={ws['len20']['rtf_med']:.3f}",
        f"# len20_no_punc TTFA={ws['len20_no_punc']['ttfa_med']:.1f} ms | len100 TTFA={ws['len100']['ttfa_med']:.1f} ms ({ws['len100']['total_med']:.1f} ms)",
        f"VV_DEVICE={wdev}",
        f"VV_PROFILE={wprof}",
        f"VV_THREADS={wt}",
        f"VV_TTFA_FORCE_STOP={wenv.get('VV_TTFA_FORCE_STOP', '1')}",
    ]
    if "VV_TTFA_DECODE_THREADS" in wenv:
        env_lines.append(f"VV_TTFA_DECODE_THREADS={wenv['VV_TTFA_DECODE_THREADS']}")
    if "VV_TTFA_NO_CPU_ARENA" in wenv:
        env_lines.append(f"VV_TTFA_NO_CPU_ARENA={wenv['VV_TTFA_NO_CPU_ARENA']}")
    if wdev in ("gpu", "dual"):
        env_lines.append(f"VV_GPU_BACKEND={args.gpu_backend}")
        if args.gpu_device_id is not None:
            env_lines.append(f"VV_GPU_DEVICE_ID={args.gpu_device_id}")
        for k in PERSIST_GPU_KEYS:
            if k in wenv:
                env_lines.append(f"{k}={wenv[k]}")
        if "VV_GPU_GFI" not in wenv:
            env_lines.append("VV_GPU_GFI=0")
    env_lines.append("VV_TTFA_NON_PLOSIVE_CTX=192")
    env_lines.append(f"VV_SAMPLE_RATE={args.sample_rate}")
    args.out_env.write_text("\n".join(env_lines) + "\n", encoding="utf-8", newline="\n")

    profile_json = {
        "os": platform.system(),
        "machine": platform.machine(),
        "logical_cpus": cores,
        "detected_devices": devices,
        "gpu_info": gpu_info,
        "target_ttfa_ms": args.target_ttfa_ms,
        "runs": args.runs,
        "gpu_deep": args.gpu_deep,
        "try_trt": args.try_trt,
        "winner": winner,
        "candidates": results,
    }
    args.out_json.write_text(json.dumps(profile_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n[autotune] Winner:")
    print(f"  device={wdev}, profile={wprof}, threads={wt}, env={wenv}")
    print(
        f"  len20={ws['len20']['ttfa_med']:.1f}ms ({ws['len20']['total_med']:.0f}ms) | "
        f"no_punc={ws['len20_no_punc']['ttfa_med']:.1f}ms | len100={ws['len100']['ttfa_med']:.1f}ms ({ws['len100']['total_med']:.0f}ms)"
    )
    print(f"  Saved: {args.out_env}")
    print(f"  Saved: {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
