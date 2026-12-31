#!/usr/bin/env python3
"""
Cross-OS CPU auto-tuner for vv-ttfa-portable.
Calibrates thread counts and ORT settings on the current machine to minimize TTFA
(targeting <= 40 ms where hardware allows), and saves the winner to vv-ttfa.env.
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


def default_bin_path() -> Path:
    exe = "bot_stream.exe" if os.name == "nt" else "bot_stream"
    release_root = ROOT / exe
    if release_root.is_file():
        return release_root
    return ROOT / "voicevox_core" / "target" / "release" / "examples" / exe


def run_candidate(
    bin_path: Path,
    ort_path: Path | None,
    vvm_path: Path | None,
    dict_dir: Path | None,
    style_id: int,
    threads: int,
    extra_env: dict[str, str],
    runs: int,
) -> dict:
    cmd = [str(bin_path), "--serve-stdio", "--style-id", str(style_id), "--threads", str(threads)]
    if ort_path:
        cmd += ["--onnxruntime", str(ort_path)]
    if vvm_path:
        cmd += ["--vvm", str(vvm_path)]
    if dict_dir:
        cmd += ["--dict-dir", str(dict_dir)]

    env = os.environ.copy()
    # Prevent an old vv-ttfa.env from biasing the sweep.
    env["VV_PROFILE_ENV"] = str(ROOT / "__nonexistent_profile__.env")
    env.pop("VV_THREADS", None)
    env.pop("VV_TTFA_DECODE_THREADS", None)
    env.pop("VV_TTFA_FORCE_STOP", None)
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

    if not ready_evt.wait(timeout=60.0):
        proc.kill()
        raise RuntimeError(
            f"bot_stream failed to become ready (threads={threads}, env={extra_env}):\n"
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
            "rtf_med": round(statistics.median(b["rtf"]), 3),
        }

    return {
        "threads": threads,
        "extra_env": extra_env,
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Auto-tune vv-ttfa-portable CPU threads & ORT settings for this PC."
    )
    parser.add_argument("--bin", type=Path, default=default_bin_path())
    parser.add_argument("--ort", type=Path, default=None)
    parser.add_argument("--vvm", type=Path, default=None)
    parser.add_argument("--dict-dir", type=Path, default=None)
    parser.add_argument("--style-id", type=int, default=3)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--target-ttfa-ms", type=float, default=40.0)
    parser.add_argument("--sample-rate", type=int, choices=[24000, 48000], default=24000)
    parser.add_argument("--out-env", type=Path, default=ROOT / "vv-ttfa.env")
    parser.add_argument("--out-json", type=Path, default=ROOT / "vv-ttfa-profile.json")
    args = parser.parse_args()

    if not args.bin.is_file():
        print(f"Error: binary not found: {args.bin}", file=sys.stderr)
        return 1

    cores = os.cpu_count() or 4
    thread_grid = sorted({max(2, cores // 2), max(2, (cores * 3) // 4), min(16, cores)})
    print(f"[autotune] Detected {cores} logical CPUs on {platform.system()} ({platform.machine()})")
    print(f"[autotune] Phase 1 thread grid: {thread_grid} (runs={args.runs}, target<={args.target_ttfa_ms:.0f} ms)")

    results: list[dict] = []
    for t in thread_grid:
        env_cfg = {"VV_TTFA_FORCE_STOP": "1"}
        print(f"  Testing threads={t}, force_stop=1 ...", flush=True)
        r = run_candidate(args.bin, args.ort, args.vvm, args.dict_dir, args.style_id, t, env_cfg, args.runs)
        results.append(r)
        s = r["summary"]
        print(
            f"    -> len20 TTFA={s['len20']['ttfa_med']:.1f}ms Total={s['len20']['total_med']:.0f}ms | "
            f"no_punc={s['len20_no_punc']['ttfa_med']:.1f}ms | len100={s['len100']['ttfa_med']:.1f}ms"
        )

    best = min(results, key=lambda c: score_candidate(c, args.target_ttfa_ms))
    best_t = best["threads"]

    # Phase 2 fine-tuning around best thread count
    phase2: list[dict[str, str]] = [{"VV_TTFA_FORCE_STOP": "0"}]
    if best_t + 2 <= cores:
        phase2.append({"VV_TTFA_FORCE_STOP": "1", "VV_TTFA_DECODE_THREADS": str(best_t + 2)})
    if best_t - 2 >= 2:
        phase2.append({"VV_TTFA_FORCE_STOP": "1", "VV_TTFA_DECODE_THREADS": str(best_t - 2)})

    print(f"[autotune] Phase 2 fine-tuning around threads={best_t} ...")
    for env_cfg in phase2:
        print(f"  Testing threads={best_t}, env={env_cfg} ...", flush=True)
        r = run_candidate(args.bin, args.ort, args.vvm, args.dict_dir, args.style_id, best_t, env_cfg, args.runs)
        results.append(r)
        s = r["summary"]
        print(
            f"    -> len20 TTFA={s['len20']['ttfa_med']:.1f}ms Total={s['len20']['total_med']:.0f}ms | "
            f"no_punc={s['len20_no_punc']['ttfa_med']:.1f}ms | len100={s['len100']['ttfa_med']:.1f}ms"
        )

    winner = min(results, key=lambda c: score_candidate(c, args.target_ttfa_ms))
    ws = winner["summary"]
    wt = winner["threads"]
    wenv = winner["extra_env"]

    env_lines = [
        f"# Generated by tools/autotune.py on {platform.system()} ({platform.machine()}, {cores} logical CPUs)",
        f"# len20 TTFA={ws['len20']['ttfa_med']:.1f} ms | Total={ws['len20']['total_med']:.1f} ms | RTF={ws['len20']['rtf_med']:.3f}",
        f"# len20_no_punc TTFA={ws['len20_no_punc']['ttfa_med']:.1f} ms | len100 TTFA={ws['len100']['ttfa_med']:.1f} ms",
        f"VV_THREADS={wt}",
        f"VV_TTFA_FORCE_STOP={wenv.get('VV_TTFA_FORCE_STOP', '1')}",
    ]
    if "VV_TTFA_DECODE_THREADS" in wenv:
        env_lines.append(f"VV_TTFA_DECODE_THREADS={wenv['VV_TTFA_DECODE_THREADS']}")
    env_lines.append("VV_TTFA_NON_PLOSIVE_CTX=192")
    env_lines.append(f"VV_SAMPLE_RATE={args.sample_rate}")
    args.out_env.write_text("\n".join(env_lines) + "\n", encoding="utf-8", newline="\n")

    profile = {
        "os": platform.system(),
        "machine": platform.machine(),
        "logical_cpus": cores,
        "target_ttfa_ms": args.target_ttfa_ms,
        "runs": args.runs,
        "winner": winner,
        "candidates": results,
    }
    args.out_json.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n[autotune] Winner:")
    print(f"  threads={wt}, env={wenv}")
    print(
        f"  len20={ws['len20']['ttfa_med']:.1f}ms ({ws['len20']['total_med']:.0f}ms) | "
        f"no_punc={ws['len20_no_punc']['ttfa_med']:.1f}ms | len100={ws['len100']['ttfa_med']:.1f}ms"
    )
    print(f"  Saved: {args.out_env}")
    print(f"  Saved: {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
