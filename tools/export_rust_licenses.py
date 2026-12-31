#!/usr/bin/env python3
"""Export license metadata and full license texts for runtime Rust dependencies.

Runs `cargo tree` to collect the exact normal (runtime) dependency graph for
`voicevox_core` with `--features load-onnxruntime`, resolves package metadata
via `cargo metadata`, and writes a consolidated UTF-8 text report containing
each crate's license expression and full bundled LICENSE/LICENCE/COPYING/NOTICE
file contents.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import subprocess
import sys


LICENSE_PREFIXES = ("LICENSE", "LICENCE", "COPYING", "NOTICE")


def parse_tree_package(line: str) -> tuple[str, str] | None:
    """Parse a `cargo tree --prefix none -f "{p}"` line into (name, version)."""
    text = line.strip()
    if not text:
        return None
    if text.endswith(" (*)"):
        text = text[:-4].strip()
    # Drop trailing path/url annotation in parentheses, e.g. "(C:\...)" or "(https://...)"
    parts = text.split()
    if len(parts) < 2:
        return None
    name = parts[0]
    ver = parts[1]
    if ver.startswith("v"):
        ver = ver[1:]
    return name, ver


def find_license_files(crate_dir: pathlib.Path, explicit_license_file: str | None) -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()

    if explicit_license_file:
        p = (crate_dir / explicit_license_file).resolve()
        if p.is_file():
            found.append(p)
            seen.add(p)

    if crate_dir.is_dir():
        for entry in sorted(crate_dir.iterdir(), key=lambda x: x.name.lower()):
            if not entry.is_file():
                continue
            upper = entry.name.upper()
            if any(upper.startswith(prefix) for prefix in LICENSE_PREFIXES):
                resolved = entry.resolve()
                if resolved not in seen:
                    found.append(resolved)
                    seen.add(resolved)
    return found


def run_cmd(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        sys.stderr.write(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n")
        if proc.stderr:
            sys.stderr.write(proc.stderr + "\n")
        sys.exit(proc.returncode)
    return proc.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description="Export runtime Rust dependency licenses.")
    parser.add_argument(
        "--manifest-path",
        default="voicevox_core/Cargo.toml",
        help="Path to Cargo.toml (default: voicevox_core/Cargo.toml)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output file path for the consolidated license report",
    )
    args = parser.parse_args()

    manifest = str(pathlib.Path(args.manifest_path).resolve())

    tree_out = run_cmd([
        "cargo", "tree",
        "--manifest-path", manifest,
        "-p", "voicevox_core",
        "--features", "load-onnxruntime",
        "--edges", "normal",
        "--prefix", "none",
        "-f", "{p}",
    ])

    linked_keys: set[tuple[str, str]] = set()
    for line in tree_out.splitlines():
        parsed = parse_tree_package(line)
        if parsed is not None:
            linked_keys.add(parsed)

    meta_out = run_cmd([
        "cargo", "metadata",
        "--manifest-path", manifest,
        "--format-version", "1",
    ])
    meta = json.loads(meta_out)

    pkg_map: dict[tuple[str, str], dict] = {}
    for pkg in meta["packages"]:
        key = (pkg["name"], pkg["version"])
        pkg_map[key] = pkg

    matched: list[dict] = []
    missing: list[tuple[str, str]] = []
    for key in sorted(linked_keys):
        pkg = pkg_map.get(key)
        if pkg is None:
            missing.append(key)
        else:
            matched.append(pkg)

    if missing:
        sys.stderr.write(f"ERROR: Could not match {len(missing)} crate(s) in cargo metadata: {missing}\n")
        return 1

    license_counts: collections.Counter[str] = collections.Counter()
    lines: list[str] = [
        "Third-Party Rust Dependencies License Report",
        "============================================",
        "",
        "Generated from `cargo tree -p voicevox_core --features load-onnxruntime --edges normal`.",
        f"Total runtime crates: {len(matched)}",
        "",
    ]

    for pkg in matched:
        lic = pkg.get("license") or f"FILE:{pkg.get('license_file') or 'UNSPECIFIED'}"
        license_counts[lic] += 1

    lines.append("License Summary:")
    for lic, count in license_counts.most_common():
        lines.append(f"  {count:4d}  {lic}")
    lines.append("")
    lines.append("=" * 72)
    lines.append("")

    embedded_texts = 0
    for pkg in matched:
        name = pkg["name"]
        version = pkg["version"]
        lic = pkg.get("license") or "UNSPECIFIED"
        lic_file = pkg.get("license_file")
        authors = ", ".join(pkg.get("authors") or []) or "(not specified)"
        repo = pkg.get("repository") or "(not specified)"
        crate_dir = pathlib.Path(pkg["manifest_path"]).parent

        lines.append(f"Crate: {name} {version}")
        lines.append(f"License: {lic}")
        if lic_file:
            lines.append(f"License File Field: {lic_file}")
        lines.append(f"Authors: {authors}")
        lines.append(f"Repository: {repo}")

        lic_files = find_license_files(crate_dir, lic_file)
        if lic_files:
            embedded_texts += 1
            for lf in lic_files:
                lines.append(f"--- BEGIN {lf.name} ---")
                try:
                    content = lf.read_text(encoding="utf-8", errors="replace").rstrip()
                except OSError as exc:
                    content = f"(Failed to read {lf}: {exc})"
                lines.append(content)
                lines.append(f"--- END {lf.name} ---")
        else:
            lines.append("(No standalone license file found in crate directory.)")

        lines.append("")
        lines.append("-" * 72)
        lines.append("")

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {out_path} ({len(matched)} crates, {embedded_texts} with embedded license texts)")
    for lic, count in license_counts.most_common():
        print(f"  {count:4d}\t{lic}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
