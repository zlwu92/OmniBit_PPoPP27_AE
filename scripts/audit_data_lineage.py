#!/usr/bin/env python3
"""Validate the exact regex -> shard -> Pablo/basis data closure used by AE."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def nonempty_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def basis_matches_input_samples(input_path: Path, basis: list[Path], words: int) -> bool:
    """Check the BitGen 32-byte -> eight uint32 transpose at fixed positions."""
    positions = (0, words // 2, words - 1)
    with input_path.open("rb") as input_stream:
        for position in positions:
            input_stream.seek(position * 32)
            block = input_stream.read(32)
            if len(block) != 32:
                return False
            for bit, basis_path in enumerate(basis):
                expected = 0
                for byte_index, value in enumerate(block):
                    expected |= ((value >> (7 - bit)) & 1) << (31 - byte_index)
                with basis_path.open("rb") as basis_stream:
                    basis_stream.seek(position * 9)
                    token = basis_stream.read(8)
                if len(token) != 8 or int(token, 16) != expected:
                    return False
    return True


def audit(root: Path, upstream: Path | None, with_hashes: bool) -> dict[str, object]:
    config = json.loads((root / "configs" / "workloads.yaml").read_text(encoding="utf-8"))
    percentages = config["percent_shards"]
    rows: list[dict[str, object]] = []
    errors: list[str] = []

    for app in config["applications"]:
        name = app["name"]
        bitgen_name = app["bitgen_name"]
        omnibit_name = app["omnibit_name"]
        regex_path = root / "baseline" / "BitGen" / "datasets" / app["experiment_regex"]
        input_path = root / "baseline" / "BitGen" / "datasets" / app["input"]
        sample_dir = root / "baseline" / "BitGen" / "sampled_regexes" / bitgen_name
        pablo_dir = root / "data" / "omnibit" / "pablo" / omnibit_name
        basis_dir = root / "data" / "omnibit" / "basis" / omnibit_name

        required = [regex_path, input_path]
        required.extend(root / "baseline" / "BitGen" / "datasets" / path for path in app["regex_chain"])
        required.append(root / "baseline" / "BitGen" / "datasets" / app["source_automaton"])
        missing = [str(path.relative_to(root)) for path in required if not path.is_file()]

        shards: list[Path] = []
        for pct in percentages:
            path = sample_dir / f"{app['sample_prefix']}.{pct}pct"
            shards.append(path)
            if not path.is_file():
                missing.append(str(path.relative_to(root)))

        pablo = [pablo_dir / f"code_0_sample_{pct}_pct.pablo" for pct in percentages]
        basis = [basis_dir / f"basic_stream_{config['basis_words']}_{index}.in" for index in range(8)]
        missing.extend(str(path.relative_to(root)) for path in pablo + basis if not path.is_file())
        if missing:
            errors.extend(f"{name}: missing {path}" for path in missing)
            rows.append({"app": name, "status": "missing", "missing": missing})
            continue

        regex_lines = nonempty_lines(regex_path)
        shard_lines = [nonempty_lines(path) for path in shards]
        flattened = [line for part in shard_lines for line in part]
        if flattened != regex_lines:
            errors.append(f"{name}: ordered percentage shards do not reconstruct experiment_regex")

        basis_line_counts = []
        for path in basis:
            with path.open("rb") as stream:
                basis_line_counts.append(sum(1 for _ in stream))
        if any(count != config["basis_words"] for count in basis_line_counts):
            errors.append(f"{name}: invalid basis line counts {basis_line_counts}")
        basis_samples_match = basis_matches_input_samples(
            input_path, basis, config["basis_words"]
        )
        if not basis_samples_match:
            errors.append(f"{name}: sampled basis words do not match the byte-stream input")

        row: dict[str, object] = {
            "app": name,
            "status": "ok",
            "regex_count": len(regex_lines),
            "shard_counts": [len(lines) for lines in shard_lines],
            "shards_reconstruct_regex": flattened == regex_lines,
            "input_bytes_on_disk": input_path.stat().st_size,
            "pablo_files": len(pablo),
            "basis_files": len(basis),
            "basis_words_each": min(basis_line_counts),
            "basis_samples_match_input": basis_samples_match,
        }
        if with_hashes:
            row["sha256"] = {
                "experiment_regex": sha256(regex_path),
                "input": sha256(input_path),
                "shards": [sha256(path) for path in shards],
                "pablo": [sha256(path) for path in pablo],
                "basis": [sha256(path) for path in basis],
            }
        if upstream is not None:
            comparisons = []
            pairs = [(regex_path, upstream / "datasets" / app["experiment_regex"])]
            pairs.extend((path, upstream / "sampled_regexes" / bitgen_name / path.name) for path in shards)
            pairs.extend((path, upstream / ".tmp1" / "samples" / omnibit_name / path.name) for path in pablo)
            pairs.extend((path, upstream / ".basis" / omnibit_name / path.name) for path in basis)
            for local, source in pairs:
                comparisons.append(source.is_file() and sha256(local) == sha256(source))
            row["byte_identical_to_upstream"] = all(comparisons)
            if not row["byte_identical_to_upstream"]:
                errors.append(f"{name}: one or more artifact files differ from upstream")
        rows.append(row)

    return {"schema_version": 1, "ok": not errors, "applications": rows, "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--upstream-bitgen", type=Path)
    parser.add_argument("--hashes", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.root.resolve(), args.upstream_bitgen.resolve() if args.upstream_bitgen else None, args.hashes)
    payload = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
