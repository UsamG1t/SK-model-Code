#!/usr/bin/env python3
"""Local field validation and comparison with a freshly computed CPU reference."""
from pathlib import Path
from datetime import datetime
import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import numpy as np


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader(); writer.writerows(rows)


def header(path):
    values = dict(line.split("=", 1) for line in path.read_text().splitlines())
    if len(values) != len(path.read_text().splitlines()):
        raise ValueError("duplicate header key")
    return values


def checksums(batch, path, expected, build=False, fields=False):
    seen = set()
    for line in path.read_text().splitlines():
        digest, original = line.split(None, 1)
        name = Path(original).name
        local = (batch / ("bin" if "/bin/" in original else "src") / name) if build else \
                (batch / "data" / name if fields else batch / name)
        if name in seen or hashlib.sha256(local.read_bytes()).hexdigest() != digest:
            raise ValueError("checksum mismatch: " + str(local))
        seen.add(name)
    if seen != set(expected):
        raise ValueError("incomplete checksum list: " + str(path))


def read_fields(prefix, h):
    points, frames = int(h["P"]), int(h["frames"])
    shape = (frames, points, points, points)
    fields = []
    for suffix in ["_u.bin", "_err.bin"]:
        path = Path(str(prefix) + suffix)
        if path.stat().st_size != frames * points ** 3 * 4:
            raise ValueError("wrong frame file length: " + str(path))
        array = np.fromfile(path, dtype=np.float32).reshape(shape)
        if not np.isfinite(array).all():
            raise ValueError("nonfinite frame data")
        fields.append(array)
    u = fields[0]
    if np.any(u[:, [0, -1], :, :] != 0) or np.any(u[:, :, :, [0, -1]] != 0):
        raise ValueError("nonzero Dirichlet boundary")
    if not np.array_equal(u[:, :, 0, :], u[:, :, -1, :]):
        raise ValueError("periodic plane mismatch")
    return fields


def invalidate(batch):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for name in ["visualization_comparison.tsv", "visualization_rendered.tsv"]:
        path = batch / name
        if path.exists(): path.rename(path.with_name(name + ".previous_" + stamp))


def collect(batch, cxx):
    series = dict(line.split("\t", 1) for line in (batch / "series.tsv").read_text().splitlines())
    if set(series) != {"expected_cases", "repeats", "scope", "N", "stride", "every", "K", "periods"} or \
            any(series.get(k) != v for k, v in {"expected_cases": "4", "repeats": "1", "scope": "cuda_visualization"}.items()) or \
            any(not series[k].isdigit() or int(series[k]) < 1 for k in ["N", "stride", "every", "K", "periods"]):
        raise ValueError("wrong visual series")
    checksums(batch, batch / "metadata/visualization_scripts.sha256",
              ["config.sh", "visualization_config.sh", "submit.sh", "job.sh", "requested_slots.awk", "series.tsv", "experiments.tsv", "visualize.py"])
    checksums(batch, batch / "metadata/sha256.txt", ["wave_cuda_vis.cu", "wave_vis.cpp", "wave_cuda_vis"], build=True)
    if hashlib.sha256((batch / "experiments.tsv").read_bytes()).hexdigest() != (batch / "metadata/manifest.sha256").read_text().split()[0]:
        raise ValueError("visual manifest changed")
    rows = table(batch / "experiments.tsv")
    if len(rows) != 4 or len({r["case_id"] for r in rows}) != 4 or {(r["L"], r["gpus"]) for r in rows} != {(l, g) for l in ["1", "pi"] for g in ["1", "2"]}:
        raise ValueError("expected GPU1/2 x L1/pi")
    if any(any(r[k] != v for k, v in {"N": series["N"], "K": series["K"], "block": "256", "kind": "visualization",
                                       "prog": "cuda_vis", "procs": "1", "threads": "1", "repeat": "1"}.items()) for r in rows):
        raise ValueError("visual manifest parameters differ from series")
    submissions = table(batch / "jobs.tsv")
    jobs = {r["case_id"]: r["job_id"] for r in submissions}
    if len(jobs) != len(submissions) or len(set(jobs.values())) != len(submissions) or set(jobs) - {r["case_id"] for r in rows}:
        raise ValueError("invalid/duplicate submission")
    statuses, valid, conditions = [], [], set()
    for row in rows:
        case, job = row["case_id"], jobs.get(row["case_id"], "")
        try:
            if not job or (batch / "status" / (case + ".done")).read_text().strip() != job or (batch / "status" / (case + ".failed")).exists():
                raise ValueError("not completed or failed")
            if (batch / "logs" / (case + "." + job + ".err")).stat().st_size or \
                    "Successfully completed." not in (batch / "logs" / (case + "." + job + ".out")).read_text():
                raise ValueError("LSF completion/error log incomplete")
            meta_text = (batch / "metadata" / (case + "." + job + ".txt")).read_text()
            meta = dict(s.split("=", 1) for s in meta_text.splitlines() if "=" in s)
            if meta.get("job_id") != job or meta.get("case_id") != case or meta.get("slots") != "20":
                raise ValueError("job metadata mismatch")
            uuids = tuple(re.findall(r"UUID:\s*(GPU-[^)\s]+)", meta_text))
            if len(uuids) != 2 or len(set(uuids)) != 2: raise ValueError("GPU identity snapshot missing")
            conditions.add((meta["host"], uuids))
            prefix = batch / "data" / case
            checksums(batch, batch / "metadata" / (case + ".fields.sha256"), [case + suffix for suffix in [".txt", "_u.bin", "_err.bin"]], fields=True)
            h = header(Path(str(prefix) + ".txt"))
            for k, v in {"prog": "cuda_vis", "gpus": row["gpus"], "N": row["N"], "K": row["K"], "block_threads": row["block"]}.items():
                if h[k] != v: raise ValueError("header mismatch: " + k)
            stride, n, k = int(h["stride"]), int(h["N"]), int(h["K"])
            layers = [int(v) for v in h["layers"].split()]
            if stride < 1 or n % stride or int(h["P"]) != n // stride + 1 or len(layers) != int(h["frames"]) or not layers or layers[0] != 0:
                raise ValueError("invalid sampling geometry")
            # every is recovered from the saved layer list (single-frame case uses K+1).
            every = int(series["every"])
            if h["stride"] != series["stride"] or layers != list(range(0, k + 1, every)):
                raise ValueError("missing/invalid frame layers")
            length = math.pi if row["L"] == "pi" else 1.0
            if any(float(h[key]) != length for key in ["Lx", "Ly", "Lz"]) or not math.isclose(float(h["T"]), float(row["T"]), rel_tol=1e-14):
                raise ValueError("wrong domain/T")
            if not math.isclose(float(h["tau"]), float(h["T"]) / k, rel_tol=1e-14):
                raise ValueError("wrong tau")
            expected_at = math.pi * math.sqrt(14 / length ** 2)
            if not math.isclose(float(h["at"]), expected_at, rel_tol=1e-14) or \
                    not math.isclose(float(h["T"]), int(series["periods"]) * 2 * math.pi / expected_at, rel_tol=1e-14):
                raise ValueError("wrong visual period")
            raw = (batch / "raw" / (case + "." + job + ".txt")).read_text()
            result = [s for s in raw.splitlines() if s.startswith("RESULT ")]
            if len(result) != 1: raise ValueError("expected one visual RESULT")
            fields = dict(p.split("=", 1) for p in result[0].split()[1:])
            for key in ["prog", "gpus", "N", "K", "block_threads", "transport"]:
                if fields[key] != h[key]: raise ValueError("header/RESULT mismatch")
            if fields["procs"] != "1" or fields["threads"] != "1" or any(not math.isfinite(float(fields[q])) or float(fields[q]) < 0 for q in ["time", "err_max", "err_final"]):
                raise ValueError("invalid visual RESULT")
            if any(abs(float(fields[q]) - float(h[q])) > 0.00000051 for q in ["Lx", "Ly", "Lz"]) or \
                    any(not math.isclose(float(fields[q]), float(h[q]), rel_tol=1e-5) for q in ["T", "tau"]):
                raise ValueError("visual RESULT parameters differ from header")
            if h["transport"] not in (["local"] if row["gpus"] == "1" else ["peer", "pinned_host"]):
                raise ValueError("invalid GPU transport")
            memory = [dict(p.split("=", 1) for p in s.split()[1:]) for s in raw.splitlines() if s.startswith("CUDA_MEMORY ")]
            if len(memory) != int(row["gpus"]) or sorted(int(m["device"]) for m in memory) != list(range(int(row["gpus"]))):
                raise ValueError("missing GPU memory records")
            if any(int(m["bytes"]) <= 0 or int(m["bytes"]) * 100 > int(m["free_bytes"]) * 85 for m in memory):
                raise ValueError("GPU memory budget exceeded")
            arrays = read_fields(prefix, h)
            valid.append((row, h, every, arrays))
            status = "OK"
        except (OSError, ValueError, KeyError) as exc:
            status = str(exc)
        statuses.append(dict(case=case, job_id=job, status=status))
    write_table(batch / "visualization_status.tsv", statuses)
    if len(valid) != 4:
        invalidate(batch)
        print("Incomplete/invalid visualization; see visualization_status.tsv")
        return 1
    if len(conditions) != 1: raise ValueError("visual cases used different host/GPU pairs")
    reference = batch / "local_reference"
    reference.mkdir(exist_ok=True)
    command = [cxx, "-O3", "-std=c++11", "-Wall", str(batch / "src/wave_vis.cpp"), "-o", str(reference / "wave_vis")]
    build = subprocess.run(command, text=True, capture_output=True)
    (reference / "build.log").write_text(build.stdout + build.stderr)
    (reference / "build.json").write_text(json.dumps(dict(command=command, source_sha256=hashlib.sha256((batch / "src/wave_vis.cpp").read_bytes()).hexdigest()), indent=2) + "\n")
    if build.returncode: raise ValueError("CPU reference compilation failed; see local_reference/build.log")
    references, comparisons = {}, []
    def compare(name, against, left, right):
        comparisons.append(dict(case=name, reference=against,
                                max_abs_u_difference=float(np.max(np.abs(left[0].astype(np.float64) - right[0].astype(np.float64)))),
                                max_abs_error_difference=float(np.max(np.abs(left[1].astype(np.float64) - right[1].astype(np.float64)))),
                                equal_float_values=bool(np.array_equal(left[0], right[0]) and np.array_equal(left[1], right[1]))))
    for row, h, every, arrays in valid:
        identity = tuple(h[q] for q in ["N", "Lx", "Ly", "Lz", "T", "K", "stride", "layers"])
        if identity not in references:
            prefix = reference / ("seq_L" + row["L"])
            command = [str(reference / "wave_vis")] + [h[q] for q in ["N", "Lx", "Ly", "Lz", "T", "K"]] + [str(prefix), str(every), h["stride"]]
            run = subprocess.run(command, text=True, capture_output=True)
            Path(str(prefix) + ".log").write_text(run.stdout + run.stderr)
            if run.returncode: raise ValueError("CPU reference calculation failed")
            rh = header(Path(str(prefix) + ".txt"))
            if rh["layers"] != h["layers"]: raise ValueError("CPU/GPU frame layers differ")
            references[identity] = read_fields(prefix, rh)
        compare(row["case_id"], "live_seq", arrays, references[identity])
    for length in ["1", "pi"]:
        a = next(v for v in valid if v[0]["L"] == length and v[0]["gpus"] == "1")
        b = next(v for v in valid if v[0]["L"] == length and v[0]["gpus"] == "2")
        compare(b[0]["case_id"], a[0]["case_id"], b[3], a[3])
    write_table(batch / "visualization_comparison.tsv", comparisons)
    print("Four field sets validated; CPU reference freshly computed. See visualization_comparison.tsv.")
    different = any(not row["equal_float_values"] for row in comparisons)
    if different:
        print("Nonzero field differences are reported without an invented tolerance; review with the GIFs. This is not a structural failure.")
    return 2 if different else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=Path)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    args = parser.parse_args()
    try:
        return collect(args.batch.resolve(), args.cxx)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        invalidate(args.batch)
        print("error:", exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
