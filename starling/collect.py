#!/usr/bin/env python3
"""Collect a COMPLETE Starling batch; never average pending/failed experiments.

    python3 starling/collect.py results/starling_mpi_<batch>

Requires only Python 3 standard library. Can also run locally after copying the batch.
"""
import csv
import math
import os
import statistics
import sys
from collections import OrderedDict
from datetime import datetime
from pathlib import Path


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_atomic(path, text):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(str(tmp), str(path))


def parse_result(text, experiment):
    lines = [line for line in text.splitlines() if line.startswith("RESULT ")]
    if len(lines) != 1:
        raise ValueError("expected exactly one RESULT")
    items = [part.split("=", 1) for part in lines[0].split()[1:]]
    if any(len(pair) != 2 for pair in items):
        raise ValueError("malformed RESULT")
    fields = OrderedDict(items)
    required = "prog procs threads N Lx Ly Lz T K tau courant time err_max err_final".split()
    if len(items) != len(fields) or set(fields) != set(required):
        raise ValueError("missing, extra or duplicate RESULT fields")
    for name in required[1:]:
        if not math.isfinite(float(fields[name])):
            raise ValueError("nonfinite " + name)
    for name in ["time", "err_max", "err_final"]:
        if float(fields[name]) < 0:
            raise ValueError("negative " + name)
    for result_name, manifest_name in [("prog", "mode"), ("procs", "procs"),
                                       ("threads", "threads"), ("N", "N"), ("K", "K")]:
        if fields[result_name] != experiment[manifest_name]:
            raise ValueError("wrong " + result_name)
    length = math.pi if experiment["L"] == "pi" else float(experiment["L"])
    for name in ["Lx", "Ly", "Lz"]:
        if abs(float(fields[name]) - length) > 0.00000051:
            raise ValueError("wrong " + name)
    if not math.isclose(float(fields["T"]), float(experiment["T"]), rel_tol=0.00001):
        raise ValueError("wrong T")
    return lines[0], fields


def main():
    if len(sys.argv) != 2:
        raise ValueError("usage: collect.py BATCH_DIR")
    batch = Path(sys.argv[1]).resolve()
    series = dict(line.split("\t", 1) for line in (batch / "series.tsv").read_text().splitlines())
    repeats = int(series["repeats"])
    experiments = read_tsv(batch / "experiments.tsv")
    if repeats < 1 or len(experiments) != int(series["expected_cases"]):
        raise ValueError("incomplete experiment manifest")
    cases = [row["case_id"] for row in experiments]
    if len(set(cases)) != len(cases):
        raise ValueError("duplicate case IDs")
    jobs = read_tsv(batch / "jobs.tsv")
    if len({row["case_id"] for row in jobs}) != len(jobs):
        raise ValueError("duplicate submissions; inspect jobs.tsv")
    job_map = {row["case_id"]: row["job_id"] for row in jobs}
    groups = OrderedDict()
    manifest_groups = {}
    raw = ["# cluster=starling batch=" + batch.name]
    status = ["case_id\tjob_id\tstatus"]
    incomplete = 0
    for row in experiments:
        case = row["case_id"]
        group_id = tuple(row[key] for key in ["mode", "N", "L", "procs", "threads", "nodes", "T", "K"])
        manifest_groups.setdefault(group_id, []).append(int(row["repeat"]))
        job_id = job_map.get(case, "")
        reason = "OK"
        try:
            if not job_id:
                raise ValueError("NOT_SUBMITTED")
            done = batch / "status" / (case + ".done")
            if not done.exists():
                failed = batch / "status" / (case + ".failed")
                raise ValueError("FAILED" if failed.exists() else "PENDING_RUNNING_OR_NO_RESULT")
            if done.read_text().strip() != job_id:
                raise ValueError("result belongs to another JobID")
            line, fields = parse_result((batch / "data" / (case + ".txt")).read_text(), row)
            raw.extend(["# case_id=" + case + " job_id=" + job_id + " nodes=" + row["nodes"], line])
            groups.setdefault(group_id, []).append(fields)
        except (ValueError, OSError) as exc:
            incomplete += 1
            reason = str(exc).replace("\t", " ").replace("\n", " ")
        status.append(case + "\t" + job_id + "\t" + reason)
    write_atomic(batch / "collection_status.tsv", "\n".join(status) + "\n")
    for numbers in manifest_groups.values():
        if sorted(numbers) != list(range(1, repeats + 1)):
            raise ValueError("manifest does not contain all repeats of each parameter point")
    if incomplete:
        # Старый итог прошлой успешной сборки не должен выглядеть текущим.
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        for name in ["results.txt", "results_avg.txt"]:
            path = batch / name
            if path.exists():
                os.replace(str(path), str(batch / (name + ".previous_" + stamp)))
        print("Incomplete: {}/{} experiments. Averages were not produced.".format(incomplete, len(experiments)))
        print("Inspect " + str(batch / "collection_status.tsv") + " and Slurm squeue/sacct.")
        return 1
    averages = ["# cluster=starling batch=" + batch.name + " repeats=" + str(repeats)]
    for fields in groups.values():
        first = fields[0]
        same = all((row["err_max"], row["err_final"]) ==
                   (first["err_max"], first["err_final"]) for row in fields)
        params = " ".join(key + "=" + value for key, value in first.items()
                          if key not in ["time", "err_max", "err_final"])
        averages.append("AVG {} runs={} time_avg={:.4f} err_max={} err_final={} err_same={}".format(
            params, len(fields), statistics.mean(float(row["time"]) for row in fields),
            first["err_max"], first["err_final"], "yes" if same else "NO"))
    write_atomic(batch / "results.txt", "\n".join(raw) + "\n")
    write_atomic(batch / "results_avg.txt", "\n".join(averages) + "\n")
    print("Collected {} experiments, {} parameter points, {} repeats each.".format(
        len(experiments), len(groups), repeats))
    print("saved: " + str(batch / "results.txt"))
    print("saved: " + str(batch / "results_avg.txt"))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as exc:
        print("error: " + str(exc), file=sys.stderr)
        sys.exit(1)
