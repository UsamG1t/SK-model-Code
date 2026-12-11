#!/usr/bin/env python3
"""Local C4 collection; profile times/checks never enter timing averages."""
import csv
import hashlib
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_table(path, rows):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def invalidate(batch):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for name in ["timing_avg.tsv", "gpu_scaling.tsv", "error_comparison.tsv", "profiles.tsv", "cpu_checks.tsv"]:
        p = batch / name
        if p.exists():
            p.replace(p.with_name(p.name + ".previous_" + stamp))


def result(path, row):
    lines = [s for s in path.read_text().splitlines() if s.startswith("RESULT ")]
    if len(lines) != 1:
        raise ValueError("expected one RESULT")
    pairs = [part.split("=", 1) for part in lines[0].split()[1:]]
    if any(len(p) != 2 for p in pairs):
        raise ValueError("malformed RESULT")
    fields = dict(pairs)
    common = "prog procs threads N Lx Ly Lz T K tau courant time err_max err_final".split()
    extra = "gpus block_threads transport".split() if row["prog"] == "cuda" else []
    if len(fields) != len(pairs) or set(fields) != set(common + extra):
        raise ValueError("unexpected RESULT keys")
    for key in common + extra:
        if key not in ["prog", "transport"] and (not math.isfinite(float(fields[key])) or float(fields[key]) < 0):
            raise ValueError("nonfinite/negative metric")
    for key in ["prog", "procs", "threads", "N", "K"]:
        if fields[key] != row[key]:
            raise ValueError("wrong " + key)
    length = math.pi if row["L"] == "pi" else float(row["L"])
    if any(abs(float(fields[k]) - length) > 0.00000051 for k in ["Lx", "Ly", "Lz"]):
        raise ValueError("wrong domain")
    if not math.isclose(float(fields["T"]), float(row["T"]), rel_tol=1e-5):
        raise ValueError("wrong T")
    if not math.isclose(float(fields["tau"]), float(row["T"]) / int(row["K"]), rel_tol=1e-5):
        raise ValueError("wrong tau")
    if extra:
        if fields["gpus"] != row["gpus"] or fields["block_threads"] != row["block"]:
            raise ValueError("wrong CUDA configuration")
        if fields["transport"] not in (["local"] if row["gpus"] == "1" else ["peer", "pinned_host"]):
            raise ValueError("wrong transport")
    return fields


def main(batch):
    series = dict(s.split("\t", 1) for s in (batch / "series.tsv").read_text().splitlines())
    if series.get("scope") == "node_comparison":
        from collect_comparison import main as collect_comparison
        return collect_comparison(batch)
    manifest = batch / "experiments.tsv"
    expected_hash = (batch / "metadata/manifest.sha256").read_text().split()[0]
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("frozen manifest changed")
    rows = table(manifest)
    if len(rows) != int(series["expected_cases"]) or len({r["case_id"] for r in rows}) != len(rows):
        raise ValueError("incomplete/duplicate manifest")
    cpu_checks = series.get("scope") == "cpu_checks"
    if cpu_checks:
        if series.get("required_smt") != "8" or series.get("repeats") != "1" or len(rows) != 6:
            raise ValueError("wrong CPU preflight contract")
        configs = {(r["prog"], r["procs"], r["threads"], r["N"] == "128") for r in rows}
        if configs != {("seq", "1", "1", True), ("seq", "1", "1", False),
                       ("omp", "1", "20", True), ("omp", "1", "160", True),
                       ("mpi", "20", "1", True), ("mpi_omp", "20", "8", True)} or \
                any(r["kind"] != "check" or r["repeat"] != "1" or r["L"] != "1" or
                    r["T"] != "0.02" or r["K"] != ("20" if r["N"] == "128" else "40") for r in rows):
            raise ValueError("wrong CPU preflight configurations")
        script_hashes = (batch / "metadata/cpu_scripts.sha256").read_text().splitlines()
        expected_scripts = {"config.sh", "job.sh", "affinity.sh", "cpu_topology.sh", "submit.sh", "series.tsv"}
        if len(script_hashes) != len(expected_scripts) or \
                {Path(line.split(None, 1)[1]).name for line in script_hashes} != expected_scripts:
            raise ValueError("incomplete frozen CPU script checksums")
        for line in script_hashes:
            digest, original = line.split(None, 1)
            if hashlib.sha256((batch / Path(original).name).read_bytes()).hexdigest() != digest:
                raise ValueError("frozen CPU scripts changed")
    posts = table(batch / "jobs.tsv")
    jobs = {r["case_id"]: r["job_id"] for r in posts}
    if len(jobs) != len(posts) or len({r["job_id"] for r in posts}) != len(posts):
        raise ValueError("duplicate submission")
    if set(jobs) - {r["case_id"] for r in rows}:
        raise ValueError("submission outside frozen manifest")
    for line in (batch / "metadata/sha256.txt").read_text().splitlines():
        digest, original = line.split(None, 1)
        local = batch / ("bin" if "/bin/" in original else "src") / Path(original).name
        if hashlib.sha256(local.read_bytes()).hexdigest() != digest:
            raise ValueError("frozen build checksum mismatch: " + str(local))
    results, profiles, statuses = [], [], []
    incomplete = False
    for row in rows:
        case = row["case_id"]
        job = jobs.get(case, "")
        try:
            if not job or (batch / "status" / (case + ".done")).read_text().strip() != job:
                raise ValueError("not submitted/complete or wrong JobID")
            if (batch / "status" / (case + ".failed")).exists():
                raise ValueError("failed marker")
            if row["kind"] == "profile":
                state = (batch / "profiles" / (case + ".profile_state")).read_text().strip()
                if state not in ["METRICS", "TRACE_ONLY", "UNAVAILABLE"]:
                    raise ValueError("invalid profile state")
                profiles.append(dict(case=case, gpus=row["gpus"], block=row["block"], state=state))
                status = "PROFILE_" + state
            else:
                fields = result(batch / "data" / (case + ".txt"), row)
                raw = result(batch / "raw" / (case + "." + job + ".txt"), row)
                if fields != raw:
                    raise ValueError("raw/data differ")
                if row["prog"] == "cuda":
                    memory_lines = [s for s in (batch / "raw" / (case + "." + job + ".txt")).read_text().splitlines()
                                    if s.startswith("CUDA_MEMORY ")]
                    memory = [dict(p.split("=", 1) for p in s.split()[1:]) for s in memory_lines]
                    if len(memory) != int(row["gpus"]) or sorted(int(m["device"]) for m in memory) != list(range(int(row["gpus"]))):
                        raise ValueError("missing GPU memory records")
                    if any(int(m["bytes"]) <= 0 or int(m["bytes"]) > int(m["free_bytes"]) // 100 * 85 for m in memory):
                        raise ValueError("GPU memory budget exceeded")
                meta = dict(s.split("=", 1) for s in (batch / "metadata" / (case + "." + job + ".txt")).read_text().splitlines()
                            if "=" in s)
                if meta.get("job_id") != job or meta.get("case_id") != case:
                    raise ValueError("metadata mismatch")
                if row["prog"] != "cuda":
                    signature = "AFFINITY_OK ranks={} threads={} unique_cpus={}".format(
                        row["procs"], row["threads"], int(row["procs"]) * int(row["threads"]))
                    signatures = [s for s in (batch / "metadata" / (case + "." + job + ".affinity.txt")).read_text().splitlines()
                                  if s.startswith("AFFINITY_OK ")]
                    if signatures != [signature]:
                        raise ValueError("CPU affinity check missing/mismatched")
                    if cpu_checks:
                        if any(meta.get(k) != v for k, v in {
                            "slots": "20", "LSB_JOB_SMT_MODE": "8", "required_smt": "8",
                            "reported_smt": "SMT=8", "online_allowed_cpus": "160",
                            "online_cores": "20", "online_sockets": "2"}.items()):
                            raise ValueError("SMT8 allocation missing/mismatched")
                        prefix = batch / "metadata" / (case + "." + job)
                        topology = [s.split(",") for s in Path(str(prefix) + ".cpu_topology.csv").read_text().splitlines()]
                        if any(len(t) != 3 or any(not v.isdigit() for v in t) for t in topology):
                            raise ValueError("invalid CPU topology")
                        if len(topology) != 160 or len({t[0] for t in topology}) != 160 or \
                                len({t[2] for t in topology}) != 2 or \
                                sorted(Counter((t[1], t[2]) for t in topology).values()) != [8] * 20:
                            raise ValueError("CPU topology is not 20 cores x SMT8")
                        for phase in ["probe", "app"]:
                            for rank in range(int(row["procs"])):
                                record = dict(s.split("=", 1) for s in
                                              Path(str(prefix) + ".{}.rank{}.txt".format(phase, rank)).read_text().splitlines())
                                if record.get("rank") != str(rank) or record.get("mode") != row["prog"] or \
                                        record.get("threads") != row["threads"] or not record.get("online_allowed"):
                                    raise ValueError("missing/mismatched rank affinity record")
                results.append((row, fields, meta["host"]))
                status = "OK"
            statuses.append(dict(case=case, job_id=job, status=status))
        except (OSError, ValueError, KeyError) as exc:
            incomplete = True
            statuses.append(dict(case=case, job_id=job, status=str(exc).replace("\n", " ")))
    write_table(batch / "collection_status.tsv", statuses)
    if incomplete:
        invalidate(batch)
        print("Incomplete pilot; no current averages. See collection_status.tsv")
        return 1
    refs = {(r["N"], r["L"], r["T"], r["K"]): f for r, f, _ in results if r["prog"] == "seq"}
    if cpu_checks:
        if len({host for _, _, host in results}) != 1:
            raise ValueError("CPU checks ran on different hosts")
        checks = []
        for row, fields, host in results:
            ref = refs[(row["N"], row["L"], row["T"], row["K"])]
            checks.append(dict(case=row["case_id"], host=host, N=row["N"], K=row["K"],
                               prog=row["prog"], procs=row["procs"], threads=row["threads"],
                               smt=8, time=fields["time"], err_max=fields["err_max"], err_final=fields["err_final"],
                               abs_delta_max=abs(float(fields["err_max"]) - float(ref["err_max"])),
                               abs_delta_final=abs(float(fields["err_final"]) - float(ref["err_final"]))))
        write_table(batch / "cpu_checks.tsv", checks)
        mismatch = any(c["abs_delta_max"] or c["abs_delta_final"] for c in checks)
        print("6 CPU checks complete; SMT8, 20 cores, rank/thread binding verified from records.")
        print("See cpu_checks.tsv. Single checks are not five-run averages or CPU/GPU speedups.")
        if mismatch:
            print("Printed CPU errors differ from fresh seq; inspect differences before proceeding.")
            return 2
        return 0
    gpu_only = series.get("scope") == "cuda_only"
    gpu_refs = {}
    if gpu_only:
        for row, fields, _ in results:
            if row["gpus"] == "1":
                gpu_refs.setdefault(tuple(row[k] for k in ["N", "L", "T", "K"]), (row["case_id"], fields))
    comparisons, groups = [], defaultdict(list)
    for row, fields, host in results:
        ref = refs.get((row["N"], row["L"], row["T"], row["K"]))
        if gpu_only:
            reference_case, ref = gpu_refs[(row["N"], row["L"], row["T"], row["K"])]
        if ref is None:
            raise ValueError("no fresh sequential reference")
        comparison = dict(case=row["case_id"], host=host, err_max=fields["err_max"], err_final=fields["err_final"],
                                cpu_err_max=ref["err_max"], cpu_err_final=ref["err_final"],
                                abs_delta_max=abs(float(fields["err_max"]) - float(ref["err_max"])),
                                abs_delta_final=abs(float(fields["err_final"]) - float(ref["err_final"])))
        if gpu_only:
            comparison["reference_case"] = reference_case
            comparison["gpu_reference_err_max"] = comparison.pop("cpu_err_max")
            comparison["gpu_reference_err_final"] = comparison.pop("cpu_err_final")
        comparisons.append(comparison)
        if row["kind"] == "timing":
            identity = tuple(row[k] for k in ["N", "L", "T", "K", "gpus", "block"])
            groups[identity].append((row, fields, host))
    averages = []
    for identity, items in groups.items():
        if sorted(int(r["repeat"]) for r, _, _ in items) != list(range(1, int(series["repeats"]) + 1)):
            raise ValueError("missing timing repeats")
        if len({h for _, _, h in items}) != 1 or len({f["transport"] for _, f, _ in items}) != 1:
            raise ValueError("mixed hosts/transports in one timing point")
        times = [float(f["time"]) for _, f, _ in items]
        mean = statistics.mean(times)
        sd = statistics.stdev(times) if len(times) > 1 else None
        avg = dict(zip(["N", "L", "T", "K", "gpus", "block"], identity))
        avg.update(host=items[0][2], transport=items[0][1]["transport"], runs=len(times),
                   time_avg=mean, time_min=min(times), time_max=max(times),
                   stdev=sd if sd is not None else "NA", cv_percent=100 * sd / mean if mean and sd is not None else "NA")
        averages.append(avg)
    pairs = defaultdict(dict)
    for avg in averages:
        pairs[(avg["N"], avg["L"], avg["T"], avg["K"], avg["block"], avg["host"])][avg["gpus"]] = avg
    scaling = []
    for key, pair in pairs.items():
        if set(pair) != {"1", "2"} or not pair["2"]["time_avg"]:
            raise ValueError("no complete one/two-GPU comparison on same host")
        speedup = pair["1"]["time_avg"] / pair["2"]["time_avg"]
        scaling.append(dict(N=key[0], block=key[4], host=key[5], speedup_gpu=speedup, efficiency_gpu=speedup / 2))
    write_table(batch / "timing_avg.tsv", averages)
    write_table(batch / "gpu_scaling.tsv", scaling)
    write_table(batch / "error_comparison.tsv", comparisons)
    write_table(batch / "profiles.tsv", profiles)
    print("Collected {} checks, {} timing runs, {} profiles; {} five-run GPU averages.".format(
        sum(r["kind"] == "check" for r in rows), sum(r["kind"] == "timing" for r in rows), len(profiles), len(averages)))
    print("CPU limit check/profile times excluded from averages. See error_comparison.tsv and profiles.tsv.")
    if gpu_only:
        print("GPU-only consistency comparison; fresh CPU reference/CPU speedup remain pending.")
    return 0


if __name__ == "__main__":
    batch = Path(sys.argv[1]).resolve() if len(sys.argv) == 2 else None
    try:
        if batch is None:
            raise ValueError("usage: collect.py BATCH_DIR")
        sys.exit(main(batch))
    except (OSError, ValueError, KeyError, IndexError) as exc:
        if batch is not None:
            invalidate(batch)
        print("error:", exc, file=sys.stderr)
        sys.exit(1)
