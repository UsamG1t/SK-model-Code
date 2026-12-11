#!/usr/bin/env python3
"""D75: local audit of the complete 150-run Polus CPU/GPU comparison."""
import hashlib
import itertools
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from collect import result, table, write_table

OUTPUTS = ["timing_avg.tsv", "speedup.tsv", "gpu_scaling.tsv", "cpu_gpu_comparison.tsv", "error_comparison.tsv"]
CONFIGS = [("seq", "1", "1", "0", "0"), ("mpi", "20", "1", "0", "0"),
           ("omp", "1", "20", "0", "0"), ("cuda", "1", "1", "1", "256"),
           ("cuda", "1", "1", "2", "256")]
IDENTITY = ["N", "L", "T", "K", "prog", "procs", "threads", "gpus", "block"]


def invalidate(batch):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    for name in OUTPUTS:
        path = batch / name
        if path.exists():
            path.replace(path.with_name(name + ".previous_" + stamp))


def hashes(batch, filename, expected=None, build=False):
    seen = set()
    for line in (batch / "metadata" / filename).read_text().splitlines():
        digest, original = line.split(None, 1)
        name = Path(original).name
        relative = Path("bin" if "/bin/" in original else "src") / name if build else Path(name)
        if relative in seen:
            raise ValueError("duplicate frozen checksum: " + str(relative))
        seen.add(relative)
        if hashlib.sha256((batch / relative).read_bytes()).hexdigest() != digest:
            raise ValueError("frozen checksum mismatch: " + str(relative))
    if not seen or (expected is not None and seen != {Path(p) for p in expected}):
        raise ValueError("incomplete frozen checksums: " + filename)
    if build and not {Path("bin") / p for p in ["wave_seq", "wave_mpi", "wave_omp", "wave_cuda", "affinity_omp", "affinity_mpi"]} <= seen:
        raise ValueError("required executable checksum missing")


def key_values(path):
    return dict(s.split("=", 1) for s in path.read_text().splitlines() if "=" in s)


def environment(batch, row, job):
    prefix = batch / "metadata" / (row["case_id"] + "." + job)
    meta_path = Path(str(prefix) + ".txt")
    meta = key_values(meta_path)
    for key, value in {"job_id": job, "case_id": row["case_id"], "mode": row["prog"],
                       "scope": "node_comparison", "slots": "20", "required_smt": "0",
                       "online_cores": "20", "online_sockets": "2"}.items():
        if meta.get(key) != value:
            raise ValueError("metadata mismatch: " + key)
    smt = re.fullmatch(r"SMT=([1248])", meta.get("reported_smt", ""))
    if smt is None:
        raise ValueError("actual SMT snapshot unavailable")
    topology = [line.split(",") for line in Path(str(prefix) + ".cpu_topology.csv").read_text().splitlines()]
    if any(len(t) != 3 or any(not v.isdigit() for v in t) for t in topology):
        raise ValueError("invalid online CPU topology")
    cpus = {int(t[0]): (t[1], t[2]) for t in topology}
    counts = Counter(cpus.values())
    if len(cpus) != len(topology) or len(counts) != 20 or len({t[2] for t in topology}) != 2 or \
            len(cpus) != int(meta["online_allowed_cpus"]) or any(n > int(smt[1]) for n in counts.values()):
        raise ValueError("need 20 allowed physical cores on two sockets")
    uuids = tuple(re.findall(r"UUID:\s*(GPU-[^)\s]+)", meta_path.read_text()))
    if len(uuids) != 2 or len(set(uuids)) != 2:
        raise ValueError("two GPU UUIDs missing")
    if row["prog"] != "cuda":
        procs, threads = int(row["procs"]), int(row["threads"])
        text = Path(str(prefix) + ".affinity.txt").read_text()
        signatures = [s for s in text.splitlines() if s.startswith("AFFINITY_OK ")]
        if signatures != ["AFFINITY_OK ranks={} threads={} unique_cpus={}".format(procs, threads, procs * threads)]:
            raise ValueError("CPU helper signature mismatch")
        observed = re.findall(r"^AFFINITY rank=(\d+) thread=(\d+) cpu=(\d+) mask_count=(\d+)$", text, re.M)
        positions = {(int(r), int(t)): int(c) for r, t, c, _ in observed}
        if len(observed) != procs * threads or set(positions) != set(itertools.product(range(procs), range(threads))) or \
                any(m != "1" or int(c) not in cpus for _, _, c, m in observed) or \
                len({cpus[c] for c in positions.values()}) != procs * threads:
            raise ValueError("helper did not use one distinct physical core per CPU worker")
        for rank in range(procs):
            probe = key_values(Path(str(prefix) + ".probe.rank{}.txt".format(rank)))
            app = key_values(Path(str(prefix) + ".app.rank{}.txt".format(rank)))
            if probe != app or any(probe.get(k) != v for k, v in
                                   {"rank": str(rank), "mode": row["prog"], "threads": row["threads"]}.items()):
                raise ValueError("probe/application CPU placement differs")
            allowed = [int(v) for v in probe["online_allowed"].split()]
            selected = [int(v) for v in probe["GOMP_CPU_AFFINITY"].split()]
            if not selected or not set(selected) <= set(allowed) <= set(cpus):
                raise ValueError("offline or unallocated CPU in placement")
            if row["prog"] == "mpi" and len({cpus[c] for c in allowed}) != 1:
                raise ValueError("MPI rank spans physical cores")
            if any(t >= len(selected) or positions[(rank, t)] != selected[t] for t in range(threads)):
                raise ValueError("actual CPU binding differs from requested binding")
    fingerprint = (meta["host"], meta["reported_smt"], tuple(sorted(cpus.items())), uuids)
    return meta, fingerprint


def audit(batch):
    series = dict(s.split("\t", 1) for s in (batch / "series.tsv").read_text().splitlines())
    if series != {"expected_cases": "150", "repeats": "5", "scope": "node_comparison", "required_smt": "0"}:
        raise ValueError("wrong D75 series contract")
    hashes(batch, "comparison_scripts.sha256", ["config.sh", "comparison_config.sh", "submit.sh", "job.sh",
                                                "affinity.sh", "cpu_topology.sh", "requested_slots.awk", "series.tsv", "experiments.tsv"])
    hashes(batch, "sha256.txt", build=True)
    if hashlib.sha256((batch / "experiments.tsv").read_bytes()).hexdigest() != \
            (batch / "metadata/manifest.sha256").read_text().split()[0]:
        raise ValueError("frozen manifest changed")
    rows = table(batch / "experiments.tsv")
    expected = {(n, l, "0.02", "40") + config + (str(r), "timing") for n, l, config, r in
                itertools.product(["128", "256", "512"], ["1", "pi"], CONFIGS, range(1, 6))}
    if len(rows) != 150 or len({r["case_id"] for r in rows}) != 150 or \
            {tuple(r[k] for k in IDENTITY + ["repeat", "kind"]) for r in rows} != expected:
        raise ValueError("incomplete/duplicate/wrong D75 manifest")
    posts = table(batch / "jobs.tsv")
    jobs = {r["case_id"]: r["job_id"] for r in posts}
    if len(jobs) != len(posts) or len(set(jobs.values())) != len(posts) or \
            set(jobs) - {r["case_id"] for r in rows} or any(not j.isdigit() for j in jobs.values()):
        raise ValueError("duplicate/invalid submission")
    statuses, accepted = [], []
    for row in rows:
        case, job = row["case_id"], jobs.get(row["case_id"], "")
        try:
            if not job or (batch / "status" / (case + ".done")).read_text().strip() != job:
                raise ValueError("not submitted/complete or wrong JobID")
            if (batch / "status" / (case + ".failed")).exists():
                raise ValueError("failed marker")
            fields = result(batch / "data" / (case + ".txt"), row)
            raw_path = batch / "raw" / (case + "." + job + ".txt")
            if fields != result(raw_path, row) or float(fields["time"]) <= 0:
                raise ValueError("raw/data differ or nonpositive time")
            meta, fingerprint = environment(batch, row, job)
            if row["prog"] == "cuda":
                memory = [dict(p.split("=", 1) for p in line.split()[1:]) for line in raw_path.read_text().splitlines()
                          if line.startswith("CUDA_MEMORY ")]
                if len(memory) != int(row["gpus"]) or sorted(int(m["device"]) for m in memory) != list(range(int(row["gpus"]))):
                    raise ValueError("GPU memory records missing")
                if any(int(m["bytes"]) <= 0 or int(m["bytes"]) * 100 > int(m["free_bytes"]) * 85 or
                       m["transport"] != fields["transport"] for m in memory):
                    raise ValueError("GPU memory budget/transport mismatch")
            accepted.append((row, fields, meta, fingerprint))
            status = "OK"
        except (OSError, ValueError, KeyError) as exc:
            status = str(exc).replace("\n", " ")
        statuses.append(dict(case=case, job_id=job, status=status))
    write_table(batch / "collection_status.tsv", statuses)
    if len(accepted) != 150:
        invalidate(batch)
        print("Incomplete comparison; no current averages. See collection_status.tsv")
        return 1
    point_conditions, groups = defaultdict(set), defaultdict(list)
    for row, fields, meta, fingerprint in accepted:
        point_conditions[(row["N"], row["L"], row["T"], row["K"])].add(fingerprint)
        groups[tuple(row[k] for k in IDENTITY)].append((row, fields, meta))
    if any(len(v) != 1 for v in point_conditions.values()):
        raise ValueError("mixed hosts/SMT/allowed topology/GPU UUIDs in a CPU/GPU comparison point")
    averages, lookup = [], {}
    for identity, items in groups.items():
        if sorted(int(r["repeat"]) for r, _, _ in items) != [1, 2, 3, 4, 5]:
            raise ValueError("missing timing repeats")
        if len({f.get("transport", "cpu") for _, f, _ in items}) != 1:
            raise ValueError("mixed GPU transports in a timing point")
        times = [float(f["time"]) for _, f, _ in items]
        mean, sd = statistics.mean(times), statistics.stdev(times)
        avg = dict(zip(IDENTITY, identity))
        avg.update(host=items[0][2]["host"], smt=items[0][2]["reported_smt"],
                   transport=items[0][1].get("transport", "cpu"), runs=5, time_avg=mean,
                   time_min=min(times), time_max=max(times), stdev=sd, cv_percent=100 * sd / mean)
        averages.append(avg)
        label = avg["prog"] + avg["gpus"] if avg["prog"] == "cuda" else avg["prog"]
        lookup[(avg["N"], avg["L"], label)] = avg
    refs = {(row["N"], row["L"], row["repeat"]): fields for row, fields, _, _ in accepted if row["prog"] == "seq"}
    comparisons = []
    for row, fields, _, _ in accepted:
        ref = refs[(row["N"], row["L"], row["repeat"])]
        comparisons.append(dict(case=row["case_id"], err_max=fields["err_max"], err_final=fields["err_final"],
                                cpu_err_max=ref["err_max"], cpu_err_final=ref["err_final"],
                                abs_delta_max=abs(float(fields["err_max"]) - float(ref["err_max"])),
                                abs_delta_final=abs(float(fields["err_final"]) - float(ref["err_final"]))))
    speedups = []
    for avg in averages:
        speedups.append(dict(N=avg["N"], L=avg["L"], T=avg["T"], K=avg["K"], host=avg["host"], smt=avg["smt"], prog=avg["prog"], procs=avg["procs"],
                             threads=avg["threads"], gpus=avg["gpus"],
                             speedup_seq=lookup[(avg["N"], avg["L"], "seq")]["time_avg"] / avg["time_avg"]))
    scaling, node = [], []
    for n, length in itertools.product(["128", "256", "512"], ["1", "pi"]):
        entries = {label: lookup[(n, length, label)] for label in ["seq", "mpi", "omp", "cuda1", "cuda2"]}
        times = {label: v["time_avg"] for label, v in entries.items()}
        speedup = times["cuda1"] / times["cuda2"]
        scaling.append(dict(N=n, L=length, T="0.02", K=40, block=256, host=entries["seq"]["host"],
                            speedup_gpu=speedup, efficiency_gpu=speedup / 2))
        item = dict(N=n, L=length, T="0.02", K=40, host=entries["seq"]["host"], smt=entries["seq"]["smt"])
        item.update({"time_" + label: value for label, value in times.items()})
        item.update(mpi20_over_gpu1=times["mpi"] / times["cuda1"], mpi20_over_gpu2=times["mpi"] / times["cuda2"],
                    omp20_over_gpu1=times["omp"] / times["cuda1"], omp20_over_gpu2=times["omp"] / times["cuda2"])
        node.append(item)
    for name, values in zip(OUTPUTS, [averages, speedups, scaling, node, comparisons]):
        write_table(batch / name, values)
    different = any(c["abs_delta_max"] or c["abs_delta_final"] for c in comparisons)
    print("Collected150 timing runs:30 five-run averages,6 CPU/GPU comparisons and6 GPU scaling points.")
    print("N832 pilot remains separate; no SMT8 requirement or new profiling runs.")
    if different:
        print("Printed errors differ from fresh seq: inspect error_comparison.tsv before acceptance. Times are retained.")
    return 2 if different else 0


def main(batch):
    try:
        return audit(batch)
    except (OSError, ValueError, KeyError, IndexError):
        invalidate(batch)
        raise


if __name__ == "__main__":
    try:
        if len(sys.argv) != 2:
            raise ValueError("usage: collect_comparison.py BATCH_DIR")
        sys.exit(main(Path(sys.argv[1]).resolve()))
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print("error:", exc, file=sys.stderr)
        sys.exit(1)
