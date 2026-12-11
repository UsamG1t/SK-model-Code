#!/usr/bin/env python3
"""Local audit of six diagnostics; does not alter the 30-run timing table."""
import hashlib
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import collect as pilot


def main(batch):
    series = dict(s.split("\t", 1) for s in (batch / "series.tsv").read_text().splitlines())
    if series.get("scope") != "cuda_profiles":
        raise ValueError("not a dedicated profiling series")
    manifest = batch / "experiments.tsv"
    digest = (batch / "metadata/manifest.sha256").read_text().split()[0]
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != digest:
        raise ValueError("manifest checksum mismatch")
    rows = pilot.table(manifest)
    if len(rows) != 6 or len({r["case_id"] for r in rows}) != 6:
        raise ValueError("expected six unique diagnostic cases")
    if {(r["kind"], r["gpus"]) for r in rows} != {(k, str(g)) for k in
            ["profile_native", "profile_trace", "profile_metrics"] for g in [1, 2]}:
        raise ValueError("incomplete diagnostic matrix")
    for name in ["sha256.txt", "diagnostics.sha256"]:
        for line in (batch / "metadata" / name).read_text().splitlines():
            expected, original = line.split(None, 1)
            local = batch / Path(original).name
            if name == "sha256.txt":
                local = batch / ("bin" if "/bin/" in original else "src") / Path(original).name
            if hashlib.sha256(local.read_bytes()).hexdigest() != expected:
                raise ValueError("frozen checksum mismatch: " + str(local))
    posts = pilot.table(batch / "jobs.tsv")
    jobs = {r["case_id"]: r["job_id"] for r in posts}
    if len(jobs) != len(posts) or len({r["job_id"] for r in posts}) != len(posts):
        raise ValueError("duplicate submission")
    if set(jobs) - {r["case_id"] for r in rows}:
        raise ValueError("unexpected submission")
    statuses = []
    incomplete = False
    unavailable = False
    for row in rows:
        case = row["case_id"]; job = jobs.get(case, "")
        entry = dict(case=case, job_id=job, mode=row["kind"][8:], gpus=row["gpus"], host="",
                     state="INCOMPLETE", time_diagnostic="", err_max="", err_final="", note="")
        try:
            if not job or (batch / "status" / (case + ".done")).read_text().strip() != job:
                raise ValueError("missing completion/JobID")
            if (batch / "status" / (case + ".failed")).exists():
                raise ValueError("failed marker")
            meta = dict(s.split("=", 1) for s in (batch / "metadata" /
                        (case + "." + job + ".txt")).read_text().splitlines() if "=" in s)
            if meta.get("job_id") != job or meta.get("case_id") != case:
                raise ValueError("metadata identity mismatch")
            entry["host"] = meta["host"]
            prefix = batch / "profiles" / case
            mode = entry["mode"]
            state = Path(str(prefix) + ".profile_state").read_text().strip()
            wanted = {"native": "NATIVE_TELEMETRY", "trace": "TRACE_ONLY", "metrics": "METRICS"}[mode]
            if state not in [wanted, "UNAVAILABLE", "NATIVE_NO_TELEMETRY"]:
                raise ValueError("unknown diagnostic state")
            entry["state"] = state
            if state == wanted or mode == "native":
                suffix = {"native": ".native.txt", "trace": ".trace.txt", "metrics": ".profile.txt"}[mode]
                fields = pilot.result(Path(str(prefix) + suffix), row)
                memory_lines = [s for s in Path(str(prefix) + suffix).read_text().splitlines() if s.startswith("CUDA_MEMORY ")]
                memory = [dict(p.split("=", 1) for p in s.split()[1:]) for s in memory_lines]
                if sorted(int(m["device"]) for m in memory) != list(range(int(row["gpus"]))):
                    raise ValueError("GPU memory records missing")
                if any(int(m["bytes"]) <= 0 or int(m["bytes"]) > int(m["free_bytes"]) // 100 * 85 for m in memory):
                    raise ValueError("GPU memory budget exceeded")
                entry.update(time_diagnostic=fields["time"], err_max=fields["err_max"], err_final=fields["err_final"])
                evidence = {"native": ".telemetry.csv", "trace": ".trace.csv", "metrics": ".metrics.csv"}[mode]
                kind = "telemetry" if mode == "native" else mode
                check = subprocess.run(["awk", "-v", "kind=" + kind, "-v", "expected_gpus=" + row["gpus"],
                                        "-f", str(batch / "validate_profile.awk"), str(prefix) + evidence],
                                       text=True, capture_output=True)
                entry["note"] = check.stdout.strip()
                if check.returncode:
                    entry["state"] = "INVALID_EVIDENCE"
            if entry["state"] != wanted:
                unavailable = True
        except (OSError, ValueError, KeyError) as exc:
            incomplete = True; entry["state"] = "INCOMPLETE"; entry["note"] = str(exc)
        statuses.append(entry)
    if len({s["host"] for s in statuses if s["host"]}) > 1:
        incomplete = True
        for row in statuses:
            row["state"] = "MIXED_HOSTS"
    pilot.write_table(batch / "diagnostics_summary.tsv", statuses)
    print("Diagnostic evidence:")
    for row in statuses:
        print(row["case"], row["state"])
    print("Diagnostic times are not timing averages. Existing GPU pilot tables remain unchanged.")
    return 1 if incomplete else 2 if unavailable else 0


if __name__ == "__main__":
    try:
        if len(sys.argv) != 2:
            raise ValueError("usage: collect_profiles.py BATCH_DIR")
        sys.exit(main(Path(sys.argv[1]).resolve()))
    except (OSError, ValueError, KeyError) as exc:
        if len(sys.argv) == 2:
            summary = Path(sys.argv[1]).resolve() / "diagnostics_summary.tsv"
            if summary.exists():
                summary.rename(summary.with_name(summary.name + ".previous_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")))
        print("error:", exc, file=sys.stderr)
        sys.exit(1)
