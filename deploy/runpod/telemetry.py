"""Record Linux Pod resources and tournament progress without credentials."""

import argparse
import collections
import datetime
import json
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path


def sample(database):
    value = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    value["host_memory_kib"] = {
        line.split(":")[0]: int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.split(":")[0] in ("MemTotal", "MemAvailable", "Cached")
    }
    value["pod_memory_bytes"] = {}
    for key, filename in {
        "used": "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        "limit": "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        "peak": "/sys/fs/cgroup/memory/memory.max_usage_in_bytes",
    }.items():
        if Path(filename).exists():
            value["pod_memory_bytes"][key] = int(Path(filename).read_text())
    value["pod_cpu_counters"] = {}
    for filename in ("/sys/fs/cgroup/cpu/cpu.stat", "/sys/fs/cgroup/cpuacct/cpuacct.usage", "/sys/fs/cgroup/memory/memory.failcnt"):
        if Path(filename).exists():
            value["pod_cpu_counters"][Path(filename).name] = Path(filename).read_text().strip()
    value["processes"] = subprocess.check_output(
        ["ps", "-eo", "pid,ppid,comm,rss,pcpu", "--sort=-rss"], text=True
    ).splitlines()[:25]
    value["gpu"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()
    disk = shutil.disk_usage(database.parent)
    value["storage_bytes"] = {"used": disk.used, "free": disk.free}
    if database.exists():
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True, timeout=2) as connection:
            games = [json.loads(row[0]) for row in connection.execute("select body from records where kind='game'")]
            value["games"] = [{"id": g["id"], "status": g["status"], "white": g["white"], "black": g["black"], "plies": len(g["moves"]), "moves": g["moves"], "reason": g.get("reason"), "clock": g.get("clock"), "phase": g.get("phase"), "tournament_id": g.get("tournament_id")} for g in games]
            counts = collections.Counter()
            for row in connection.execute("select body from records where kind='inference'"):
                counts[json.loads(row[0])["status"]] += 1
            value["inference_counts"] = dict(counts)
            value["tournaments"] = [json.loads(row[0]) for row in connection.execute("select body from records where kind='tournament'")]
            # Retain only progress metadata; frozen entries may contain credentials.
            value["tournaments"] = [{k: t.get(k) for k in ("id", "status", "champion", "placements", "losses")} for t in value["tournaments"]]
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=5)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", buffering=1) as output:
        while True:
            try:
                value = sample(args.database.resolve())
            except (OSError, ValueError, sqlite3.Error, subprocess.SubprocessError) as error:
                value = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "error": str(error)}
            output.write(json.dumps(value) + "\n")
            if any(t["status"] == "completed" for t in value.get("tournaments", [])):
                break
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
