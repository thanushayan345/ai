#!/usr/bin/env python3
"""Sample Linux host resources and optional NVIDIA GPU metrics around one command."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time


HOST_FIELDS = (
    "timestamp", "pid", "ram_total_kib", "ram_available_kib", "ram_used_kib",
    "swap_used_kib", "process_rss_kib", "peak_sampled_rss_kib",
    "disk_total_bytes", "disk_used_bytes", "disk_available_bytes",
)
GPU_FIELDS = (
    "timestamp", "index", "uuid", "name", "device_vram_used_mib", "device_vram_total_mib",
    "utilization_percent", "temperature_c", "power_w", "process_vram_used_mib",
)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def proc_values(path):
    try:
        with Path(path).open(encoding="ascii", errors="replace") as stream:
            values = {}
            for line in stream:
                key, _, value = line.partition(":")
                parts = value.split()
                if parts and parts[0].isdigit():
                    values[key] = int(parts[0])
            return values
    except OSError:
        return {}


def host_sample(pid, directory):
    memory = proc_values("/proc/meminfo")
    process = proc_values(f"/proc/{pid}/status") if pid else {}
    total, available = memory.get("MemTotal"), memory.get("MemAvailable")
    swap_total, swap_free = memory.get("SwapTotal"), memory.get("SwapFree")
    disk = shutil.disk_usage(directory)
    return {
        "timestamp": timestamp(), "pid": pid,
        "ram_total_kib": total, "ram_available_kib": available,
        "ram_used_kib": total - available if None not in (total, available) else None,
        "swap_used_kib": swap_total - swap_free if None not in (swap_total, swap_free) else None,
        "process_rss_kib": process.get("VmRSS"),
        "disk_total_bytes": disk.total, "disk_used_bytes": disk.used,
        "disk_available_bytes": disk.free,
    }


def number(value, conversion=float):
    try:
        result = conversion(value.strip())
        if math.isfinite(result) and result >= 0:
            return result
    except (ValueError, OverflowError):
        pass
    return None


def gpu_query(program, query):
    try:
        result = subprocess.run(
            [program, query, "--format=csv,noheader,nounits"], capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=1, check=True,
        )
        return [[cell.strip() for cell in line] for line in csv.reader(result.stdout.splitlines())]
    except (OSError, subprocess.SubprocessError, csv.Error):
        return []


def gpu_samples(program, pid):
    rows = gpu_query(
        program, "--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
    )
    apps = gpu_query(program, "--query-compute-apps=pid,gpu_uuid,used_gpu_memory") if rows and pid else []
    process_memory = {}
    for app in apps:
        if len(app) == 3 and number(app[0], int) == pid:
            used = number(app[2], int)
            if used is not None:
                process_memory[app[1]] = process_memory.get(app[1], 0) + used

    for row in rows:
        if len(row) != 8 or number(row[0], int) is None or not row[1] or not row[2]:
            continue
        index, uuid, name, used, total, utilization, temp, power = row
        yield dict(zip(GPU_FIELDS, (
            timestamp(), int(index), uuid, name, number(used, int), number(total, int),
            number(utilization, int), number(temp, int), number(power), process_memory.get(uuid),
        )))


def accumulate_gpu(summaries, row):
    summary = summaries.setdefault(row["uuid"], {
        "index": row["index"], "uuid": row["uuid"], "name": row["name"], "samples": 0,
        "device_vram_total_mib": None, "peak_sampled_device_vram_mib": None,
        "peak_sampled_process_vram_mib": None, "max_utilization_percent": None,
        "max_temperature_c": None, "max_power_w": None,
        "utilization_sum": 0, "utilization_samples": 0,
    })
    summary["samples"] += 1
    for field, sample in (
        ("device_vram_total_mib", "device_vram_total_mib"),
        ("peak_sampled_device_vram_mib", "device_vram_used_mib"),
        ("peak_sampled_process_vram_mib", "process_vram_used_mib"),
        ("max_utilization_percent", "utilization_percent"),
        ("max_temperature_c", "temperature_c"), ("max_power_w", "power_w"),
    ):
        if row[sample] is not None:
            previous = summary[field]
            summary[field] = row[sample] if previous is None else max(previous, row[sample])
    if row["utilization_percent"] is not None:
        summary["utilization_sum"] += row["utilization_percent"]
        summary["utilization_samples"] += 1


def csv_writer(stream, fields):
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    return writer


def timed_child(timer_pid):
    # GNU time starts one direct child. Sampling the timer itself would measure the wrong process.
    try:
        children = Path(f"/proc/{timer_pid}/task/{timer_pid}/children").read_text().split()
        return int(children[0]) if children else None
    except OSError:
        return None


def max_rss(time_report):
    try:
        source = time_report.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", source)
    return int(match[1]) if match else None


def monitor(args):
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "time-report.txt"
    report_path.write_text("GNU time unavailable or workload has not completed.\n", encoding="utf-8")
    timer = Path("/usr/bin/time").is_file() and os.access("/usr/bin/time", os.X_OK)
    command = args.command
    if timer:
        command = ["/usr/bin/time", "-v", "-o", str(report_path.absolute()), "--", *command]
    gpu = None if args.no_gpu else shutil.which("nvidia-smi")
    host_samples = 0
    gpu_summaries = {}
    rss = available = None
    monitoring_error = None
    interrupted = None

    def stop(signum, _frame):
        nonlocal interrupted
        interrupted = signum

    with (output / "host-monitor.csv").open("w", newline="", encoding="utf-8") as host_file, (
        output / "gpu-monitor.csv"
    ).open("w", newline="", encoding="utf-8") as gpu_file:
        host_csv = csv_writer(host_file, HOST_FIELDS)
        gpu_csv = csv_writer(gpu_file, GPU_FIELDS)
        baseline = host_sample(None, output)
        host_csv.writerow(baseline)
        host_file.flush()
        host_samples += 1
        available = baseline["ram_available_kib"]
        start = time.monotonic()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop)
        try:
            proc = subprocess.Popen(
                command, env={**os.environ, "LC_MESSAGES": "C"} if timer else None,
                start_new_session=True,
            )
        except OSError as error:
            print(f"cannot launch workload: {error}", file=sys.stderr)
            return 127

        pid = proc.pid if not timer else None
        signal_time = None
        while proc.poll() is None:
            if pid is None:
                pid = timed_child(proc.pid)
            if interrupted is not None:
                if signal_time is None:
                    try:
                        if pid and timer:
                            os.kill(pid, interrupted)
                        else:
                            os.killpg(proc.pid, interrupted)
                    except ProcessLookupError:
                        pass
                    signal_time = time.monotonic()
                elif time.monotonic() - signal_time > 2:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            if monitoring_error is None:
                try:
                    host = host_sample(pid, output)
                    if host["process_rss_kib"] is not None:
                        rss = max(rss or 0, host["process_rss_kib"])
                    if host["ram_available_kib"] is not None:
                        value = host["ram_available_kib"]
                        available = value if available is None else min(available, value)
                    host_csv.writerow({**host, "peak_sampled_rss_kib": rss})
                    host_file.flush()
                    host_samples += 1
                    if gpu:
                        for row in gpu_samples(gpu, pid):
                            gpu_csv.writerow(row)
                            accumulate_gpu(gpu_summaries, row)
                        gpu_file.flush()
                except (OSError, ValueError) as error:
                    monitoring_error = str(error)
                    print(f"resource sampling stopped: {error}", file=sys.stderr)
            deadline = time.monotonic() + args.interval
            if signal_time is not None:
                deadline = min(deadline, signal_time + 2)
            while proc.poll() is None and time.monotonic() < deadline:
                if interrupted is not None and signal_time is None:
                    break
                time.sleep(min(0.05, max(0, deadline - time.monotonic())))

        elapsed = time.monotonic() - start
        status = proc.wait()
    if interrupted is not None:
        # If the timed command forked workers, the session can outlive its original process.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        status = 128 + interrupted
    elif status < 0:
        status = 128 - status

    gpus = sorted(gpu_summaries.values(), key=lambda row: row["index"])
    for row in gpus:
        total = row.pop("utilization_sum")
        count = row.pop("utilization_samples")
        row["avg_utilization_percent"] = total / count if count else None

    report = {
        "schema_version": 1,
        "status": "FAIL" if status else "PARTIAL" if monitoring_error else "PASS",
        "workload_exit_status": status, "pid": pid,
        "host_samples": host_samples, "sample_interval_seconds": args.interval,
        "sampling_duration_seconds": elapsed, "min_available_host_ram_kib": available,
        "max_sampled_process_rss_kib": rss, "gnu_time_max_rss_kib": max_rss(report_path),
        "initial_disk_available_bytes": baseline["disk_available_bytes"],
        "final_disk_available_bytes": None,
        "gpu_samples": sum(row["samples"] for row in gpus), "gpus": gpus or None,
        "monitoring_error": monitoring_error,
    }
    try:
        report["final_disk_available_bytes"] = shutil.disk_usage(output).free
        (output / "resource-summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        with (output / "resource-summary.csv").open("w", newline="", encoding="utf-8") as stream:
            csv_writer(stream, report.keys()).writerow({
                **report, "gpus": json.dumps(gpus) if gpus else None,
            })
    except OSError as error:
        print(f"could not write resource summary: {error}", file=sys.stderr)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=0.5, help="seconds between samples")
    parser.add_argument("--no-gpu", action="store_true", help="skip optional nvidia-smi queries")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command and args.command[0] == "--":
        args.command.pop(0)
    if not args.command:
        parser.error("workload command is required after --")
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be finite and positive")
    try:
        return monitor(args)
    except OSError as error:
        print(f"cannot initialize resource monitoring: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
