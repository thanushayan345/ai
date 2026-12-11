#!/usr/bin/env python3
"""Aggregate explicitly identified validation cases without merging measurements."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, median, stdev
import sys


STATUSES = {"PASS", "FAIL", "PARTIAL", "BLOCKED", "NOT_RUN"}
CASE_FIELDS = (
    "name", "kind", "backend", "mandatory", "status", "fixture_fingerprint", "report", "reason",
    "benchmark",
)


def invalid_constant(value):
    raise ValueError(f"non-finite JSON number: {value}")


def read_object(path):
    report = json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid_constant)
    if not isinstance(report, dict):
        raise ValueError(f"expected JSON object: {path}")
    return report


def nonempty(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def prepare_case(spec, root, revision):
    if not isinstance(spec, dict):
        raise ValueError("case must be an object")
    name = nonempty(spec.get("name"), "case name")
    kind = nonempty(spec.get("kind"), f"{name} kind")
    mandatory = spec.get("mandatory", True)
    if type(mandatory) is not bool:
        raise ValueError(f"{name} mandatory must be a boolean")
    explicit_status = spec.get("status")
    if explicit_status is not None and (
        not isinstance(explicit_status, str) or explicit_status not in STATUSES
    ):
        raise ValueError(f"{name} status is invalid")
    fixture = spec.get("fixture_fingerprint")
    if fixture is not None:
        nonempty(fixture, f"{name} fixture fingerprint")
    case = {
        "name": name, "kind": kind, "mandatory": mandatory,
        "backend": spec.get("backend"),
        "status": explicit_status or "NOT_RUN", "fixture_fingerprint": fixture,
        "report": spec.get("report"), "reason": spec.get("reason"), "benchmark": None,
    }
    if case["report"] is None:
        return case
    reference = nonempty(case["report"], f"{name} report")
    path = Path(reference)
    resolved = (root / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(root):
        raise ValueError(f"{name} report path is outside the run directory")
    try:
        details = read_object(resolved)
        metadata = details.get("metadata")
        contexts = [details, metadata] if isinstance(metadata, dict) else [details]
        for context in contexts:
            if "source_revision" in context and context["source_revision"] != revision:
                raise ValueError("source_revision differs from the acceptance plan")
            for field, expected in (
                ("fixture_fingerprint", fixture), ("backend", case["backend"]),
            ):
                if expected is not None and field in context and context[field] != expected:
                    raise ValueError(f"{field} differs from the acceptance plan")
        measured = details.get("status")
        if not isinstance(measured, str) or measured not in STATUSES:
            measured = None
        if isinstance(details.get("passed"), bool):
            passed = "PASS" if details["passed"] else "FAIL"
            if measured is not None and measured != passed:
                raise ValueError("report contradicts itself")
            measured = passed
        if explicit_status is not None and measured is not None and explicit_status != measured:
            raise ValueError(f"report status {measured} conflicts with plan status {explicit_status}")
        case["status"] = measured or explicit_status or "PARTIAL"
        if "repetitions" in details:
            case["benchmark"] = benchmark_summary(details, case, revision)
            if case["benchmark"]["failed_repetitions"]:
                case["status"] = "FAIL"
        if measured is None and explicit_status is None:
            case["reason"] = case["reason"] or "report has no acceptance status"
    except FileNotFoundError:
        case["status"] = "BLOCKED" if explicit_status == "PASS" else explicit_status or "NOT_RUN"
        case["reason"] = f"report missing: {reference}"
    except (OSError, ValueError) as error:
        case["status"] = "FAIL"
        case["reason"] = str(error)
    return case


def stats(values):
    if not values:
        return None
    return {
        "mean": fmean(values), "median": median(values),
        "minimum": min(values), "maximum": max(values),
        "sample_standard_deviation": stdev(values) if len(values) > 1 else None,
    }


def benchmark_summary(report, case, revision):
    repetitions = report["repetitions"]
    if not isinstance(repetitions, list) or not repetitions:
        raise ValueError("benchmark repetitions must be a nonempty array")
    workload_keys = (
        "mode", "build_profile", "precision", "fixture_fingerprint", "batch_size",
        "sequence_length", "warmup_iterations", "measured_iterations", "seed",
        "timing_scope",
    )
    successful, seen = [], set()
    backend = device = workload = None
    for row in repetitions:
        if not isinstance(row, dict):
            raise ValueError("benchmark repetition must be an object")
        if row.get("source_commit") != revision:
            raise ValueError("benchmark repetition source_commit differs from the acceptance plan")
        row_backend = row.get("backend")
        row_device = row.get("device")
        if row_backend not in ("cpu", "cuda") or (
            case["backend"] is not None and row_backend != case["backend"]
        ):
            raise ValueError("benchmark repetition backend differs from the acceptance plan")
        row_workload = {key: row.get(key) for key in workload_keys}
        if row_workload["fixture_fingerprint"] != report.get("fixture_fingerprint") or (
            case["fixture_fingerprint"] is not None
            and row_workload["fixture_fingerprint"] != case["fixture_fingerprint"]
        ):
            raise ValueError("benchmark repetition fixture differs from the acceptance plan")
        if backend is None:
            backend, device, workload = row_backend, row_device, row_workload
        elif (backend, device, workload) != (row_backend, row_device, row_workload):
            raise ValueError("benchmark repetitions mix different workloads or devices")
        index = row.get("repeat_index")
        if type(index) is not int or index < 0 or index in seen:
            raise ValueError("benchmark repetition index is invalid or duplicated")
        seen.add(index)
        status = row.get("status")
        if status == "FAIL":
            continue
        if status != "PASS":
            raise ValueError("benchmark repetition status must be PASS or FAIL")
        for key in ("elapsed_seconds", "tokens_per_second"):
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid benchmark {key}")
        for key in ("valid_tokens", "model_parameters"):
            if type(row.get(key)) is not int or row[key] <= 0:
                raise ValueError(f"invalid benchmark {key}")
        successful.append(row)

    identity = None
    if successful:
        workload = {**workload, "model_parameters": successful[0]["model_parameters"]}
        if workload["mode"] == "infer":
            workload = {**workload, **{
                key: successful[0].get(key) for key in ("prompt_token_ids", "max_new_tokens")
            }}
        if any(row.get(key) != value for row in successful for key, value in workload.items()):
            raise ValueError("benchmark repetitions differ in model or inference configuration")
        tokens = sorted({row["valid_tokens"] for row in successful})
        if all(value is not None for value in workload.values()) and len(tokens) == 1:
            identity = {**workload, "valid_tokens": tokens[0]}

    return {
        "backend": backend, "device": device, "workload": identity,
        "successful_repetitions": len(successful),
        "failed_repetitions": len(repetitions) - len(successful),
        "tokens_per_second": stats([row["tokens_per_second"] for row in successful]),
        "elapsed_seconds": stats([row["elapsed_seconds"] for row in successful]),
    }


def benchmark_speedups(cases):
    measured = [
        case for case in cases
        if case["status"] == "PASS" and case["benchmark"] is not None
        and case["benchmark"]["workload"] is not None
    ]
    rows = []
    for cpu in measured:
        reference = cpu["benchmark"]
        if reference["backend"] != "cpu":
            continue
        for cuda in measured:
            candidate = cuda["benchmark"]
            if candidate["backend"] != "cuda" or candidate["workload"] != reference["workload"]:
                continue
            cpu_rate = reference["tokens_per_second"]["mean"]
            cuda_rate = candidate["tokens_per_second"]["mean"]
            ratio = cuda_rate / cpu_rate
            if math.isfinite(ratio):
                rows.append({
                    "cpu_case": cpu["name"], "cuda_case": cuda["name"],
                    "cpu_mean_tokens_per_second": cpu_rate,
                    "cuda_mean_tokens_per_second": cuda_rate, "cuda_over_cpu": ratio,
                })
    return rows


def aggregate(plan_path):
    plan = read_object(plan_path)
    if type(plan.get("schema_version")) is not int or plan["schema_version"] != 1:
        raise ValueError("unsupported acceptance plan schema")
    revision = nonempty(plan.get("source_revision"), "source_revision")
    run_id = nonempty(plan.get("run_id"), "run_id")
    specs = plan.get("cases")
    if not isinstance(specs, list) or not specs:
        raise ValueError("acceptance plan must list cases")
    cases = [prepare_case(spec, plan_path.parent, revision) for spec in specs]
    if len({case["name"] for case in cases}) != len(cases):
        raise ValueError("acceptance plan has duplicate case names")
    mandatory = {case["status"] for case in cases if case["mandatory"]}
    if not mandatory:
        raise ValueError("acceptance plan must contain a mandatory case")
    if "FAIL" in mandatory:
        status = "FAIL"
    elif mandatory == {"PASS"}:
        status = "PASS"
    elif mandatory & {"PASS", "PARTIAL"}:
        status = "PARTIAL"
    elif "BLOCKED" in mandatory:
        status = "BLOCKED"
    else:
        status = "NOT_RUN"
    return {
        "schema_version": 1, "source_revision": revision, "run_id": run_id,
        "status": status, "cases": cases, "benchmark_speedups": benchmark_speedups(cases),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="case plan, with report paths relative to this file")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = aggregate(args.plan.resolve())
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "summary.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
        )
        with (args.output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=CASE_FIELDS)
            writer.writeheader()
            for case in result["cases"]:
                writer.writerow({
                    **case,
                    "benchmark": json.dumps(case["benchmark"]) if case["benchmark"] else None,
                })
        with (args.output_dir / "benchmark-speedups.csv").open(
            "w", newline="", encoding="utf-8",
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=(
                "cpu_case", "cuda_case", "cpu_mean_tokens_per_second",
                "cuda_mean_tokens_per_second", "cuda_over_cpu",
            ))
            writer.writeheader()
            writer.writerows(result["benchmark_speedups"])
        print(f"Acceptance status: {result['status']}")
    except (OSError, ValueError) as error:
        print(f"summary error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
