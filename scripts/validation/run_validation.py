"""Resumable bounded MiniJarvis validation on Linux, using isolated Cargo trees."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile

from build_guard import run_build
from workflows import compare, early_stopping, inventory, portability, read, require, snapshot, train, unicode_case, write

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
POLICY_VERSION = 1
REPAIR_STAGES = ("strict-history", "adam-reference", "adam-isolation", "adam-first-step",
                 "updated-forward", "adam-multistep", "adam-negative")
REPAIR_REQUIRED = (*REPAIR_STAGES, "resume")
NO_FIXTURE = {"environment", "cpu-reference", "early-stopping", "strict-history",
              "adam-reference", "adam-negative"}
STAGES = ("environment", "cpu-reference", "cuda-parity", *REPAIR_STAGES, "resume",
          "portability", "unicode", "early-stopping", "benchmarks", "summarize")


class StageFailure(ValueError):
    def __init__(self, failure_kind, message, returncode=1):
        super().__init__(message)
        self.failure_kind = failure_kind
        self.returncode = returncode


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def checksum(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


class Context:
    def __init__(self, args):
        self.mode = args.mode
        self.backends = ["cpu", "cuda"] if self.mode == "gpu" else ["cpu"]
        self.index = args.gpu_index
        self.profile = args.profile
        self.jobs = args.jobs
        self.root = Path(args.evidence).expanduser().resolve()
        require(ROOT not in self.root.parents and self.root != ROOT, "choose an evidence directory outside the checkout")
        self.root.mkdir(parents=True, exist_ok=True)
        self.revision = git("rev-parse", "HEAD")
        self.verify_source()
        self.tools = {}
        self.out = None

    def verify_source(self):
        require(git("rev-parse", "HEAD") == self.revision, "source revision changed during validation")
        require(not git("status", "--porcelain", "--untracked-files=all"),
                "validation requires a clean checkout so evidence matches the recorded source")

    def command(self, args, *, env=None, expected_error=None):
        args = list(map(str, args))
        with (self.out / "commands.log").open("a", encoding="utf-8") as log:
            print(shlex.join(args), file=log, flush=True)
            result = subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT) if expected_error is None else subprocess.run(
                args, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if expected_error is not None:
                print(result.stdout, file=log)
                require(result.returncode != 0 and expected_error in result.stdout.lower(), f"expected rejection containing {expected_error}")
            else:
                result.check_returncode()

    def executable(self, name, backend):
        key = name, backend
        if key in self.tools:
            return self.tools[key]
        require(backend in self.backends, f"backend {backend} disabled in this run")
        target = ROOT / "target" / f"validation-{backend}"
        require(shutil.disk_usage(ROOT).free >= 2 * 1024**3, "less than 2 GiB available")
        env = dict(os.environ, CARGO_TARGET_DIR=str(target), CARGO_BUILD_JOBS=str(self.jobs),
                   CARGO_INCREMENTAL="0", CARGO_PROFILE_DEV_DEBUG="0", CARGO_PROFILE_TEST_DEBUG="0")
        args = ["cargo", "build", "--locked", "-p", "mj-burn", "--bin", name, "--message-format=json-render-diagnostics"]
        if self.profile == "release":
            args.append("--release")
        if backend == "cuda":
            args.extend(["--features", "cuda"])
        stdout = self.out / f"cargo-{name}-{backend}.jsonl"
        with stdout.open("w") as messages, (self.out / "commands.log").open("a") as log:
            print(shlex.join(args), file=log, flush=True)
            run_build(args, cwd=ROOT, env=env, stdout=messages, stderr=log, samples=self.out / "build-resources.csv")
        files = [row["executable"] for row in map(json.loads, stdout.read_text().splitlines())
                 if row.get("target", {}).get("name") == name and row.get("executable")]
        require(len(files) == 1 and target in Path(files[0]).resolve().parents, "Cargo returned an unexpected executable")
        self.tools[key] = files[0]
        return files[0]

    def cpu_test(self, *selector):
        env = dict(os.environ, CARGO_TARGET_DIR=str(ROOT / "target" / "validation-cpu"),
                   CARGO_BUILD_JOBS=str(self.jobs), CARGO_INCREMENTAL="0",
                   CARGO_PROFILE_DEV_DEBUG="0", CARGO_PROFILE_TEST_DEBUG="0")
        command = ["cargo", "test", "--locked", "-p", "mj-burn", *selector]
        with (self.out / "commands.log").open("a", encoding="utf-8") as log:
            print(shlex.join(command), file=log, flush=True)
            run_build(command, cwd=ROOT, env=env, stdout=log, stderr=log,
                      samples=self.out / "build-resources.csv")

    def device_index(self, backend):
        return self.index if backend == "cuda" else 0

    def binary(self, name, backend, *args):
        self.command([self.executable(name, backend), *args])

    def cli(self, name, backend, *args, expected_error=None):
        device = ["--backend", backend]
        if backend == "cuda":
            device.extend(["--gpu-index", self.index])
        self.command([self.executable(name, backend), *device, *args], expected_error=expected_error)

    def record_path(self, stage):
        mode = "shared" if stage == "cpu-reference" else self.mode
        return self.root / f"{stage}-{mode}.json"

    def configuration(self, stage, input_id):
        use_cuda = self.mode == "gpu" and stage != "cpu-reference"
        return checksum([stage, POLICY_VERSION, self.revision, self.profile, input_id, self.jobs,
                         self.index if use_cuda else None,
                         os.environ.get("CUDA_VISIBLE_DEVICES") if use_cuda else None,
                         "gpu" if use_cuda else "cpu"])

    def stage_inputs(self, stage):
        if stage in NO_FIXTURE:
            return None, None
        reference = self.record("cpu-reference")
        identities = [reference["artifacts"]]
        if stage in ("adam-first-step", "adam-isolation") and self.mode == "gpu":
            identities.append(self.record("cuda-parity", strict_diagnostic=True)["artifacts"])
        return self.root / reference["directory"] / "fixture", checksum(identities)

    def record(self, stage, *, strict_diagnostic=False):
        record = read(self.record_path(stage))
        require(record["source_revision"] == self.revision and record["profile"] == self.profile
                and record.get("validation_policy_version") == POLICY_VERSION,
                f"{stage} revision, profile or validation policy changed")
        _, input_id = self.stage_inputs(stage)
        require(record["configuration_hash"] == self.configuration(stage, input_id), f"{stage} configuration changed")
        expected_strict = (strict_diagnostic and stage == "cuda-parity"
                           and record.get("failure_kind") == "strict_numerical")
        require(record["status"] == "PASS" or (expected_strict and record["status"] == "FAIL"),
                f"{stage} did not pass")
        path = self.root / record["directory"]
        require(path.resolve().parent == self.root and inventory(path) == record["artifacts"],
                f"{stage} artifact manifest differs")
        if expected_strict:
            reference = self.record("cpu-reference")
            fixture_manifest = read(self.root / reference["directory"] / "fixture" / "fixture.json")
            require(strict_numeric_failure(self, path / "parity.json", fixture_manifest["fixture_fingerprint"]),
                    "strict diagnostic does not identify a compatible numerical failure")
        return record


def benchmarks(ctx, fixture, out):
    for backend in ctx.backends:
        for batch in (1, 2, 4):
            for mode in ("train", "eval", "infer"):
                case = out / f"{backend}-{mode}-B{batch}"
                command = [sys.executable, SCRIPTS / "monitor_resources.py", "--output-dir", str(case) + "-resources"]
                if backend == "cpu":
                    command.append("--no-gpu")
                bench = [ctx.executable("benchmark_lm", backend), "--backend", backend, "--mode", mode,
                         "--fixture", fixture, "--batch-size", batch, "--sequence-length", 16,
                         "--warmup", 2, "--iterations", 5, "--repeats", 3, "--output-dir", case]
                if backend == "cuda":
                    bench.extend(["--gpu-index", ctx.index])
                ctx.command([*command, "--", *bench])
    return {"status": "PASS"}


def strict_numeric_failure(ctx, path, fingerprint):
    try:
        report = read(path)
        rows = report["results"]
        return (report["status"] == "FAIL" and report["source_revision"] == ctx.revision
                and report["fixture_fingerprint"] == fingerprint and isinstance(rows, list)
                and bool(rows) and all(type(row["passed"]) is bool for row in rows)
                and any(not row["passed"] for row in rows))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def strict_diagnostic(ctx, fixture, reference, candidate, prefix):
    try:
        compare(ctx, reference, candidate, prefix)
    except subprocess.CalledProcessError as error:
        fingerprint = read(fixture / "fixture.json")["fixture_fingerprint"]
        if strict_numeric_failure(ctx, prefix.with_suffix(".json"), fingerprint):
            return "FAIL"
        log = (ctx.out / "commands.log").read_text(encoding="utf-8", errors="replace")
        message = log.rsplit("Error:", 1)[-1].strip().lower()
        kind = "structural" if any(term in message for term in (
            "incompatible snapshot", "missing or unexpected", "shape mismatch",
            "gradient count mismatch", "invalid checkpoint step",
        )) else "fatal_execution"
        raise StageFailure(kind, "strict comparison failed before producing valid numeric evidence",
                           error.returncode) from error
    return "PASS"


def policy_report(ctx, args, output, backend="cpu"):
    try:
        ctx.binary("validate_adam_policy", backend, *args)
    except subprocess.CalledProcessError as error:
        if not output.is_file():
            raise StageFailure("fatal_execution", "Adam policy produced no report", error.returncode) from error
        report = read(output)
        if report.get("status") == "FAIL":
            raise StageFailure(report.get("failure_kind") or "methodology", "Adam policy gate failed",
                               error.returncode) from error
        raise
    if not output.is_file():
        raise StageFailure("incomplete_evidence", "Adam policy did not write a report")
    report = read(output)
    if report.get("validation_policy_version") != POLICY_VERSION or report.get("status") != "PASS":
        raise StageFailure("incomplete_evidence", "Adam report policy version or status is incompatible")
    return report


def run_repaired(ctx, stage, fixture):
    out = ctx.out
    if stage == "strict-history":
        historical = ROOT / "PART12C2-CUDA-NUMERICAL-PARITY-DIAGNOSTIC.md"
        target = out / historical.name
        shutil.copyfile(historical, target)
        require("**Status: FAIL (diagnosed)." in target.read_text(encoding="utf-8"),
                "historical strict failure marker missing")
        return {"status": "PASS", "historical_strict_status": "FAIL", "artifact": target.name}
    if stage == "adam-reference":
        ctx.cpu_test("--lib", "validation::adam_reference")
    elif stage == "adam-isolation":
        literal = out / "literal-oracle.json"
        ctx.cli("validate_adam_isolation", "cpu", "--output", literal)
        for backend in ctx.backends:
            ctx.cli("validate_adam_isolation", backend, "--gradients", literal, "--compare", literal,
                    "--output", out / f"{backend}-literal-replay.json")
        scenarios = [("cpu", fixture.parent / "reference.json")]
        if ctx.mode == "gpu":
            strict = ctx.record("cuda-parity", strict_diagnostic=True)
            scenarios.append(("cuda", ctx.root / strict["directory"] / "candidate.json"))
        for origin, raw in scenarios:
            first = out / f"{origin}-snapshot-oracle.json"
            ctx.cli("validate_adam_isolation", origin, "--snapshot", raw, "--output", first)
            for backend in ctx.backends:
                second = out / f"{backend}-{origin}-snapshot-replay.json"
                ctx.cli("validate_adam_isolation", backend, "--snapshot", raw,
                        "--compare", first, "--output", second)
        for report_path in out.glob("*.json"):
            require(read(report_path).get("status") == "PASS", f"isolation failed: {report_path.name}")
    elif stage == "adam-first-step":
        cpu = fixture.parent / "reference.json"
        if ctx.mode == "gpu":
            raw = ctx.record("cuda-parity", strict_diagnostic=True)
            candidate = ctx.root / raw["directory"] / "candidate.json"
        else:
            candidate = fixture.parent / "repeat.json"
        result = policy_report(ctx, ["compare", cpu, candidate, out / "policy.json", out / "policy.csv"],
                               out / "policy.json")
        required = (
            "strict_upstream_status", "gradient_parity_status", "discrete_status",
            "initial_parameter_identity_status", "fp64_reference_status",
            "parameter_consistency_status", "conditioning_status",
        )
        if any(result.get(field) != "PASS" for field in required):
            raise StageFailure("methodology", "independent Adam policy gate did not pass")
        return {"status": "PASS", "report": "policy.json", "strict_status": result["strict_status"]}
    elif stage == "updated-forward":
        for origin in ctx.backends:
            base = out / f"{origin}-updated"
            base.mkdir()
            metrics = train(ctx, origin, fixture / "corpus", base / "train", 1, "--resume", fixture / "initial")
            checkpoint = Path(metrics["latest_checkpoint"])
            for label, backend in (("reference", "cpu"), ("candidate", ctx.backends[-1])):
                ctx.binary("validate_parity", backend, "forward", fixture, backend,
                           ctx.device_index(backend), checkpoint, base / f"{label}.json")
            candidate = base / "candidate.json"
            try:
                ctx.binary("validate_parity", "cpu", "compare-forward", base / "reference.json", candidate,
                           base / "report.json", base / "report.csv")
            except subprocess.CalledProcessError as error:
                if not (base / "report.json").is_file():
                    raise
                report = read(base / "report.json")
                raise StageFailure(report["failure_kind"], "same-checkpoint forward failed",
                                   error.returncode) from error
            require(read(base / "report.json").get("status") == "PASS", "missing forward acceptance")
    elif stage == "adam-multistep":
        trajectories = {}
        for backend in ctx.backends:
            path = out / backend
            policy_report(ctx, ["multi", fixture, backend, ctx.device_index(backend), path],
                          path / "report.json", backend)
        if ctx.mode == "gpu":
            for step in (1, 2, 5, 10):
                raw = f"step-{step:02}.json"
                comparison = out / f"strict-trajectory-{step:02}"
                trajectories[str(step)] = strict_diagnostic(
                    ctx, fixture, out / "cpu" / raw, out / "cuda" / raw, comparison)
        return {"status": "PASS", "independent_trajectory_statuses": trajectories}
    elif stage == "adam-negative":
        ctx.cpu_test("--test", "adam_policy")
        ctx.cpu_test("--test", "updated_forward")
        ctx.command([sys.executable, "-B", SCRIPTS / "test_repaired_runner.py"])
    return {"status": "PASS"}


def execute(ctx, stage, fixture):
    out = ctx.out
    if stage in REPAIR_STAGES:
        return run_repaired(ctx, stage, fixture)
    if stage == "environment":
        for cmd in (["rustc", "--version"], ["cargo", "--version"], ["rustup", "show"], ["free", "-h"], ["df", "-h", str(ROOT)]):
            ctx.command(cmd)
        if ctx.mode == "gpu":
            ctx.command(["nvidia-smi"])
    elif stage == "cpu-reference":
        fixture = out / "fixture"
        ctx.binary("validate_parity", "cpu", "fixture", fixture)
        for label in ("reference", "repeat"):
            snapshot(ctx, "cpu", fixture, out / f"{label}.json")
        compare(ctx, out / "reference.json", out / "repeat.json", out / "parity")
    elif stage == "cuda-parity":
        require(ctx.mode == "gpu", "cuda-parity requires --mode gpu")
        snapshot(ctx, "cuda", fixture, out / "candidate.json")
        status = strict_diagnostic(ctx, fixture, fixture.parent / "reference.json", out / "candidate.json", out / "parity")
        if status == "FAIL":
            raise StageFailure("strict_numerical", "original strict parity failed; see parity.json")
    elif stage == "resume":
        for backend in ctx.backends:
            ctx.binary("validate_resume", backend, fixture, backend, ctx.device_index(backend), out / backend)
    elif stage == "portability":
        return portability(ctx, fixture, out)
    elif stage == "unicode":
        return unicode_case(ctx, fixture, out)
    elif stage == "early-stopping":
        return early_stopping(ctx, out)
    elif stage == "benchmarks":
        return benchmarks(ctx, fixture, out)
    return {"status": "PASS"}


def repair_status(mode, cases):
    entries = {case["name"]: case for case in cases}
    strict = entries.get("cuda-parity", {})
    original = strict.get("status", "NOT_RUN")
    required = [entries.get(stage, {}).get("status", "NOT_RUN") for stage in REPAIR_REQUIRED]
    if strict.get("failure_kind") != "strict_numerical":
        required.append(original)
    if "FAIL" in required:
        methodology = "FAIL"
    elif mode == "gpu" and all(status == "PASS" for status in required):
        methodology = "PASS"
    elif any(status == "PASS" for status in required):
        methodology = "PARTIAL"
    elif "BLOCKED" in required:
        methodology = "BLOCKED"
    else:
        methodology = "NOT_RUN"
    return {
        "validation_policy_version": POLICY_VERSION, "mode": mode,
        "original_strict_status": original, "historical_strict_status": "FAIL",
        "methodology_status": methodology,
        "independent_trajectory_status": "PARTIAL" if mode == "gpu" else "NOT_RUN",
        "gpu_runtime_verified": mode == "gpu" and methodology == "PASS",
    }


def summarize(ctx):
    cases = []
    failures = {}
    for stage in STAGES[:-1]:
        try:
            record = ctx.record(stage)
            cases.append(dict(name=stage, kind=stage, mandatory=True, status="PASS",
                              report=record["directory"] + "/result.json"))
            directory = ctx.root / record["directory"]
            patterns = {
                "cpu-reference": ("parity.json",),
                "cuda-parity": ("parity.json",),
                "resume": ("*/report.json",),
                "portability": ("*/*-comparison.json",),
                "adam-first-step": ("policy.json",),
                "updated-forward": ("*/report.json",),
                "adam-multistep": ("*/report.json",),
            }
            for pattern in patterns.get(stage, ()):
                for report in sorted(directory.glob(pattern)):
                    cases.append(dict(name=f"{stage}:{report.relative_to(directory)}", kind=stage,
                                      mandatory=True, report=str(report.relative_to(ctx.root)), status="PASS"))
            if stage == "benchmarks":
                for filename, kind in [("benchmark.json", "benchmark"), ("resource-summary.json", "resources")]:
                    for report in sorted(directory.glob("*/" + filename)):
                        cases.append(dict(name=report.parent.name, kind=kind, mandatory=True,
                                          report=str(report.relative_to(ctx.root)), status="PASS"))
        except (OSError, KeyError, ValueError) as error:
            path = ctx.record_path(stage)
            case = dict(name=stage, kind=stage, mandatory=True,
                        status="FAIL" if path.exists() else "NOT_RUN", reason=str(error))
            if path.exists():
                try:
                    failed_record = read(path)
                    kind = failed_record.get("failure_kind")
                    if stage == "cuda-parity" and kind == "strict_numerical":
                        diagnostic = ctx.record(stage, strict_diagnostic=True)
                        case["report"] = diagnostic["directory"] + "/parity.json"
                        failures[stage] = kind
                    elif kind in ("fatal_execution", "incomplete_evidence", "structural", "methodology"):
                        failures[stage] = kind
                    case["reason"] = failed_record.get("error") or case["reason"]
                except (OSError, KeyError, ValueError):
                    pass
            cases.append(case)
    if ctx.mode == "cpu":
        for stage in ("resume", "portability", "unicode", "early-stopping", "benchmarks"):
            cases.append(dict(name="cuda-" + stage, kind=stage, mandatory=True, status="NOT_RUN"))
    plan = ctx.root / f"plan-{ctx.mode}.json"
    write(plan, dict(schema_version=1, source_revision=ctx.revision, run_id=ctx.root.name, cases=cases))
    ctx.out = Path(tempfile.mkdtemp(prefix="summary-", dir=ctx.root))
    ctx.command([sys.executable, SCRIPTS / "summarize_results.py", "--plan", plan, "--output-dir", ctx.out / "report"])
    summary = read(ctx.out / "report" / "summary.json")
    for case in summary["cases"]:
        if case["name"] in failures:
            case["failure_kind"] = failures[case["name"]]
    policy = repair_status(ctx.mode, summary["cases"])
    if any(case["status"] == "FAIL" for case in summary["cases"]
           if ":" in case["name"] and case["name"].partition(":")[0] in REPAIR_REQUIRED):
        policy["methodology_status"] = "FAIL"
        policy["gpu_runtime_verified"] = False
    write(ctx.out / "report" / "repair-acceptance.json", {
        **policy, "source_revision": ctx.revision, "run_id": ctx.root.name,
        "original_strict_case": next(case for case in summary["cases"] if case["name"] == "cuda-parity"),
        "repair_cases": [case for case in summary["cases"]
                         if case["name"].partition(":")[0] in REPAIR_REQUIRED],
    })
    for action in ("create", "verify"):
        subprocess.run([sys.executable, SCRIPTS / "generate_manifest.py", action,
                        "--root", ctx.root, "--source-revision", ctx.revision, "--run-id", ctx.root.name],
                       cwd=ROOT, check=True)
    print(ctx.out)
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "all"))
    parser.add_argument("--mode", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--profile", choices=("dev", "release"), default="dev")
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=int(os.getenv("CARGO_BUILD_JOBS", "2")))
    parser.add_argument("--evidence", default=os.getenv("MJ_EVIDENCE_DIR", "/tmp/minijarvis-validation"))
    args = parser.parse_args()
    require(args.gpu_index >= 0 and args.jobs >= 1, "invalid GPU index or Cargo job count")
    if args.evidence == "/tmp/minijarvis-validation":
        print("Runtime-local evidence is temporary. Choose persistent storage with MJ_EVIDENCE_DIR or --evidence.", file=sys.stderr)
    ctx = Context(args)
    with (ctx.root / ".runner.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in STAGES if args.stage == "all" else [args.stage]:
            ctx.verify_source()
            if stage == "summarize":
                policy = summarize(ctx)
                if args.stage == "all" and ctx.mode == "gpu":
                    require(policy["methodology_status"] == "PASS", "repaired GPU acceptance did not pass")
                continue
            if stage == "cuda-parity" and args.stage == "all" and ctx.mode == "cpu":
                continue
            fixture, input_id = ctx.stage_inputs(stage)
            key = ctx.configuration(stage, input_id)
            try:
                previous = ctx.record(stage, strict_diagnostic=args.stage == "all")
                if previous["configuration_hash"] == key:
                    print("Reusing verified", stage, previous["status"], flush=True)
                    continue
            except (OSError, ValueError, KeyError):
                pass
            ctx.out = Path(tempfile.mkdtemp(prefix=f"{stage}-", dir=ctx.root))
            record = dict(stage=stage, source_revision=ctx.revision, profile=ctx.profile,
                          validation_policy_version=POLICY_VERSION,
                          configuration_hash=key, input_fingerprint=input_id, started=now(),
                          directory=ctx.out.name, status="FAIL", exit_status=1)
            try:
                result = execute(ctx, stage, fixture)
                ctx.verify_source()
                result["source_revision"] = ctx.revision
                result["run_id"] = ctx.root.name
                write(ctx.out / "result.json", result)
                record.update(status=result["status"], exit_status=0)
            except BaseException as error:
                record["error"] = str(error)
                record["failure_kind"] = getattr(error, "failure_kind", "fatal_execution")
                record["exit_status"] = getattr(error, "returncode", 1)
                if not (args.stage == "all" and stage == "cuda-parity"
                        and record["failure_kind"] == "strict_numerical"):
                    raise
            finally:
                record.update(ended=now(), artifacts=inventory(ctx.out))
                dest = ctx.record_path(stage)
                temporary = dest.with_suffix(".tmp")
                write(temporary, record)
                temporary.replace(dest)
                print(stage, record["status"], ctx.out, flush=True)


if __name__ == "__main__":
    main()
