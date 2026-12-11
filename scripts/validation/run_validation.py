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
from workflows import compare, early_stopping, inventory, portability, read, require, snapshot, unicode_case, write

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
STAGES = ("environment", "cpu-reference", "cuda-parity", "resume", "portability",
          "unicode", "early-stopping", "benchmarks", "summarize")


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
        return checksum([stage, self.revision, self.profile, input_id, self.jobs,
                         self.index if use_cuda else None,
                         os.environ.get("CUDA_VISIBLE_DEVICES") if use_cuda else None,
                         "gpu" if use_cuda else "cpu"])

    def record(self, stage):
        record = read(self.record_path(stage))
        require(record["source_revision"] == self.revision and record["profile"] == self.profile,
                f"{stage} revision or profile changed")
        input_id = None
        if stage not in ("environment", "cpu-reference", "early-stopping"):
            input_id = checksum(self.record("cpu-reference")["artifacts"])
        require(record["configuration_hash"] == self.configuration(stage, input_id), f"{stage} configuration changed")
        require(record["status"] == "PASS", f"{stage} did not pass")
        path = self.root / record["directory"]
        require(path.resolve().parent == self.root and inventory(path) == record["artifacts"],
                f"{stage} artifact manifest differs")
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


def execute(ctx, stage, fixture):
    out = ctx.out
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
        compare(ctx, fixture.parent / "reference.json", out / "candidate.json", out / "parity")
    elif stage == "resume":
        for backend in ctx.backends:
            ctx.binary("validate_resume", backend, fixture, backend, ctx.index, out / backend)
    elif stage == "portability":
        return portability(ctx, fixture, out)
    elif stage == "unicode":
        return unicode_case(ctx, fixture, out)
    elif stage == "early-stopping":
        return early_stopping(ctx, out)
    elif stage == "benchmarks":
        return benchmarks(ctx, fixture, out)
    return {"status": "PASS"}


def summarize(ctx):
    cases = []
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
            cases.append(dict(name=stage, kind=stage, mandatory=True,
                              status="FAIL" if path.exists() else "NOT_RUN", reason=str(error)))
    if ctx.mode == "cpu":
        for stage in ("resume", "portability", "unicode", "early-stopping", "benchmarks"):
            cases.append(dict(name="cuda-" + stage, kind=stage, mandatory=True, status="NOT_RUN"))
    plan = ctx.root / f"plan-{ctx.mode}.json"
    write(plan, dict(schema_version=1, source_revision=ctx.revision, run_id=ctx.root.name, cases=cases))
    ctx.out = Path(tempfile.mkdtemp(prefix="summary-", dir=ctx.root))
    ctx.command([sys.executable, SCRIPTS / "summarize_results.py", "--plan", plan, "--output-dir", ctx.out / "report"])
    for action in ("create", "verify"):
        subprocess.run([sys.executable, SCRIPTS / "generate_manifest.py", action,
                        "--root", ctx.root, "--source-revision", ctx.revision, "--run-id", ctx.root.name],
                       cwd=ROOT, check=True)
    print(ctx.out)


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
                summarize(ctx)
                continue
            if stage == "cuda-parity" and args.stage == "all" and ctx.mode == "cpu":
                continue
            fixture = None
            input_id = None
            if stage not in ("environment", "cpu-reference", "early-stopping"):
                reference = ctx.record("cpu-reference")
                fixture = ctx.root / reference["directory"] / "fixture"
                input_id = checksum(reference["artifacts"])
            key = ctx.configuration(stage, input_id)
            try:
                previous = ctx.record(stage)
                if previous["configuration_hash"] == key:
                    print("Reusing verified", stage, flush=True)
                    continue
            except (OSError, ValueError, KeyError):
                pass
            ctx.out = Path(tempfile.mkdtemp(prefix=f"{stage}-", dir=ctx.root))
            record = dict(stage=stage, source_revision=ctx.revision, profile=ctx.profile,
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
                record["exit_status"] = getattr(error, "returncode", 1)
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
