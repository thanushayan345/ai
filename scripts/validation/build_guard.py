"""Sample host resources during an isolated Cargo build."""
import csv
import os
import shutil
import signal
import subprocess
import time

DISK_FLOOR = 2 * 1024**3


def available_ram():
    with open("/proc/meminfo") as info:
        return next(int(line.split()[1]) for line in info if line.startswith("MemAvailable:"))


def run_build(args, *, cwd, env, stdout, stderr, samples):
    def sample():
        free = shutil.disk_usage(cwd).free
        writer.writerow([time.time(), free, available_ram()])
        stream.flush()
        if free < DISK_FLOOR:
            raise RuntimeError("build stopped at the 2 GiB free-disk threshold")

    env = dict(env)
    if available_ram() < 2 * 1024**2:
        env["CARGO_BUILD_JOBS"] = "1"
    with samples.open("a", newline="") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(["unix_time", "free_disk_bytes", "available_ram_kib"])
        sample()
        process = subprocess.Popen(args, cwd=cwd, env=env, stdout=stdout,
                                   stderr=stderr, start_new_session=True)
        try:
            while process.poll() is None:
                sample()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
            sample()
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, args)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
