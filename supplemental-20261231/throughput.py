#!/usr/bin/env python3
"""Place in D-PIKE/. List by default. --after-pid PID hands off at the job boundary."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "srcs/www488_baselines"))
import run_remaining as queue

PAUSE = queue.LOGS / "PAUSE"
GPU = "0"
GIB = 1 << 30
STOP = threading.Event()
log = logging.info


def paused():
    return STOP.is_set() or os.path.lexists(PAUSE)


def logfile(job):
    return queue.LOGS / ("%s.%s.run.log" % job)


def stages(job, offset=0):
    """Discard earlier attempts in the append-only log."""
    path = logfile(job)
    seen = set()
    if path.exists():
        with path.open("rb") as stream:
            stream.seek(offset)
            for line in stream:
                if b'"stage"' not in line:
                    continue
                try:
                    stage = json.loads(line)["stage"]
                except (ValueError, TypeError, KeyError):
                    continue
                if stage in ("inputs", "pane_inputs"):
                    seen.clear()
                seen.add(stage)
    return seen


def argv(proc):
    return os.fsdecode((proc / "cmdline").read_bytes()).rstrip("\0").split("\0")


def started(proc):
    # Field 22, excluding the parenthesized process name.
    return int((proc / "stat").read_text().rsplit(")", 1)[1].split()[19])


def predecessor(pid, jobs):
    proc = Path("/proc") / str(pid)
    args = argv(proc)
    lock = queue.LOGS / "locks/gpu-0.lock"
    if ("--run" not in args or not any(
            (proc / "cwd" / a).resolve() == Path(queue.__file__).resolve()
            for a in args if a.endswith("run_remaining.py")) or not any(
            f.resolve() == lock.resolve() for f in (proc / "fd").iterdir())):
        raise RuntimeError("Expected this project's run_remaining.py --run holding GPU 0")
    children = (proc / f"task/{pid}/children").read_text().split()
    for child in children:
        p = proc.parent / child
        cmd = argv(p)
        for job in jobs:
            if cmd[1:] == queue.command(*job)[1:] and (p / "fd/1").resolve() == logfile(job):
                return job, p
    raise RuntimeError("Cannot identify the original worker's current experiment")


def stamp():
    st = PAUSE.lstat()
    return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns


@contextmanager
def gpu_owner(pid, jobs, prefetch=True):
    nonce = "throughput-" + secrets.token_hex(16)
    ours = None

    def release_marker():
        nonlocal ours
        if ours:
            if stamp() != ours or PAUSE.read_text() != nonce:
                raise RuntimeError("PAUSE changed externally, leaving it in place")
            PAUSE.unlink()
            ours = None

    try:
        if paused():
            yield None
            return
        if pid:
            job, child = predecessor(pid, jobs)
            log("Following PID %d, %s", pid, job)
            birth = started(child)
            boot = int(Path("/proc/stat").read_text().split("btime ")[1].split()[0])
            since = boot + birth / os.sysconf("SC_CLK_TCK")
            primed = False
            while not paused():
                if not child.exists() or started(child) != birth or queue.finished(*job):
                    raise RuntimeError("Handoff window missed, original queue left alone")
                current = stages(job)
                if prefetch and not primed and "greedy" in current:
                    primed = True
                    nxt = next((j for j in jobs if j != job and not queue.finished(*j)),None)
                    if nxt:
                        threading.Thread(target=warm,args=(nxt[0],STOP,set()),daemon=True).start()
                if logfile(job).stat().st_mtime >= since and "begin_attack" in current:
                    if predecessor(pid, jobs) != (job, child):
                        raise RuntimeError("Original worker changed")
                    with PAUSE.open("x") as f:
                        f.write(nonce)
                    ours = stamp()
                    log("Requested handoff after %s, waiting for GPU lock", job)
                    break
                STOP.wait(10)
            if not ours:
                yield None
                return
        with queue.claim("gpu-" + GPU, wait=bool(ours)) as fd:
            if fd is None:
                raise RuntimeError("GPU already claimed")
            release_marker()
            yield fd
    finally:
        if ours:
            try:
                release_marker()
            except (OSError, RuntimeError):
                log("No longer own PAUSE, leaving it alone")


def config(case):
    ref = {"lume_llama": "lume_llama_depn128_goldspan_fullmetrics_20260924_nodef_core",
           "crapii_qwen": "table1_crapii_qwen_goldspan_nodef", "api4_llama": "api4_nodef"}
    name = ref.get(case, "table1_" + case + "_nodef")
    return json.loads((ROOT / "configs/pasta/runs" / (name + ".json")).read_text())


def nf4(job):
    return (job[1] != "apneap" and not job[0].startswith("api4_")
            and config(job[0]).get("load_in_4bit") is True)


def available():
    mem = Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]
    free = int(mem) * 1024
    cg = Path("/sys/fs/cgroup")
    for limit, used in [(cg / "memory.max", cg / "memory.current"),
                        (cg / "memory/memory.limit_in_bytes", cg / "memory/memory.usage_in_bytes")]:
        if limit.exists() and limit.read_text().strip().isdigit():
            # Reclaimable page cache is charged to the cgroup, too.
            fields = dict(line.split() for line in (limit.parent / "memory.stat").read_text().splitlines())
            cache = int(fields.get("total_inactive_file", fields.get("inactive_file", 0)))
            free = min(free, int(limit.read_text()) - int(used.read_text()) + cache)
    return free


def capacity():
    try:
        free = int(subprocess.check_output(
            ["nvidia-smi", "-i", GPU, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=5).strip())
        ram, disk = available() / GIB, shutil.disk_usage(ROOT).free / GIB
        log("Free GPU %d MiB, RAM %.1f GiB, disk %.1f GiB", free, ram, disk)
        return free >= 24576 and ram >= 8 and disk >= 12
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        logging.exception("Capacity unknown, keeping this job single")
        return False


def warm(case, done, warmed):
    """Low priority, bounded page-cache hints only. Never write or copy weights."""
    sent = 0
    try:
        os.nice(15)  # Linux niceness is per thread. This thread never starts a job.
        model = (ROOT / config(case)["base_model"]).resolve(strict=True)
        if model in warmed or ROOT not in model.parents:
            return
        files = sorted(model.glob("model*.safetensors")) or sorted(model.glob("pytorch_model*.bin"))
        cap = min(2 * GIB, available() - 6 * GIB)
        for path in files:
            if ROOT not in path.resolve().parents:
                continue
            with path.open("rb") as src:
                size = path.stat().st_size
                for off in range(0, size, 4 << 20):
                    chunk = min(4 << 20, size - off)
                    if (sent + chunk > cap or done.wait(0.125) or paused()
                            or available() < 6 * GIB + chunk):
                        return
                    os.posix_fadvise(src.fileno(), off, chunk, os.POSIX_FADV_WILLNEED)
                    sent += chunk
                    warmed.add(model)
    except Exception:
        logging.exception("Skipping optional read-ahead")
    finally:
        log("Read-ahead requested for %s: %d MiB", case, sent >> 20)


def run(job, gpu, jobs):
    case, method = job
    with queue.claim(case + "." + method) as lock:
        if paused() or queue.finished(*job):
            return True
        if lock is None or (method == "pane" and not queue.pane_ready(case, jobs)):
            logging.error("Busy or missing prerequisite: %s", job)
            return False
        return queue.run_one(case, method, GPU, (gpu, lock))


def schedule(jobs, gpu, opts):
    todo = [j for j in jobs if not queue.finished(*j)]
    failed = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        while todo and not paused():
            job = todo.pop(0)
            if queue.finished(*job):
                continue
            path = logfile(job)
            start = path.stat().st_size if path.exists() else 0
            log("Primary %s, %d pending", job, len(todo))
            active = {job: pool.submit(run, job, gpu, jobs)}
            done = threading.Event()
            primary = active[job]
            primary.add_done_callback(lambda _, flag=done: flag.set())
            check = not opts.serial and nf4(job)
            prefetch = not opts.no_prefetch
            while not done.wait(5):
                if paused() or not todo or not (check or prefetch):
                    break
                seen = stages(job, start)
                if check and "greedy" in seen:
                    check = False
                    extra = next((j for j in todo if j[1] == "pane" and j[0] != job[0]
                                  and nf4(j) and not queue.finished(*j)
                                  and queue.pane_ready(j[0], jobs)), None)
                    if extra and capacity() and not done.is_set() and not paused():
                        log("Companion %s alongside %s", extra, job)
                        todo.remove(extra)
                        active[extra] = pool.submit(run, extra, gpu, jobs)
                if prefetch and todo and "begin_attack" in seen:
                    prefetch = False
                    if all(j[0].split("_")[-1] != todo[0][0].split("_")[-1] for j in active):
                        threading.Thread(target=warm, args=(todo[0][0], done, set()), daemon=True).start()
            # Drain both children before any next job, even on pause or error.
            for name, future in active.items():
                try:
                    if not future.result():
                        failed.append(name)
                except Exception:
                    logging.exception("Worker failed: %s", name)
                    failed.append(name)
                log("Finished %s: %s", name, queue.finished(*name) or "incomplete")
    pending = [j for j in jobs if not queue.finished(*j)]
    log("Paused=%s failed=%s pending=%s", paused(), failed, pending)
    return int(bool(failed or (pending and not paused())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--after-pid", type=int)
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--no-prefetch", action="store_true")
    parser.add_argument("--verified", nargs="+", choices=("qwen","ministral","llama"))
    opts = parser.parse_args()
    jobs = queue.load_jobs(ROOT / "remaining.json")
    if opts.verified:
        original = queue.command
        script = ROOT / "prefix_cache.py"
        def execution(case,method):
            cmd = original(case,method)
            if method=="apneap" and case.split("_")[-1] in opts.verified and script.is_file():
                if hashlib.sha256(script.read_bytes()).hexdigest()=="ec880ac04e7363f14e37ec1a1661dbaabb48511f93cdd461c0734b13b0371c67":
                    cmd[2]=str(script)
            return cmd
        queue.command=execution
    if opts.after_pid is not None and opts.after_pid < 2:
        parser.error("Invalid predecessor PID")
    if not (opts.run or opts.after_pid):
        for job in jobs:
            if not queue.finished(*job):
                print(*job, "NF4 candidate" if nf4(job) else "solo",Path(queue.command(*job)[2]).name)
        return 0
    os.umask(0o077)
    (queue.LOGS / "locks").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(queue.LOGS / "throughput.events.log")])
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: STOP.set())
    with queue.claim("throughput") as owner:
        if owner is None:
            raise RuntimeError("Another throughput scheduler is present")
        with gpu_owner(opts.after_pid, jobs, not opts.no_prefetch) as gpu:
            if gpu is None or paused():
                log("Stopped before launch")
                return 0
            return schedule(jobs, gpu, opts)


if __name__ == "__main__":
    sys.exit(main())
