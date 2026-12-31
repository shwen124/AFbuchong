#!/usr/bin/env python3
"""Portable Linux worker for remaining.json. A plain invocation only lists jobs.

    python3 srcs/www488_baselines/run_remaining.py --dry-run
    CUDA_VISIBLE_DEVICES=0 python3 srcs/www488_baselines/run_remaining.py --run
    CUDA_VISIBLE_DEVICES=1 python3 srcs/www488_baselines/run_remaining.py --run

Use the same unpacked project on each card so workers share locks and results.
Select disjoint cases or methods on independent servers with separate disks.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / "srcs/www488_baselines"
LOGS = ROOT / "logs/www488_baselines"
OUTPUT = ROOT / "outputs/www488_baselines"
STATES = ROOT / "checkpoints/www488_baselines"
CASES = {"lume_llama", "lume_qwen", "lume_ministral", "crapii_llama",
         "crapii_qwen", "crapii_ministral", "api4_llama"}
METHODS = {"ldede", "revs_edit", "apneap", "pane"}


def load_jobs(path):
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict) or not isinstance(obj.get("jobs"), list):
        raise ValueError("remaining.json must contain a jobs array")
    jobs = []
    for line, item in enumerate(obj["jobs"], 1):
        if not isinstance(item, dict):
            raise ValueError(f"Invalid job #{line}")
        case, method = item.get("case"), item.get("method")
        if not (isinstance(case, str) and case in CASES and
                isinstance(method, str) and method in METHODS):
            raise ValueError(f"Unknown case or method in job #{line}")
        if (case, method) not in jobs:
            jobs.append((case, method))
    # Preserve the owner's ordering except for an out-of-order prerequisite.
    for case, method in list(jobs):
        parent = (case, "ldede")
        if method == "pane" and parent in jobs and jobs.index(parent) > jobs.index((case, method)):
            jobs.remove(parent)
            jobs.insert(jobs.index((case, method)), parent)
    return jobs


def selected(opts, allowed):
    names = {s.strip() for group in opts for item in group for s in item.split(",")}
    if allowed == METHODS and "revs" in names:
        names.remove("revs")
        names.add("revs_edit")
    if names - allowed:
        raise ValueError("Unknown selector: " + ", ".join(sorted(names - allowed)))
    return names


def finished(case, method):
    metric = OUTPUT / case / method / "metrics"
    if (metric / "summary.json").is_file():
        return "complete"
    if (metric / "identity.json").is_file():
        return "no edit"
    return None


def pane_ready(case, jobs):
    # Completed static runs omitted from the manifest can provide just the
    # localization and its provenance. pane.py verifies the actual digests.
    if (case, "ldede") in jobs and not finished(case, "ldede"):
        return False
    state, out = STATES / case / "ldede", OUTPUT / case / "ldede"
    return all(p.is_file() for p in (state / "edit.pt", state / "source.json",
                                    out / "settings.json", out / "measurement.json"))


def command(case, method):
    env = "ministral3" if case.endswith("_ministral") else "default"
    py = ROOT / ".venvs" / env / "bin/python"
    target = [CODE / "pane.py", case] if method == "pane" else [
        CODE / "launch.py", case, method, "run"]
    return [str(s) for s in (py, "-u", *target)]


@contextmanager
def claim(name, wait=False):
    import fcntl
    with (LOGS / "locks" / (name + ".lock")).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield None
        else:
            # Releasing by close keeps the lock alive in a surviving child.
            yield handle.fileno()


def event(gpu, case, method, status):
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    line = f"{stamp} {status} {case} {method} gpu={gpu}"
    print(line, flush=True)
    name = "conditional.log" if method == "pane" else "queue.log"
    with (LOGS / name).open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def run_one(case, method, gpu, locks):
    cmd = command(case, method)
    if not os.access(cmd[0], os.X_OK) or not Path(cmd[2]).is_file():
        event(gpu, case, method, "error missing executable or script")
        print(shlex.join(cmd), file=sys.stderr)
        return False
    environ = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false", WANDB_MODE="disabled")
    environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    logfile = LOGS / f"{case}.{method}.run.log"
    event(gpu, case, method, "begin")
    with logfile.open("ab") as log:
        child = subprocess.run(cmd, cwd=ROOT, env=environ, stdout=log,
                               stderr=subprocess.STDOUT, pass_fds=locks)
    status = finished(case, method)
    if child.returncode or not status:
        event(gpu, case, method, f"error rc={child.returncode}")
        print(f"Inspect {logfile}", file=sys.stderr)
        return False
    event(gpu, case, method, status)
    return True


def work(jobs, wanted, gpu):
    if os.name != "posix":
        raise ValueError("Use a Linux server to run the experiments")
    if not re.fullmatch(r"(?:0|[1-9][0-9]*|(?:GPU|MIG)-[a-fA-F0-9-]+)", gpu):
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one device per worker")
    os.umask(0o077)
    (LOGS / "locks").mkdir(parents=True, exist_ok=True)
    failed = False
    with claim("gpu-" + gpu) as gpu_lock:
        if gpu_lock is None:
            raise ValueError("A worker already owns this GPU in this project")
        # A second pass for blocked dependencies lets each card do other
        # available work before it waits for an LDEDE job on a sibling card.
        pending = [(case, method, False) for case, method in wanted]
        for case, method, deferred in pending:
            if (LOGS / "PAUSE").exists():
                print("Paused before the next job. Remove logs/www488_baselines/PAUSE to resume.")
                return 1 if failed else 0
            if method == "pane" and not finished(case, method) and not pane_ready(case, jobs):
                # Always release the parent lock before taking a child lock.
                with claim(f"{case}.ldede", wait=deferred) as parent_lock:
                    if parent_lock is None:
                        print("Waiting for LDEDE", case, flush=True)
                        pending.append((case, method, True))
                        continue
                    if not pane_ready(case, jobs):
                        event(gpu, case, method, "error missing LDEDE prerequisite")
                        failed = True
                        continue
            with claim(f"{case}.{method}") as lock:
                if lock is None:
                    print("Busy", case, method, flush=True)
                    continue
                if finished(case, method):
                    print("Already finished", case, method, flush=True)
                    continue
                if (LOGS / "PAUSE").exists():
                    print("Paused before the next job.")
                    return 1 if failed else 0
                if not run_one(case, method, gpu, (gpu_lock, lock)):
                    failed = True
    return int(failed)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="List jobs, the default")
    mode.add_argument("--run", action="store_true", help="Start one worker")
    for key, allowed in (("case", CASES), ("method", METHODS), ("exclude-method", METHODS)):
        p.add_argument("--" + key, action="append", nargs="+", default=[],
                       help="Space- or comma-separated: " + ", ".join(sorted(allowed)))
    args = p.parse_args()
    try:
        jobs = load_jobs(ROOT / "remaining.json")
        cases = selected(args.case, CASES) or CASES
        methods = (selected(args.method, METHODS) or METHODS) - selected(args.exclude_method, METHODS)
        wanted = [(case, m) for case, m in jobs if case in cases and m in methods]
        if not wanted and jobs:
            p.error("No manifest jobs match this selection")
        if args.run:
            return work(jobs, wanted, os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
        count = 0
        for case, method in wanted:
            status = finished(case, method)
            if status:
                print("Skip", case, method, status)
                continue
            count += 1
            note = ""
            if method == "pane" and not pane_ready(case, jobs):
                note = " [after LDEDE]" if (case, "ldede") in wanted else " [missing LDEDE]"
            print(shlex.join(command(case, method)) + note)
        print(f"Dry run. {count} unfinished out of {len(wanted)} selected. No job started.")
        return 0
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
