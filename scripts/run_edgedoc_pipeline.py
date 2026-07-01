"""Run EdgeDoc cache, train, and inference as one serialized job."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "outputs" / "edgedoc" / "logs"
STATUS_PATH = LOG_DIR / "pipeline_status.json"
LOCK_PATH = LOG_DIR / "pipeline.lock"


def write_status(**updates: Any) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if STATUS_PATH.is_file():
        status = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    else:
        status = {}
    status.update(updates)
    status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    STATUS_PATH.write_text(
        json.dumps(status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def acquire_lock() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_PATH.is_file():
        try:
            pid = int(LOCK_PATH.read_text(encoding="utf-8").strip())
        except ValueError:
            pid = -1
        if pid > 0 and process_alive(pid):
            raise RuntimeError(f"Pipeline already running with PID {pid}")
        LOCK_PATH.unlink()
    LOCK_PATH.write_text(str(os.getpid()), encoding="utf-8")


def release_lock() -> None:
    if LOCK_PATH.is_file():
        LOCK_PATH.unlink()


def run_stage(name: str, args: list[str]) -> None:
    stdout_path = LOG_DIR / f"{name}.stdout.log"
    stderr_path = LOG_DIR / f"{name}.stderr.log"
    write_status(
        state="running",
        stage=name,
        **{
            f"{name}_started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            f"{name}_stdout": str(stdout_path),
            f"{name}_stderr": str(stderr_path),
        },
    )
    with stdout_path.open("ab") as stdout, stderr_path.open("ab") as stderr:
        process = subprocess.Popen(
            [sys.executable, *args],
            cwd=ROOT,
            stdout=stdout,
            stderr=stderr,
            stdin=subprocess.DEVNULL,
        )
        write_status(**{f"{name}_pid": process.pid})
        return_code = process.wait()
    write_status(
        **{
            f"{name}_finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            f"{name}_exit_code": return_code,
        }
    )
    if return_code != 0:
        raise RuntimeError(f"{name} exited with code {return_code}")


def main() -> int:
    acquire_lock()
    write_status(
        state="running",
        pid=os.getpid(),
        root=str(ROOT),
        started_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    try:
        run_stage(
            "cache",
            [
                "-u",
                "-m",
                "src.train_edgedoc",
                "cache",
                "--config",
                "configs/edgedoc.yaml",
                "--device",
                "cuda:0",
            ],
        )
        run_stage(
            "train",
            [
                "-u",
                "-m",
                "src.train_edgedoc",
                "train",
                "--config",
                "configs/edgedoc.yaml",
                "--device",
                "cuda:0",
            ],
        )
        run_stage(
            "infer",
            [
                "-u",
                "-m",
                "src.train_edgedoc",
                "infer",
                "--config",
                "configs/edgedoc.yaml",
                "--device",
                "cuda:0",
            ],
        )
        write_status(
            state="complete",
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )
        return 0
    except Exception as error:
        write_status(
            state="failed",
            error=repr(error),
            finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )
        return 1
    finally:
        release_lock()


if __name__ == "__main__":
    raise SystemExit(main())
