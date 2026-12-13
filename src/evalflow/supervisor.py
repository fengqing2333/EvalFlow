"""Heartbeat independent of the job lease. Never signal an existing lock owner."""

import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

from filelock import FileLock, Timeout

from .core import load, save


def held(path):
    try:
        with FileLock(path, timeout=0):
            return False
    except Timeout:
        return True


@contextmanager
def heartbeat(out):
    out.mkdir(parents=True, exist_ok=True)
    state = dict(pid=os.getpid(), started=time.time(), phase="idle")
    stop = threading.Event()

    def beat():
        while True:
            try:
                save(out / "heartbeat.json", dict(state, time=time.time()))
            except OSError:
                pass
            if stop.wait(2):
                return

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        stop.set()
        thread.join()


def launch(out):
    with (out / "worker.log").open("ab") as log:
        return subprocess.Popen(
            [sys.executable, "-c", "from evalflow.jobs import work; work()"],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=os.name != "nt",
            creationflags=(
                subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
            )
            if os.name == "nt"
            else 0,
        )


class Monitor:
    def __init__(self, out, gpu):
        self.out, self.gpu = out, gpu
        out.mkdir(parents=True, exist_ok=True)
        self.attempts = 0
        self.next_try = 0
        self.child = None
        self.online_since = None

    def status(self):
        try:
            info = load(self.out / "heartbeat.json")
        except (OSError, ValueError):
            info = {}
        locked = held(self.out.parent / "worker.lock")
        online = locked and time.time() - info.get("time", 0) < 12
        phase = (
            info.get("phase")
            if online
            else "unresponsive"
            if locked
            else "offline"
            if self.attempts >= 4 and time.time() >= self.next_try
            else "recovering"
        )
        return dict(
            api=True,
            online=online,
            worker_locked=locked,
            phase=phase,
            pid=info.get("pid") if online else None,
            heartbeat=info.get("time"),
            gpu_busy=held(self.gpu),
            attempts=self.attempts,
            retry_at=self.next_try,
        )

    def tick(self):
        now = time.time()
        with FileLock(self.out / "launch.lock", timeout=0):
            s = self.status()
            if s["online"]:
                self.online_since = self.online_since or now
                if now - self.online_since > 30:
                    self.attempts = 0
                    self.next_try = 0
                return
            self.online_since = None
            if s["worker_locked"] or now < self.next_try or self.attempts >= 4:
                return
            if self.child is not None and self.child.poll() is None:
                return
            self.next_try = now + (3, 6, 12, 24)[self.attempts]
            self.attempts += 1
            self.child = launch(self.out)

    def run(self, stop):
        while not stop.is_set():
            try:
                self.tick()
            except (Timeout, OSError):
                pass
            stop.wait(2)
