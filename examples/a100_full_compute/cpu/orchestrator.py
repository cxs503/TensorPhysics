"""Work-conserving NUMA orchestrator for the CPU full-compute demo.

Replaces the fixed three-role pipeline with a global useful-work queue and a
domain-group scheduler. Tasks are: pending FEM cases (FP64), training batches
(BF16), blind-test evaluation (FP32) and regenerated cases. Workers are
generic processes bound to NUMA domains; the scheduler uses group affinity as
a soft preference and always gives any idle worker the next available task,
which is what makes the schedule work-conserving (no domain idles while useful
work is queued). Training is serialized to a single anchor worker so the
AdamW state stays consistent; the other training-group domains still do
useful work via the work-conserving fallback.

The scheduler also samples per-domain CPU utilization (>=1 Hz) and writes the
wasted-compute ledger.
"""

import argparse
import json
import os
import select
import socket
import shutil
import subprocess
import sys
import time
from collections import deque
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import torch

from utilmon import UtilMonitor


def create_shm(name, shape, dtype):
    shm = SharedMemory(create=True, size=int(np.prod(shape)) * np.dtype(dtype).itemsize)
    arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    return shm, arr


def parse_layout(spec, n_domains):
    """Parse 'fem=10,train=3,eval=3' or 'fem=5x2,train=3,eval=3'.

    Returns a list of worker specs: (worker_id, role, group, [domains], n_threads).
    'auto' maps to fem=10,train=3,eval=3 (16 domains).
    """
    if spec in (None, "auto"):
        spec = "fem=10,train=3,eval=3"
    workers = []
    dom = 0
    wid = 0
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        role, _, qty = part.partition("=")
        if not qty:
            raise ValueError("bad layout term " + part)
        span = 1
        if "x" in qty:
            qty, _, sp = qty.partition("x")
            span = int(sp)
        count = int(qty)
        for _ in range(count):
            domains = list(range(dom, dom + span))
            if domains and domains[-1] >= n_domains:
                raise ValueError("layout exceeds available NUMA domains")
            workers.append((wid, role, role, domains, 37 * span))
            dom += span
            wid += 1
    return workers


class Scheduler:
    def __init__(self, args, out_dir, workers):
        self.args = args
        self.out_dir = Path(out_dir)
        self.workers = workers  # list of (wid, role, group, domains, nthreads)
        self.demo_dir = Path(__file__).parent.parent
        sys.path.insert(0, str(self.demo_dir))
        import run as demo

        self.demo = demo
        self.device = torch.device("cpu")
        # Keep the orchestrator single-threaded: it only does lightweight torch
        # work (case generation, initial weights) and then forks workers.
        torch.set_num_threads(1)

        # Shared memory
        cap = args.capacity
        self.params_shm, self.params = create_shm("wc_params", (cap, 5), np.float64)
        # nd for a structured hex mesh is 3*(n+1)^3. Do NOT build the mesh here:
        # the heavy torch sparse assembly spawns threads, and forking workers
        # after that crashes (fork-after-threads). Workers build their own mesh.
        self.nd = 3 * (args.n + 1) ** 3
        self.fields_shm, self.fields = create_shm("wc_fields", (cap, self.nd), np.float64)
        model = demo.Operator(args.width)
        keys = list(model.state_dict().keys())
        total = sum(int(np.prod(model.state_dict()[k].shape)) for k in keys)
        self.wa_shm, self.wa = create_shm("wc_wa", (total,), np.float32)
        self.wb_shm, self.wb = create_shm("wc_wb", (total,), np.float32)
        self.ver_shm, self.ver = create_shm("wc_ver", (1,), np.int64)
        self.active_shm, self.active = create_shm("wc_active", (1,), np.int64)
        self.weight_total = total
        with torch.no_grad():
            sd = model.state_dict()
            off = 0
            for k in keys:
                size = int(np.prod(sd[k].shape))
                self.wa[off : off + size] = sd[k].numpy().reshape(size)
                off += size
        self.ver[0] = 0

        # Initial cases
        n0 = args.cases
        self.params[:n0] = self.demo.cases(n0, args.seed, self.device).numpy()
        self.active[0] = n0

        # Task graph
        self.task_by_id = {}
        self.available = deque()
        self.blocked = {}
        self.done = {}
        self.train_anchor = None
        for w in workers:
            if w[2] == "train" and self.train_anchor is None:
                self.train_anchor = w[0]
        self._build_initial_tasks(n0)

        # Worker runtime state
        self.wstate = {
            w[0]: {"busy": False, "group": w[2], "sock": None, "file": None,
                   "proc": None, "tid": None}
            for w in workers
        }
        self.train_in_flight = False
        self.regen_count = 0
        self.t_start = None

    def _add_task(self, task, deps=()):
        self.task_by_id[task["tid"]] = task
        if deps:
            self.blocked[task["tid"]] = set(deps)
        else:
            self.available.append(task)

    def _build_initial_tasks(self, n0):
        group = self.args.group
        n_groups = n0 // group
        for i in range(n0):
            self._add_task({"tid": "solve_%d" % i, "type": "solve",
                            "payload": {"case": i}, "pref": "fem"})
        for g in range(n_groups):
            deps = ["solve_%d" % i for i in range(g * group, (g + 1) * group)]
            self._add_task({"tid": "train_%d" % g, "type": "train",
                            "payload": {"group": g}, "pref": "train"}, deps)
        if not self.args.soak_seconds:
            deps = ["train_%d" % g for g in range(n_groups)]
            # Blind-test eval: one task per holdout case so the cold+warm
            # solves run in parallel across workers (the single-worker eval
            # was the idle bottleneck in the first phase-1 run).
            for i in range(self.args.holdout):
                self._add_task({"tid": "eval_%d" % i, "type": "eval",
                                "payload": {"case": i}, "pref": "eval"}, deps)

    # ---- worker lifecycle ----------------------------------------------

    def spawn_workers(self):
        # AF_UNIX socket paths are limited to ~108 bytes; the results dir can
        # be deep inside a job tree, so put the sockets in a short temp dir.
        import tempfile
        sockdir = Path(tempfile.mkdtemp(prefix="wc_socks_"))
        self.sockdir = sockdir
        self.listeners = {}
        for wid, role, group, domains, nthreads in self.workers:
            path = str(sockdir / ("w%d.sock" % wid))
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
            ls = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            ls.bind(path)
            ls.listen(1)
            ls.setblocking(False)
            self.listeners[wid] = ls
        cmd_base = [
            sys.executable, "-u",
            str(Path(__file__).parent / "worker.py"),
            "--demo-dir", str(self.demo_dir),
            "--fem", str(self.args.fem),
            "--n", str(self.args.n),
            "--capacity", str(self.args.capacity),
            "--group-size", str(self.args.group),
            "--width", str(self.args.width),
            "--steps", str(self.args.steps),
            "--seed", str(self.args.seed),
            "--holdout", str(self.args.holdout),
            "--params-shm", self.params_shm.name,
            "--fields-shm", self.fields_shm.name,
            "--weights-a-shm", self.wa_shm.name,
            "--weights-b-shm", self.wb_shm.name,
            "--version-shm", self.ver_shm.name,
            "--active-shm", self.active_shm.name,
            "--weight-total", str(self.weight_total),
        ]
        if self.args.warm:
            cmd_base.append("--warm")
        if self.args.amp:
            cmd_base.append("--amp")
        logdir = self.out_dir / "worker_logs"
        logdir.mkdir(parents=True, exist_ok=True)
        have_numactl = shutil.which("numactl") is not None
        for wid, role, group, domains, nthreads in self.workers:
            doms = ",".join(str(d) for d in domains) if domains else "0"
            prefix = (
                ["numactl", "--cpunodebind=%s" % doms, "--membind=%s" % doms]
                if have_numactl
                else []
            )
            cmd = (
                prefix + ["env", "OMP_NUM_THREADS=%d" % nthreads]
                + cmd_base
                + ["--role", role, "--worker-id", str(wid), "--group", group,
                   "--train-anchor", str(self.train_anchor),
                   "--sock", str(sockdir / ("w%d.sock" % wid))]
            )
            log = open(logdir / ("w%d.log.txt" % wid), "w")
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            self.wstate[wid]["proc"] = proc
            self.wstate[wid]["log"] = log

    def _accept(self):
        for wid, ls in self.listeners.items():
            try:
                conn, _ = ls.accept()
            except BlockingIOError:
                continue
            except OSError:
                continue
            conn.setblocking(True)
            f = conn.makefile("rwb")
            line = f.readline()
            if line:
                msg = json.loads(line)
                if msg.get("op") == "hello" and msg.get("id") == wid:
                    self.wstate[wid]["sock"] = conn
                    self.wstate[wid]["file"] = f
                    return
            conn.close()

    def _send_task(self, wid, task):
        st = self.wstate[wid]
        st["file"].write(json.dumps({"op": "task", "tid": task["tid"],
                                     "type": task["type"],
                                     "payload": task.get("payload", {})}).encode() + b"\n")
        st["file"].flush()
        st["busy"] = True
        st["tid"] = task["tid"]
        if task["type"] == "train":
            self.train_in_flight = True

    def _send_bye(self, wid):
        st = self.wstate[wid]
        if st["file"] is not None:
            try:
                st["file"].write(b'{"op":"bye"}\n')
                st["file"].flush()
            except OSError:
                pass

    # ---- scheduling -----------------------------------------------------

    def _pick_task(self, wid):
        group = self.wstate[wid]["group"]
        # Preferred-group pass
        for task in self.available:
            if task["type"] == "train":
                if wid == self.train_anchor and not self.train_in_flight:
                    return task
            elif task["pref"] == group:
                return task
        # Work-conserving fallback: any non-train task
        for task in self.available:
            if task["type"] != "train":
                return task
        # Last resort: train for the anchor even off-group
        if wid == self.train_anchor and not self.train_in_flight:
            for task in self.available:
                if task["type"] == "train":
                    return task
        return None

    def _on_done(self, wid, msg):
        tid = msg["tid"]
        task = self.task_by_id.get(tid)
        self.done[tid] = msg.get("info", {})
        self.wstate[wid]["busy"] = False
        self.wstate[wid]["tid"] = None
        if task is not None and task["type"] == "train":
            self.train_in_flight = False
        # Unblock dependents
        for btid, deps in list(self.blocked.items()):
            if tid in deps:
                deps.discard(tid)
                if not deps:
                    del self.blocked[btid]
                    self.available.append(self.task_by_id[btid])
        # Regen to keep the queue full in soak mode
        if self.args.soak_seconds and task is not None and task["type"] == "solve":
            self._maybe_regen()

    def _maybe_regen(self):
        if getattr(self, "_stop_regen", False):
            return
        pending_solve = sum(
            1 for t in list(self.available) + [self.task_by_id[self.wstate[w]["tid"]]
            for w in self.wstate if self.wstate[w]["tid"]]
            if t["type"] == "solve"
        )
        if pending_solve < self.args.regen_threshold:
            base = int(self.active[0])
            count = self.args.group
            seed = self.args.seed + 100000 + self.regen_count * 7919
            self.regen_count += 1
            tid = "regen_%d" % self.regen_count
            self._add_task({"tid": tid, "type": "regen",
                            "payload": {"count": count, "seed": seed}, "pref": "fem"})
            # The new group's train task is blocked on the new solves.
            g = base // self.args.group
            deps = ["solve_%d" % i for i in range(base, base + count)]
            for i in range(base, base + count):
                self._add_task({"tid": "solve_%d" % i, "type": "solve",
                                "payload": {"case": i}, "pref": "fem"})
            self._add_task({"tid": "train_%d" % g, "type": "train",
                            "payload": {"group": g}, "pref": "train"}, deps)

    def _issue_final_eval(self):
        # In soak mode, evaluate on the latest weights once the soak ends.
        # One task per holdout case (parallel blind test).
        deps = [tid for tid, t in self.task_by_id.items() if t["type"] == "train"]
        for i in range(self.args.holdout):
            self._add_task({"tid": "eval_final_%d" % i, "type": "eval",
                            "payload": {"case": i}, "pref": "eval"}, deps)

    def run(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        mon = UtilMonitor(self.out_dir / "util.json", hz=self.args.util_hz)
        self.spawn_workers()
        mon.start()
        self.t_start = time.perf_counter()
        result = None
        try:
            self._loop()
            # Write results BEFORE any cleanup so a shutdown crash cannot lose
            # the measurement.
            result = self._collect(mon)
        finally:
            try:
                mon.stop()
            except Exception:
                pass
            for wid in self.wstate:
                try:
                    self._send_bye(wid)
                except Exception:
                    pass
            for wid, st in self.wstate.items():
                if st["proc"] is not None:
                    try:
                        st["proc"].wait(timeout=30)
                    except Exception:
                        try:
                            st["proc"].kill()
                        except Exception:
                            pass
                if st.get("log") is not None:
                    try:
                        st["log"].close()
                    except Exception:
                        pass
            for shm in (self.params_shm, self.fields_shm, self.wa_shm,
                        self.wb_shm, self.ver_shm, self.active_shm):
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except Exception:
                    pass
        return result

    def _loop(self):
        args = self.args
        while True:
            # Accept new worker connections
            self._accept()
            # Assign tasks to idle workers
            for wid in sorted(self.wstate):
                st = self.wstate[wid]
                if st["busy"] or st["sock"] is None:
                    continue
                if args.serial and any(
                    x["busy"] for x in self.wstate.values()
                ):
                    continue
                task = self._pick_task(wid)
                if task is not None:
                    self.available.remove(task)
                    self._send_task(wid, task)
            # Soak termination
            if args.soak_seconds and (time.perf_counter() - self.t_start) >= args.soak_seconds:
                if not any(t["type"] == "eval" for t in self.task_by_id.values()):
                    self._issue_final_eval()
                # Let in-flight work finish, then stop issuing new solves.
                self._soak_done = True
                self._stop_regen = True
            # Done when nothing is available, nothing blocked, none busy,
            # and the blind-test eval has completed.
            if (
                not self.available
                and not self.blocked
                and not any(st["busy"] for st in self.wstate.values())
            ):
                if any(tid.startswith("eval") for tid in self.done):
                    break
                if not any(
                    t["type"] == "eval" for t in self.task_by_id.values()
                ):
                    self._issue_final_eval()
                continue
            # Read completed tasks
            deadline = time.time() + 0.2
            ready, _, _ = select.select(
                [st["sock"] for st in self.wstate.values() if st["sock"] is not None],
                [], [], max(0.0, deadline - time.time()),
            )
            for sock in ready:
                for wid, st in self.wstate.items():
                    if st["sock"] is sock:
                        line = st["file"].readline()
                        if line:
                            msg = json.loads(line)
                            if msg.get("op") == "done":
                                self._on_done(wid, msg)
            # Safety timeout
            if time.perf_counter() - self.t_start > args.hard_timeout:
                raise TimeoutError("orchestrator hard timeout")

    def _collect(self, mon):
        args = self.args
        elapsed = time.perf_counter() - self.t_start
        eval_res = None
        evals = [info for tid, info in self.done.items() if tid.startswith("eval")]
        if evals:
            # Merge the per-holdout-case eval results into one record.
            eval_res = {
                "holdout_relative_l2": sum(
                    (e.get("holdout_relative_l2", []) for e in evals), []
                ),
                "holdout_corrected_error": sum(
                    (e.get("holdout_corrected_error", []) for e in evals), []
                ),
                "holdout_cold_iterations": sum(
                    (e.get("holdout_cold_iterations", []) for e in evals), []
                ),
                "holdout_warm_iterations": sum(
                    (e.get("holdout_warm_iterations", []) for e in evals), []
                ),
                "type": "eval",
                "ms": round(sum(e.get("ms", 0) for e in evals), 3),
            }
        solves = [i for tid, i in self.done.items() if tid.startswith("solve")]
        trains = [i for tid, i in self.done.items() if tid.startswith("train")]
        result = {
            "schema": "tensor-cpu-wc/1",
            "mode": "cpu-work-conserving",
            "device": "cpu",
            "hardware": "608-core Armv9 node, 16 NUMA domains, SVE-512 + SME bf16",
            "torch": str(torch.__version__),
            "fem_pin": "a6d81d65",
            "mesh": args.n,
            "dofs": self.nd,
            "cases": int(self.active[0]),
            "seed": args.seed,
            "group": args.group,
            "width": args.width,
            "steps_per_group": args.steps,
            "layout": args.numa_layout,
            "workers": [
                {"id": w[0], "role": w[1], "group": w[2], "domains": w[3],
                 "threads": w[4]}
                for w in self.workers
            ],
            "n_solves": len(solves),
            "n_trains": len(trains),
            "n_regen": self.regen_count,
            "elapsed_s": round(elapsed, 3),
            "eval": eval_res,
            "task_ms": {
                tid: i.get("ms") for tid, i in self.done.items()
            },
            "util_summary": mon.summary(),
        }
        (self.out_dir / "result.json").write_text(json.dumps(result, indent=2))
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fem", type=Path, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--cases", type=int, required=True)
    p.add_argument("--capacity", type=int, default=None)
    p.add_argument("--group", type=int, required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--holdout", type=int, default=2)
    p.add_argument("--warm", action="store_true")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--numa-layout", default="auto")
    p.add_argument("--n-domains", type=int, default=16)
    p.add_argument("--soak-seconds", type=float, default=0)
    p.add_argument("--regen-threshold", type=int, default=16)
    p.add_argument("--util-hz", type=float, default=2.0)
    p.add_argument("--hard-timeout", type=float, default=7200)
    p.add_argument("--serial", action="store_true",
                   help="enforce concurrency=1 (waste baseline: one domain active, rest idle)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.capacity is None:
        args.capacity = args.cases + (
            int(args.soak_seconds // 60 * 64) if args.soak_seconds else 0
        )
    workers = parse_layout(args.numa_layout, args.n_domains)
    sched = Scheduler(args, args.out, workers)
    result = sched.run()
    print(json.dumps({"elapsed_s": result["elapsed_s"], "n_solves": result["n_solves"],
                      "n_trains": result["n_trains"], "n_regen": result["n_regen"]}))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
