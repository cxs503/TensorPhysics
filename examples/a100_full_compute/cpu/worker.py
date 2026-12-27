"""Work-conserving NUMA worker: FEM solve (FP64), training (BF16), eval (FP32).

Each worker is a separate process bound to one NUMA domain (numactl) with
OMP_NUM_THREADS set by the launcher. It connects to the orchestrator over a
Unix socket, then loops: receive a task, execute it, report the result.

A worker is *generic*: it can execute any task type. The orchestrator uses
group affinity as a soft preference and falls back to any idle worker, which
is what makes the schedule work-conserving (an idle domain never sits while
useful work is queued).

Shared state (created by the orchestrator, attached here):
  params_shm  (capacity, 5)  float64   case parameters
  fields_shm  (capacity, nd) float64    displacement fields (FEM output)
  wa/wb_shm   (total,)       float32    double-buffered operator weights
  ver_shm     (1,)           int64      weight version (double-buffer index)
  active_shm  (1,)           int64      number of active cases

Online-training semantics are preserved: a FEM solve reads the latest
published weights (selected by version parity) and uses them as a warm-start
guess; a training task publishes updated weights to the other buffer and
increments the version. Training is serialized to a single anchor worker so
the AdamW state stays consistent.
"""

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np
import torch


def attach_shm(name, shape, dtype):
    from multiprocessing.shared_memory import SharedMemory

    shm = SharedMemory(name=name)
    arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    return shm, arr


def weight_layout(model):
    keys = list(model.state_dict().keys())
    shapes = [model.state_dict()[k].shape for k in keys]
    offsets = []
    total = 0
    for s in shapes:
        offsets.append(total)
        total += int(np.prod(s))
    return keys, shapes, offsets, total


def read_weights(weights, keys, shapes, offsets):
    state = {}
    for j, k in enumerate(keys):
        off = offsets[j]
        size = int(np.prod(shapes[j]))
        state[k] = torch.from_numpy(weights[off : off + size].copy()).reshape(shapes[j])
    return state


def write_weights(weights, model, keys, shapes, offsets):
    with torch.no_grad():
        sd = model.state_dict()
        for j, k in enumerate(keys):
            off = offsets[j]
            size = int(np.prod(shapes[j]))
            weights[off : off + size] = sd[k].numpy().reshape(size)


class Worker:
    def __init__(self, args):
        self.args = args
        demo_dir = Path(args.demo_dir)
        sys.path.insert(0, str(demo_dir))
        import run as demo

        self.demo = demo
        self.device = torch.device("cpu")
        self.mesh = demo.Elasticity(args.fem, args.n, self.device)
        self.model = demo.Operator(args.width).eval()
        self.keys, self.shapes, self.offsets, self.total = weight_layout(self.model)
        self.xyz = self.mesh.nodes.float()

        self.params_shm, self.params = attach_shm(
            args.params_shm, (args.capacity, 5), np.float64
        )
        self.fields_shm, self.fields = attach_shm(
            args.fields_shm, (args.capacity, self.mesh.nd), np.float64
        )
        self.wa_shm, self.wa = attach_shm(args.weights_a_shm, (args.weight_total,), np.float32)
        self.wb_shm, self.wb = attach_shm(args.weights_b_shm, (args.weight_total,), np.float32)
        self.ver_shm, self.ver = attach_shm(args.version_shm, (1,), np.int64)
        self.active_shm, self.active = attach_shm(args.active_shm, (1,), np.int64)

        # Training anchor holds a live optimizer; other workers keep the model
        # in eval mode and only read published weights.
        self.is_train_anchor = args.role == "train" and args.worker_id == args.train_anchor
        if self.is_train_anchor:
            self.model.train()
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.003)

    def _latest_state(self):
        v = int(self.ver[0])
        wbuf = self.wa if v % 2 == 0 else self.wb
        return read_weights(wbuf, self.keys, self.shapes, self.offsets)

    # ---- task executors -------------------------------------------------

    def do_solve(self, payload):
        i = int(payload["case"])
        p = torch.from_numpy(self.params[i : i + 1].copy())
        guess = None
        if self.args.warm:
            self.model.eval()
            self.model.load_state_dict(self._latest_state())
            with torch.no_grad():
                pred = self.model(p.float(), self.xyz)
                guess = (0.01 * pred).double().reshape(-1)[0]
        u, it, rel = self.mesh.solve(p[0], guess)
        self.fields[i] = u.numpy()
        return {"residual": float(rel), "iterations": int(it)}

    def do_train(self, payload):
        g = int(payload["group"])
        lo = g * self.args.group_size
        hi = lo + self.args.group_size
        p = torch.from_numpy(self.params[lo:hi].copy())
        u = torch.from_numpy(self.fields[lo:hi].copy()).reshape(hi - lo, -1)
        # Continue from the latest published weights (online semantics).
        self.model.load_state_dict(self._latest_state())
        scale = 0.01
        last = None
        for _ in range(self.args.steps):
            self.opt.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=self.args.amp):
                pred = self.model(p.float(), self.xyz)
            loss = (pred.float() - u.reshape_as(pred).float() / scale).square().mean()
            loss.backward()
            self.opt.step()
            last = float(loss.detach())
        # Publish to the other buffer and bump the version.
        v = int(self.ver[0])
        wbuf = self.wb if v % 2 == 0 else self.wa
        write_weights(wbuf, self.model, self.keys, self.shapes, self.offsets)
        self.ver[0] = v + 1
        return {"loss": last, "version": int(self.ver[0])}

    def do_eval(self, payload):
        # One holdout case per eval task (the orchestrator splits the blind
        # test into per-case tasks so the cold+warm solves run in parallel).
        self.model.eval()
        self.model.load_state_dict(self._latest_state())
        i = int(payload.get("case", 0))
        p = self.demo.cases(1, self.args.holdout_seed + i, self.device)[0]
        ref = self.mesh.solve(p)
        truth = ref[0]
        with torch.no_grad():
            pred = (
                0.01
                * self.model(p[None].float(), self.xyz)
                .double()
                .reshape(1, -1)
            )[0]
        err = float((pred - truth).norm() / truth.norm())
        warm = self.mesh.solve(p, pred)
        corrected = float((warm[0] - truth).norm() / truth.norm())
        return {
            "holdout_relative_l2": [err],
            "holdout_corrected_error": [corrected],
            "holdout_cold_iterations": [ref[1]],
            "holdout_warm_iterations": [warm[1]],
        }

    def do_regen(self, payload):
        count = int(payload["count"])
        seed = int(payload["seed"])
        base = int(self.active[0])
        new = self.demo.cases(count, seed, self.device)
        self.params[base : base + count] = new.numpy()
        self.active[0] = base + count
        return {"first": base, "count": count, "active": int(self.active[0])}

    def execute(self, task):
        t = task["type"]
        payload = task.get("payload", {})
        t0 = time.perf_counter()
        if t == "solve":
            info = self.do_solve(payload)
        elif t == "train":
            info = self.do_train(payload)
        elif t == "eval":
            info = self.do_eval(payload)
        elif t == "regen":
            info = self.do_regen(payload)
        else:
            raise ValueError("unknown task type " + str(t))
        info["type"] = t
        info["ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return info

    # ---- socket loop ----------------------------------------------------

    def run(self):
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.connect(self.args.sock)
        f = sock.makefile("rwb")
        f.write(json.dumps({"op": "hello", "id": self.args.worker_id,
                            "group": self.args.group}).encode() + b"\n")
        f.flush()
        try:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                if msg.get("op") == "bye":
                    break
                if msg.get("op") == "task":
                    print("TASK id=%d group=%s type=%s tid=%s" % (
                        self.args.worker_id, self.args.group, msg["type"],
                        msg["tid"]), flush=True)
                    info = self.execute(msg)
                    print("DONE id=%d tid=%s ms=%.1f" % (
                        self.args.worker_id, msg["tid"], info.get("ms", -1)), flush=True)
                    f.write(json.dumps({"op": "done", "tid": msg["tid"],
                                        "id": self.args.worker_id, "info": info}).encode() + b"\n")
                    f.flush()
        finally:
            f.close()
            sock.close()
            for s in (self.params_shm, self.fields_shm, self.wa_shm,
                      self.wb_shm, self.ver_shm, self.active_shm):
                s.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--role", required=True, choices=["fem", "train", "eval"])
    p.add_argument("--worker-id", type=int, required=True)
    p.add_argument("--group", default="fem")
    p.add_argument("--train-anchor", type=int, default=0)
    p.add_argument("--demo-dir", type=Path, required=True)
    p.add_argument("--fem", type=Path, required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--capacity", type=int, required=True)
    p.add_argument("--group-size", type=int, required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--holdout", type=int, default=2)
    p.add_argument("--holdout-seed", type=int, default=999999)
    p.add_argument("--warm", action="store_true")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--params-shm", required=True)
    p.add_argument("--fields-shm", required=True)
    p.add_argument("--weights-a-shm", required=True)
    p.add_argument("--weights-b-shm", required=True)
    p.add_argument("--version-shm", required=True)
    p.add_argument("--active-shm", required=True)
    p.add_argument("--weight-total", type=int, required=True)
    p.add_argument("--sock", required=True)
    args = p.parse_args()
    Worker(args).run()


if __name__ == "__main__":
    main()
