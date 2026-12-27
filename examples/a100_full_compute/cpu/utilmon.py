"""Per-NUMA-domain CPU utilization sampler (>=1 Hz) from /proc/stat.

The monitor runs in a daemon thread inside the orchestrator process. It
samples /proc/stat at a fixed period and, for every NUMA domain, computes
the fraction of wall time that the domain's CPUs spent in non-idle states
(user+nice+system+irq+softirq+steal). The result is a time series that the
analysis step turns into the per-domain utilization and the wasted-compute
ledger.

Only standard-library and sysfs access is used, so it works on the remote
node without extra dependencies.
"""

import json
import threading
import time
from pathlib import Path


def domain_cpulist():
    """Map NUMA domain id -> list of cpu ids, read from sysfs.

    Returns an empty dict when sysfs is unavailable (e.g. some containers),
    in which case the monitor falls back to a single pseudo-domain covering
    every online CPU.
    """
    out = {}
    base = Path("/sys/devices/system/node")
    try:
        entries = sorted(base.glob("node*"))
    except OSError:
        entries = []
    for d in entries:
        # sysfs names the directories "node0", "node1", ...
        if not d.name.startswith("node"):
            continue
        num = d.name[4:]
        if not num.isdigit():
            continue
        try:
            spec = (d / "cpulist").read_text().strip()
        except OSError:
            continue
        cpus = []
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-")
                cpus.extend(range(int(lo), int(hi) + 1))
            else:
                cpus.append(int(part))
        if cpus:
            out[int(num)] = cpus
    if not out:
        try:
            ncpu = len(os_sched_cpus())
            out[0] = list(range(ncpu))
        except Exception:
            out[0] = []
    return out


def os_sched_cpus():
    import os

    return os.sched_getaffinity(0)


def read_stat():
    """Return {cpu_id: (user, nice, system, idle, iowait, irq, softirq, steal)}."""
    out = {}
    try:
        text = Path("/proc/stat").read_text()
    except OSError:
        return out
    for line in text.splitlines():
        if not line.startswith("cpu"):
            continue
        parts = line.split()
        cid = parts[0][3:]
        if not cid.isdigit():
            continue
        try:
            vals = tuple(int(v) for v in parts[1:9])
        except ValueError:
            continue
        out[int(cid)] = vals
    return out


class UtilMonitor:
    """Background sampler writing a per-domain utilization time series.

    Parameters
    ----------
    out_path: where to write the JSON time series on stop().
    hz: sampling frequency (default 2 Hz, above the required 1 Hz).
    domains: optional explicit {domain: [cpu ids]}; auto-detected if None.
    """

    def __init__(self, out_path, hz=2.0, domains=None):
        self.out_path = Path(out_path)
        self.period = 1.0 / max(hz, 0.1)
        self.domains = domains if domains is not None else domain_cpulist()
        self._stop = False
        self._rows = []
        self._t0 = None
        self._prev = None
        self._thread = None

    def start(self):
        self._t0 = time.time()
        self._prev = read_stat()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def _interval_busy(self, a, b):
        """Busy fraction for one cpu between two /proc/stat rows."""
        ta = sum(a)
        tb = sum(b)
        if tb <= ta:
            return 0.0
        idle_a = a[3] + a[4]
        idle_b = b[3] + b[4]
        return ((tb - ta) - (idle_b - idle_a)) / (tb - ta)

    def _loop(self):
        while not self._stop:
            time.sleep(self.period)
            if self._stop:
                break
            stat = read_stat()
            if not stat:
                continue
            row = {"t": round(time.time() - self._t0, 3)}
            for dom, cpus in self.domains.items():
                busy = 0.0
                total = 0.0
                for c in cpus:
                    a = self._prev.get(c)
                    b = stat.get(c)
                    if a is None or b is None:
                        continue
                    ta = sum(a)
                    tb = sum(b)
                    if tb <= ta:
                        continue
                    idle_a = a[3] + a[4]
                    idle_b = b[3] + b[4]
                    busy += (tb - ta) - (idle_b - idle_a)
                    total += tb - ta
                row[dom] = round((busy / total) if total > 0 else 0.0, 4)
            self._rows.append(row)
            self._prev = stat

    def stop(self):
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=5)
        payload = {
            "hz": round(1.0 / self.period, 3),
            "domains": {str(k): v for k, v in self.domains.items()},
            "n_samples": len(self._rows),
            "series": self._rows,
        }
        try:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            self.out_path.write_text(json.dumps(payload))
        except OSError:
            pass
        return self._rows

    def summary(self):
        """Per-domain mean/min utilization over the recorded series."""
        if not self._rows:
            return {}
        out = {}
        for dom in self.domains:
            key = dom
            vals = [r.get(key, 0.0) for r in self._rows]
            if not vals:
                continue
            out[str(dom)] = {
                "mean": round(sum(vals) / len(vals), 4),
                "min": round(min(vals), 4),
                "max": round(max(vals), 4),
            }
        return out
