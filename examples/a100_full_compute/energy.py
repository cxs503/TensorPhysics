"""Optional NVML board energy. Use only the CUDA device's actual UUID."""

from contextlib import contextmanager

import torch


@contextmanager
def board_energy(device):
    info = {"energy_j": None, "device_uuid": None, "energy_status": "CPU"}
    if device.type != "cuda":
        yield info
        return
    raw = getattr(torch.cuda.get_device_properties(device), "uuid", None)
    if not raw:
        info["energy_status"] = "CUDA UUID unavailable"
        yield info
        return
    uid = str(raw)
    if not uid.startswith("GPU-"):
        uid = "GPU-" + uid
    info["device_uuid"] = uid
    try:
        import pynvml as nv
    except ImportError:
        info["energy_status"] = "nvidia-ml-py unavailable"
        yield info
        return
    initialized = False
    try:
        try:
            nv.nvmlInit()
            initialized = True
            handle = nv.nvmlDeviceGetHandleByUUID(uid)
            start = nv.nvmlDeviceGetTotalEnergyConsumption(handle)
        except nv.NVMLError as err:
            info["energy_status"] = str(err)
            yield info
            return
        yield info
        try:
            delta = nv.nvmlDeviceGetTotalEnergyConsumption(handle) - start
            if delta > 0:
                info.update(energy_j=delta / 1000, energy_status="NVML whole board")
            else:
                info["energy_status"] = "counter reset or interval below resolution"
        except nv.NVMLError as err:
            info["energy_status"] = str(err)
    finally:
        if initialized:
            nv.nvmlShutdown()
