"""Execution-environment record written into every generation log.

Each condition's log records machine type, operating system, llama.cpp version and build,
library versions and decoding parameters, so precision effects can be separated from
environment noise. Called at run start and at every resume.
"""
from __future__ import annotations

import ctypes
import os
import platform
import subprocess
import sys


def cpu_name() -> str | None:
    try:
        if platform.system() == "Windows":
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        return platform.processor() or None
    return platform.processor() or None


def total_ram_gb() -> float | None:
    try:
        if platform.system() == "Windows":
            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MemoryStatusEx()
            st.dwLength = ctypes.sizeof(MemoryStatusEx)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return round(st.ullTotalPhys / 1e9, 1)
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) * 1024 / 1e9, 1)
    except Exception:
        return None
    return None


def gpu_info() -> dict | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode == 0 and out.stdout.strip():
            name, mem, drv = [x.strip() for x in out.stdout.strip().splitlines()[0].split(",")]
            return {"name": name, "memory_total": mem, "driver": drv}
    except Exception:
        return None
    return None


def environment_record(site: str) -> dict:
    import llama_cpp
    import llama_cpp.llama_cpp as C
    import numpy
    import yaml

    try:
        sysinfo = C.llama_print_system_info().decode(errors="replace").strip()
    except Exception:
        sysinfo = None
    rec = {
        "site": site,
        "hostname": platform.node(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "ram_gb": total_ram_gb(),
        "gpu": gpu_info(),
        "python": sys.version.split()[0],
        "llama_cpp_python": llama_cpp.__version__,
        "llama_cpp_system_info": sysinfo,
        "numpy": numpy.__version__,
        "pyyaml": yaml.__version__,
        "in_colab": "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ,
    }
    return rec
