#!/usr/bin/env python3
"""Read macOS process physical footprint using the SDK rusage_info_v4 ABI."""

import ctypes
import json
import sys
import time
from pathlib import Path

FIELDS = [
    "user_time",
    "system_time",
    "pkg_idle_wkups",
    "interrupt_wkups",
    "pageins",
    "wired_size",
    "resident_size",
    "phys_footprint",
    "proc_start_abstime",
    "proc_exit_abstime",
    "child_user_time",
    "child_system_time",
    "child_pkg_idle_wkups",
    "child_interrupt_wkups",
    "child_pageins",
    "child_elapsed_abstime",
    "diskio_bytesread",
    "diskio_byteswritten",
    "cpu_time_qos_default",
    "cpu_time_qos_maintenance",
    "cpu_time_qos_background",
    "cpu_time_qos_utility",
    "cpu_time_qos_legacy",
    "cpu_time_qos_user_initiated",
    "cpu_time_qos_user_interactive",
    "billed_system_time",
    "serviced_system_time",
    "logical_writes",
    "lifetime_max_phys_footprint",
    "instructions",
    "cycles",
    "billed_energy",
    "serviced_energy",
    "interval_max_phys_footprint",
    "runnable_time",
]


class Usage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in FIELDS]


lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
pid = int(sys.argv[1])
path = Path(sys.argv[2])
rows = []
while True:
    u = Usage()
    if lib.proc_pid_rusage(pid, 4, ctypes.byref(u)):
        print("sampling stopped", ctypes.get_errno(), flush=True)
        break
    row = {
        n: getattr(u, n)
        for n in (
            "resident_size",
            "phys_footprint",
            "lifetime_max_phys_footprint",
            "pageins",
        )
    }
    row["time"] = time.time()
    rows.append(row)
    path.write_text(json.dumps(rows, indent=2))
    print(json.dumps(row), flush=True)
    time.sleep(5)
