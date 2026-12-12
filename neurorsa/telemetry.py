import csv
import re
import subprocess
import sys


def pci_location(pci_bus_id: str) -> tuple[int, int, int] | None:
    match = re.fullmatch(r"(?:[0-9a-f]+:)?([0-9a-f]{2}):([0-9a-f]{2})\.([0-7])", pci_bus_id, re.IGNORECASE)
    if match:
        bus, device, function = (int(value, 16) for value in match.groups())
        return bus, device, function
    return None


def task_manager_gpu_order() -> dict[tuple[int, int, int], int]:
    """Number physical WDDM adapters by PCI location, as Windows Task Manager does."""
    if sys.platform != "win32":
        return {}

    import ctypes
    from ctypes import wintypes

    class AdapterInfo(ctypes.Structure):
        _fields_ = [("handle", wintypes.UINT), ("luid", wintypes.DWORD * 2), ("source_count", wintypes.ULONG),
                    ("precise_regions_preferred", wintypes.BOOL)]

    class EnumAdapters(ctypes.Structure):
        _fields_ = [("count", wintypes.ULONG), ("adapters", ctypes.POINTER(AdapterInfo))]

    class AdapterQuery(ctypes.Structure):
        _fields_ = [("handle", wintypes.UINT), ("kind", ctypes.c_int), ("output", ctypes.c_void_p),
                    ("size", wintypes.UINT)]

    try:
        graphics = ctypes.WinDLL("gdi32")
        enumerate_adapters = graphics.D3DKMTEnumAdapters2
        query_adapter = graphics.D3DKMTQueryAdapterInfo
        close_adapter = graphics.D3DKMTCloseAdapter
    except (OSError, AttributeError):
        return {}
    enumerate_adapters.argtypes = [ctypes.POINTER(EnumAdapters)]
    query_adapter.argtypes = [ctypes.POINTER(AdapterQuery)]
    close_adapter.argtypes = [ctypes.POINTER(wintypes.UINT)]

    def query(handle, kind, output):
        record = AdapterQuery(handle, kind, ctypes.addressof(output), ctypes.sizeof(output))
        return query_adapter(ctypes.byref(record)) == 0

    request = EnumAdapters()
    if enumerate_adapters(ctypes.byref(request)) or not request.count:
        return {}
    adapters = (AdapterInfo * request.count)()
    request.adapters = adapters
    if enumerate_adapters(ctypes.byref(request)):
        return {}

    # KMTQUERYADAPTERINFOTYPE, D3DKMT_ADAPTERTYPE and QAI_DRIVERVERSION values.
    address_query, driver_version_query, adapter_type_query = 6, 13, 15
    software_or_indirect = (1 << 2) | (1 << 6)
    wddm_2_0 = 2000
    locations = []
    try:
        for adapter in adapters[:request.count]:
            flags, version = wintypes.UINT(), wintypes.UINT()
            if not query(adapter.handle, adapter_type_query, flags):
                return {}
            if flags.value & software_or_indirect:
                continue
            if not query(adapter.handle, driver_version_query, version):
                return {}
            if version.value < wddm_2_0:
                continue
            address = (wintypes.UINT * 3)()
            if not query(adapter.handle, address_query, address):
                return {}
            bus, device, function = address
            if bus > 255 or device > 31 or function > 7:
                return {}
            locations.append((bus, device, function))
    finally:
        for adapter in adapters[:request.count]:
            close_adapter(ctypes.byref(wintypes.UINT(adapter.handle)))
    if len(set(locations)) != len(locations):
        return {}
    return {address: index for index, address in enumerate(sorted(locations))}


def gpu_telemetry() -> list[dict]:
    fields = "index,uuid,name,pci.bus_id,memory.total,memory.used,temperature.gpu,utilization.gpu"
    try:
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, errors="replace", timeout=2, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return []
    readings = []
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(row) != 8 or not row[0].isdigit():
            continue
        index, uuid, name, pci_bus_id, *raw = row
        readings.append({
            "index": int(index), "gpu_id": uuid, "name": name, "pci_bus_id": pci_bus_id,
            **{key: int(value) if value.isdigit() else None for key, value in zip(
                ("vram_total_mib", "vram_used_mib", "temperature_c", "utilization_percent"), raw
            )},
        })
    return readings


def peak_ram_mib() -> float | None:
    if sys.platform != "win32":
        import resource

        units = 1024**2 if sys.platform == "darwin" else 1024
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units

    import ctypes
    from ctypes import wintypes

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("page_faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
            )
        ]

    get_current_process = ctypes.WinDLL("kernel32").GetCurrentProcess
    get_current_process.restype = wintypes.HANDLE
    get_memory_info = ctypes.WinDLL("psapi").GetProcessMemoryInfo
    get_memory_info.argtypes = (wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD)
    get_memory_info.restype = wintypes.BOOL
    counters = ProcessMemoryCounters()
    counters.size = ctypes.sizeof(counters)
    if not get_memory_info(get_current_process(), ctypes.byref(counters), counters.size):
        return None
    return counters.peak_working_set / 1024**2
