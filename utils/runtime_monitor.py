import atexit
import csv
import os
import threading
import time
from pathlib import Path
from typing import Optional, Tuple


def _read_proc_stat() -> Optional[Tuple[int, int]]:
    try:
        with open("/proc/stat", "r") as handle:
            parts = handle.readline().split()
    except OSError:
        return None
    if not parts or parts[0] != "cpu":
        return None
    values = [int(value) for value in parts[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)
    return sum(values), idle


class CpuLoadMonitor:
    def __init__(self, output_path: str, label: str, interval: float = 30.0):
        self.output_path = Path(output_path)
        self.label = label
        self.interval = max(1.0, float(interval))
        self.cpu_count = max(1, os.cpu_count() or 1)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_stat = _read_proc_stat()

    def start(self) -> "CpuLoadMonitor":
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.output_path.exists()
        with self.output_path.open("a", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "timestamp",
                    "label",
                    "system_cpu_percent",
                    "load1_percent",
                    "load5_percent",
                    "load15_percent",
                    "process_cpu_percent",
                    "cpu_thread_limit",
                ],
            )
            if new_file:
                writer.writeheader()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        atexit.register(self.stop)
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _system_cpu_percent(self) -> Optional[float]:
        current = _read_proc_stat()
        if current is None or self._last_stat is None:
            self._last_stat = current
            return None
        total, idle = current
        prev_total, prev_idle = self._last_stat
        self._last_stat = current
        delta_total = total - prev_total
        delta_idle = idle - prev_idle
        if delta_total <= 0:
            return None
        return 100.0 * (1.0 - delta_idle / delta_total)

    def _run(self) -> None:
        last_times = os.times()
        last_wall = time.time()
        while not self._stop.wait(self.interval):
            now = time.time()
            current_times = os.times()
            process_delta = (
                current_times.user
                + current_times.system
                + current_times.children_user
                + current_times.children_system
                - last_times.user
                - last_times.system
                - last_times.children_user
                - last_times.children_system
            )
            elapsed = max(1e-6, now - last_wall)
            process_cpu_percent = 100.0 * process_delta / elapsed / self.cpu_count
            last_times = current_times
            last_wall = now

            try:
                load1, load5, load15 = os.getloadavg()
            except OSError:
                load1 = load5 = load15 = 0.0

            row = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "label": self.label,
                "system_cpu_percent": self._system_cpu_percent(),
                "load1_percent": 100.0 * load1 / self.cpu_count,
                "load5_percent": 100.0 * load5 / self.cpu_count,
                "load15_percent": 100.0 * load15 / self.cpu_count,
                "process_cpu_percent": process_cpu_percent,
                "cpu_thread_limit": os.environ.get("CPU_THREAD_LIMIT", ""),
            }
            with self.output_path.open("a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
                writer.writerow(row)


def start_cpu_load_monitor(output_dir: str, label: str) -> CpuLoadMonitor:
    interval = float(os.environ.get("CPU_MONITOR_INTERVAL", "30"))
    path = Path(output_dir) / f"cpu_load_{label}.csv"
    return CpuLoadMonitor(str(path), label=label, interval=interval).start()


def monitor_to_csv(output_path: str, label: str, interval: float) -> None:
    monitor = CpuLoadMonitor(output_path, label=label, interval=interval).start()
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        monitor.stop()
