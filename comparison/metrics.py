"""Run provenance and sampled hardware use. Missing sensors stay null."""
import hashlib
import importlib.metadata
import platform
import shutil
import subprocess
import threading
from pathlib import Path


def command(*args):
    try:
        return subprocess.check_output(args, cwd=Path(__file__).parent, text=True, timeout=4,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def provenance(task, exe):
    versions = {}
    for name in ("torch", "stable-baselines3", "sb3-contrib", "numpy", "gymnasium", "godot-rl",
                 "mlagents-envs", "psutil"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    affinity = None
    try:
        import psutil
        affinity = sorted(psutil.Process().cpu_affinity())
    except (ImportError, AttributeError, OSError):
        pass
    return dict(commit=command("git", "rev-parse", "HEAD"),
                modified=bool(command("git", "status", "--porcelain")),
                task_sha256=hashlib.sha256(task.read_bytes()).hexdigest(),
                player=Path(exe).name, system=platform.platform(), cpu=platform.processor(),
                python=platform.python_version(), versions=versions, cpu_affinity=affinity)


class Monitor:
    def __init__(self):
        self.done = threading.Event()
        self.samples = []
        self.gpu = shutil.which("nvidia-smi")
        self.gpu_name = command(self.gpu, "--query-gpu=name", "--format=csv,noheader") if self.gpu else None
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        import psutil
        root = psutil.Process()
        psutil.cpu_percent()
        while not self.done.wait(1):
            rss = 0
            try:
                for proc in [root, *root.children(recursive=True)]:
                    try:
                        rss += proc.memory_info().rss
                    except psutil.Error:
                        continue
            except psutil.Error:
                continue
            cpu = psutil.cpu_percent()
            gpu = None
            if self.gpu:
                raw = command(self.gpu, "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits")
                values = [int(s) for s in (raw or "").splitlines() if s.isdigit()]
                if values:
                    gpu = max(values)
            self.samples.append((cpu, rss, gpu))

    def __enter__(self):
        try:
            import psutil
        except ImportError:
            return self
        self.memory = psutil.virtual_memory().total
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        if self.thread.ident:
            self.thread.join()

    def report(self):
        def average(values):
            return round(sum(values) / len(values), 2) if values else None

        return dict(samples=len(self.samples), gpu=self.gpu_name, ram_bytes=getattr(self, "memory", None),
                    system_cpu_pct=average([c for c, _, _ in self.samples]),
                    peak_tree_rss_bytes=max((r for _, r, _ in self.samples), default=None),
                    system_gpu_pct=average([g for _, _, g in self.samples if g is not None]))
