"""Run bookkeeping for HPC (Slurm) jobs: one job_info_<part>_<jobid>.json per job in the run folder."""
import datetime, hashlib, json, os, platform, socket, sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))


def _now():
    return datetime.datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")


def code_fingerprint():
    """sha256 of every .py in 03_src, so we know exactly which code produced a result."""
    files = sorted((PROJECT / "03_src").glob("*.py"))
    per = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:12] for f in files}
    return hashlib.sha256(json.dumps(per, sort_keys=True).encode()).hexdigest()[:12], per


class JobInfo:
    def __init__(self, run_dir, part, plan):
        import torch, transformers
        self.path = Path(run_dir) / f"job_info_{part}_{os.environ.get('SLURM_JOB_ID', 'local')}.json"
        fp, per = code_fingerprint()
        self.info = {
            "part": part, "status": "running", "start": _now(), "end": None,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
            "partition": os.environ.get("SLURM_JOB_PARTITION"), "node": socket.gethostname(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_mem_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if torch.cuda.is_available() else None,
            "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "code_fingerprint": fp, "code_files": per, "plan": plan, "argv": sys.argv,
        }
        self._write()

    def _write(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.info, indent=2)); os.replace(tmp, self.path)

    def finish(self, status="done", **extra):
        self.info.update(status=status, end=_now(), **extra); self._write()
