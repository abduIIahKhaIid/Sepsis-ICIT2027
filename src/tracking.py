"""Optional experiment tracking with Comet.

Enabled only when the environment variable COMET_API_KEY is set (never put the key in code or
config). Every call is wrapped so that a Comet problem can never stop or change the analysis.
For offline testing set COMET_OFFLINE_DIR instead; an offline archive is written there.
"""
from __future__ import annotations

import os
from pathlib import Path


def _flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v if isinstance(v, (int, float, str, bool)) or v is None else str(v)
    return out


class Tracker:
    def __init__(self, project: str | None, name: str | None = None, tags: list[str] | None = None):
        self.exp = None
        key = os.environ.get("COMET_API_KEY")
        offline = os.environ.get("COMET_OFFLINE_DIR")
        if not project or not (key or offline):
            print("[comet] tracking off (no COMET_API_KEY in the environment)")
            return
        try:
            import comet_ml
            kw = dict(project_name=project, auto_output_logging="simple", log_code=True,
                      log_env_details=True, log_env_gpu=True, log_env_cpu=True,
                      display_summary_level=0)
            if key:
                self.exp = comet_ml.Experiment(api_key=key, **kw)
            else:
                self.exp = comet_ml.OfflineExperiment(offline_directory=offline, **kw)
            if name:
                self.exp.set_name(name)
            if tags:
                self.exp.add_tags(tags)
            url = getattr(self.exp, "url", None)
            print(f"[comet] logging to project '{project}'" + (f": {url}" if url else ""))
        except Exception as e:  # noqa: BLE001
            print(f"[comet] could not start, continuing without tracking: {e}")
            self.exp = None

    def _safe(self, fn, *a, **k):
        if self.exp is None:
            return
        try:
            fn(*a, **k)
        except Exception as e:  # noqa: BLE001
            print(f"[comet] warning: {e}")

    def params(self, d: dict):
        self._safe(lambda: self.exp.log_parameters(_flatten(d)))

    def other(self, key, value):
        self._safe(lambda: self.exp.log_other(key, value))

    def metric(self, name, value, step=None):
        self._safe(lambda: self.exp.log_metric(name, float(value), step=step))

    def metrics(self, d: dict, step=None):
        self._safe(lambda: self.exp.log_metrics({k: float(v) for k, v in d.items()}, step=step))

    def table(self, path: Path):
        self._safe(lambda: self.exp.log_table(str(path)))

    def asset(self, path: Path):
        self._safe(lambda: self.exp.log_asset(str(path)))

    def image(self, path: Path):
        self._safe(lambda: self.exp.log_image(str(path)))

    def end(self):
        self._safe(lambda: self.exp.end())
