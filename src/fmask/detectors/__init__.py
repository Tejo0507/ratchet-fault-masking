from __future__ import annotations


def make_detector(name: str, **kwargs):
    if name == "ae":
        from .ae import AEDetector
        return AEDetector(**kwargs)
    if name == "vae":
        from .vae import VAEDetector
        return VAEDetector(**kwargs)
    if name == "iforest":
        from .iforest import IForestDetector
        return IForestDetector(**kwargs)
    raise ValueError(f"unknown detector {name!r}")


DETECTORS = ("ae", "vae", "iforest")
