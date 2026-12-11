from __future__ import annotations

from .ae import AEDetector


class VAEDetector(AEDetector):
    name = "vae"
    variational = True
