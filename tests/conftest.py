import os

import numpy as np
import pytest

os.environ.setdefault("FMASK_DEVICE", "cpu")

from fmask.data.common import Cycle, StreamData

CH = ["target_position_1", "target_velocity_1", "target_position_2",
      "motor_torque_1", "motor_iq_1", "motor_torque_2"]


def synth_cycles(n, start_id=0, seed=0, T=64):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, T)
    out = []
    for i in range(n):
        ph = rng.normal(0, 0.05)
        pos1, pos2 = np.sin(t + ph), np.cos(2 * t + ph)
        vel1 = np.cos(t + ph)
        tq1 = 0.8 * vel1 + 0.3 * pos1 + rng.normal(0, 0.1, T)
        iq1 = 1.1 * tq1 + rng.normal(0, 0.05, T)
        tq2 = 0.5 * pos2 + rng.normal(0, 0.1, T)
        x = np.stack([pos1, vel1, pos2, tq1, iq1, tq2], 1).astype(np.float32)
        out.append(Cycle(x, start_id + i, 0, 0, i, {}))
    return out


@pytest.fixture(scope="session")
def synth_data():
    allc = synth_cycles(460, seed=1)
    return StreamData.from_parts("synth", allc[:120], allc[120:160], allc[160:], CH)


@pytest.fixture(scope="session")
def small_ae_kwargs():
    return dict(L=32, hidden=16, latent=4, epochs=15, batch_size=32)
