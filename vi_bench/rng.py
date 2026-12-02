r"""Keyed random streams.

Every stochastic run draws its oracle noise from its own generator, keyed by

    (master seed, phase, batch size m, horizon K, replicate index).

Keys that differ in any coordinate give statistically independent streams (``SeedSequence``
hashes the whole key), so tuning and held-out evaluation never share noise, and neither do two
horizons (every horizon is a *fresh* run, not a prefix of a longer one).  Within one key the
stream is shared by every step size and both methods: common random numbers.
"""

from __future__ import annotations

import numpy as np

PHASES = {"tune": 1, "eval": 2}


def stream_key(master: int, phase: str, m: int | None, K: int, rep: int) -> list[int]:
    """The key of one run's stream (``m = None``, the exact oracle, is stored as 0)."""
    return [int(master), PHASES[phase], 0 if m is None else int(m), int(K), int(rep)]


def stream(master: int, phase: str, m: int | None, K: int, rep: int) -> np.random.Generator:
    """The generator of one run: ``PCG64`` seeded by the ``SeedSequence`` of its key."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        stream_key(master, phase, m, K, rep))))


def streams(master: int, phase: str, m: int | None, K: int, n: int) -> list[np.random.Generator]:
    """The generators of replicates ``0, ..., n - 1``."""
    return [stream(master, phase, m, K, r) for r in range(n)]
