"""One Euro filter (Casiez et al. 2012): smooths jitter at rest, follows fast motion with little lag."""

from __future__ import annotations

import math
from typing import Dict, Optional


class OneEuro:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.3, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x: Optional[float] = None
        self._dx = 0.0
        self._t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self._x is None or self._t is None or t <= self._t:
            self._x, self._t = x, t
            return x
        dt = t - self._t
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t
        return self._x


class OneEuroDict:
    """One filter per key."""

    def __init__(self, **kwargs: float) -> None:
        self._kwargs = kwargs
        self._filters: Dict[str, OneEuro] = {}

    def __call__(self, values: Dict[str, float], t: float) -> Dict[str, float]:
        out = {}
        for k, v in values.items():
            f = self._filters.get(k)
            if f is None:
                f = self._filters[k] = OneEuro(**self._kwargs)
            out[k] = f(v, t)
        return out
