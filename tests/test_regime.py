"""Accounting, physical invariance and exact paired inference."""
from types import SimpleNamespace

import numpy as np
import pytest

from downstream_mpc.qos import DirectFirst, RegimeDirectFirst



def candidates(cls, airtime):
    planner = object.__new__(cls)
    planner.nominal, planner.airtime = False, airtime
    planner.geometry = [np.full((3, 3), 2000.)]
    planner.visible = np.zeros((3, 3), dtype=bool)
    planner.p = SimpleNamespace(n=3, m=1, t=0, idx=np.arange(2), base=np.ones((3, 1)),
        s=np.zeros(2, int), d=np.arange(1, 3), k=np.ones(2, int), arr=np.full(2, 3.),
        queue=np.zeros(2), debt=np.zeros(2), sub=np.zeros(2, int), cap_limit=np.full(2, 23.),
        prio=np.ones(2), direct=np.full(2, -1))
    capacity = np.zeros((3, 3, 3))
    capacity[0, 1:, 2] = 5.
    return planner._candidates(capacity)


def test_sender_time_and_idle_sens():
    historical = candidates(DirectFirst, True)
    for alt in (candidates(DirectFirst, False), candidates(RegimeDirectFirst, True)):
        for real, ref in zip(alt, historical, strict=True):
            np.testing.assert_array_equal(real, ref)
    assert np.all((historical[-1] > 0).sum(1) == 1)
    grants = candidates(RegimeDirectFirst, False)
    assert np.all(grants[1] == 2) and np.all(grants[-1] > 0)
