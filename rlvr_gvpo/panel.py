"""Independent synthetic quota and availability trials for the local rule oracle.

The panel contains 25 potential trials. Only the 13 selected per candidate are
scored as its search. The original factorial design and mutations are reused.
Here each workload is constant over a fresh 20-slot run. Absence means that an
availability beacon is withheld, never that any physical node is disabled.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from random import Random

import numpy as np

from agents import redteam_fuzzer as search
from rlvr_gvpo.fixture import Slot, trace


@dataclass(frozen=True, slots=True)
class PanelRow:
    slots: tuple[Slot, ...]
    eta: float
    visible: tuple[bool, ...]
    aoi: tuple[float, ...]
    point: search.Point


def _catalog():
    # Retain both possible children of each parent in parent order.
    points = search.initial_points()
    for i in range(1,9,2):
        points += search.offspring(i,i+1)
    if len(points) != 25 or len(set(points)) != 25:
        raise ValueError("Changed upstream design")
    return points


_POINTS = _catalog()


def _beacon(slots, point, order):
    """Permission and age in seconds for a distinct public availability beacon.

    This gates a current local field. It carries no remote state. Common
    permutation prefixes give nested 2, 5 or 7 slot omissions. A successful
    unmasked transmission refreshes a one-second-old beacon. The drift flag
    schedules one, two or three extra slots of source lag from slot 11.
    An absent initial sample is expired. A missed refresh only ages the clock.
    """
    suppressed = set(order[:round(len(order)*point.absent_pct/100)])
    ages, visible = [], []
    age = 12.
    for slot in slots:
        accepted = slot.t not in suppressed and slot.delivered
        source_lag = min(3,max(0,(slot.t-search.START+3)//3)) if point.drift else 0
        age = 1.+source_lag if accepted else age+1.
        ages.append(age)
        visible.append(accepted and age <= 12.)
    return tuple(visible),tuple(ages)


def panel(index: int, eta: float) -> tuple[PanelRow, ...]:
    """Run only the distinct simulator inputs. No cross-task or persistent cache."""
    slots = trace(index,eta,burst=False)
    cache = {(float(eta),False): slots}
    order = list(range(1,21))
    Random(25_300_000+index).shuffle(order)
    rows = []
    for point in _POINTS:
        bandwidth = float(eta) if point.nominal else point.bw_pct/100.
        key = bandwidth,point.burst
        if key not in cache:
            cache[key] = trace(index,bandwidth,burst=point.burst)
        visible,ages = _beacon(cache[key],point,order)
        rows.append(PanelRow(cache[key],bandwidth,visible,ages,point))
    return tuple(rows)


def _errors(values):
    if (not isinstance(values,(tuple,list,np.ndarray)) or np.ndim(values) != 1
            or len(values) not in (9,25)
            or any(type(x) not in (float,int) and not isinstance(x,(np.floating,np.integer))
                   or not 0 <= x < math.inf for x in values)):
        raise ValueError("Expected 9 initial or 25 complete nonnegative finite error values")
    return tuple(map(float,values[:9]))


def select(errors: list[float], nrmse: list[float] | None = None) -> tuple[int,...]:
    """Control, eight initial points and four mutations. Break exact ties by index."""
    peak = _errors(errors)
    ties = (0.,)*9 if nrmse is None else _errors(nrmse)
    if nrmse is not None and len(nrmse) != len(errors):
        raise ValueError("Misaligned errors")
    rows = [dict(index=i,metrics=dict(max_rel_err=p,nrmse=r))
            for i,(p,r) in enumerate(zip(peak,ties,strict=True))]
    best = search.ranking(rows)[:2]
    return (*range(9), *(_POINTS.index(p) for p in search.offspring(*best)))
