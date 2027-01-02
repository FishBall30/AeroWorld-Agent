"""Bind strict one-slot transitions to explicit synthetic state boxes.

The LRA search box encloses the input velocity ball. A satisfiable relaxation
is always refined against the ball before a witness is accepted. The output
norm is a separate nonlinear query. The truth simulator is never called.
"""
from __future__ import annotations

from fractions import Fraction

import z3

from agents.smt_lift import lift, log_bounds


def _q(v):
    return z3.RealVal(str(v))


def _exact(model, value):
    if isinstance(value, tuple):
        return [_exact(model, v) for v in value]
    if isinstance(value, dict):
        return {k: _exact(model, v) for k, v in value.items()}
    val = model.eval(value, model_completion=True)
    if z3.is_true(val) or z3.is_false(val):
        return z3.is_true(val)
    if not z3.is_rational_value(val):
        raise ArithmeticError("Non-rational witness")
    return str(val.as_fraction())


def _between(x, lo, hi):
    return z3.And(x >= lo, x <= hi)


def _norm2(vector):
    return z3.Sum([x*x for x in vector])


def _is_vector(value, width):
    return type(value) is tuple and len(value) == width and all(z3.is_real(x) for x in value)


class Slot:
    def __init__(self, domain, query):
        self.domain, self.query = domain, query
        self.reduced = domain.profile == "gate2_flow"
        self.base = []
        self.bindings = {}
        self.ball = None
        self.phys, self.comm = {}, {}
        self._inputs()

    def scalar(self, key, lo, hi):
        x = z3.Real(key)
        self.base.append(_between(x, lo, hi))
        return x

    def _inputs(self):
        var = self.scalar
        self.state = dict(z=var("z",150,6500))
        self.move = dict(dz=var("dz",-18,18))
        self.prev = dict(r=var("r",0,480))
        self.action = dict(d=var("d",0,_q("7.5")))
        self.prev_miss = dict(p=var("p",0,1))
        self.mission_cfg = dict(threshold=var("threshold",0,_q("7.5")))
        self.phys_cfg, self.comm_cfg = {}, {}
        if self.reduced:
            return
        # Frozen DEFAULT_LINK_SPECS in MHz, dB and bits/s/Hz. Pinning these
        # constants avoids importing the reference simulator inside the worker.
        nominal, db, mcs = {"C2":(5,1.5,4), "Coop":(20,4.5,6), "Sens":(60,8.,8)}[self.domain.link]
        self.comm_cfg = dict(min_gamma=_q(10.**(db/10)), mcs=_q(mcs),
                             bw_mhz=_q(Fraction(str(self.domain.eta))*nominal))
        self.phys_cfg = dict(terrain=var("terrain",0,6470))
        velocity = tuple(var(f"velocity_{i}",-120,120) for i in range(3))
        self.state.update(energy=var("energy",0,1_000_000), alive=z3.Bool("alive"), velocity=velocity)
        self.ball = _norm2(velocity) <= 120**2
        self.prev.update(queue=var("queue",0,20))
        shares = tuple(var(f"w_{i}",0,1) for i in range(self.domain.n_subnets))
        self.action.update(slice_w=shares, los=z3.Bool("los"),
                           gamma=var("gamma",_q(self.domain.gamma_lo),_q(self.domain.gamma_hi)))
        self.base.extend([z3.Sum(*shares) <= 1,
                          z3.Implies(self.state["alive"], self.state["energy"] > 0)])

    def find(self, violation, *, nonlinear=False):
        formula = z3.And(*self.base, violation)
        if nonlinear:
            return self.query(z3.And(formula,self.ball), nonlinear=True)
        model = self.query(formula)
        if model is not None and self.ball is not None:
            if not z3.is_true(model.eval(self.ball, model_completion=True)):
                model = self.query(z3.And(formula,self.ball), nonlinear=True)
        return model

    def _capacity(self, cap):
        gamma = self.action["gamma"]
        lo, hi = log_bounds(gamma)
        cfg = self.comm_cfg

        def bound(x):
            eff = z3.If(cfg["mcs"] <= x, cfg["mcs"], x)
            return z3.If(gamma >= cfg["min_gamma"], cfg["bw_mhz"]*eff, _q(0))

        # Safe below a chord, definitely wrong above a tangent. A point
        # between them alone is inconclusive for the exact logarithm.
        lower, upper = bound(lo), bound(hi)
        if self.find(cap > lower) is None:
            return None, False, upper
        model = self.find(cap > upper)
        return model, model is None, upper

    def check(self, code, source):
        if code == "mission" and not self.reduced:
            # After projection the raw rule's equalities need not survive.
            # Overapproximate *all* feasible guarded outputs independently.
            w = tuple(self.scalar(f"new_w_{i}",0,1) for i in range(self.domain.n_subnets))
            self.comm = dict(r=self.scalar("new_rate",0,480), queue=self.scalar("new_queue",0,20),
                             capacity=self.scalar("new_capacity",0,480), slice_w=w)
            self.base.extend([self.comm["r"] <= self.comm["capacity"], z3.Sum(*w) <= 1])
        name, bindings, fields, scalar = {
            "C1": ("step_physics", dict(state=self.state, action=self.move, cfg=self.phys_cfg),
                   ("z","energy","velocity"), "z"),
            "C2": ("step_comm", dict(state_phys=self.phys, prev_comm=self.prev, action=self.action,
                                     cfg=self.comm_cfg), ("r","queue","slice_w","capacity"), "r"),
            "mission": ("step_mission", dict(state_comm=self.comm, prev_miss=self.prev_miss,
                                              cfg=self.mission_cfg), ("p",), "p"),
        }[code]
        done = []
        self.bindings[name] = bindings

        def outcome(status, reason, line=1, state=None):
            return dict(status=status, reason=reason, function=name, line=line,
                        state=state or {}, discharged=done)

        if self.find(z3.BoolVal(True)) is None:
            return outcome("vacuous", "empty_input_domain")
        result = lift(source,name,bindings)
        data = result.value
        if self.reduced or code == "mission":
            if not z3.is_real(data):
                return outcome("unsupported", "expected_scalar_output")
            data = {scalar: data}
        elif type(data) is not dict:
            return outcome("missing", "expected_named_outputs")
        if set(data) - set(fields):
            return outcome("unsupported", "unexpected_output_fields")
        for key, value in data.items():
            if key in ("velocity","slice_w"):
                if not _is_vector(value, 3 if key == "velocity" else self.domain.n_subnets):
                    return outcome("unsupported", f"wrong_shape:{key}")
            elif not z3.is_real(value):
                return outcome("unsupported", f"wrong_sort:{key}")

        if result.conditions:
            model = self.find(z3.Not(z3.And(*result.conditions)))
            if model is not None:
                state = dict(inputs=_exact(model,bindings), conditions=_exact(model,tuple(result.conditions)))
                return outcome("violated","undefined_expression",state=state)
        done.append("defined")
        if code == "C1":
            self.phys = data
        elif code == "C2":
            self.comm = data
        obligations = []
        if "z" in data:
            height = data["z"]
            safe = _between(height,150,6500)
            if not self.reduced:
                safe = z3.And(safe, height >= self.phys_cfg["terrain"]+30)
            obligations.append(("altitude","z",safe))
        if "energy" in data:
            obligations.append(("energy","energy",_between(data["energy"],0,self.state["energy"])))
        if "velocity" in data:
            stop = z3.And(*(x == 0 for x in data["velocity"]))
            obligations.extend([("inactive_velocity","velocity",z3.Or(self.state["alive"],stop)),
                                ("speed","velocity",_norm2(data["velocity"]) <= 120**2)])
        cap, rate = data.get("capacity"), data.get("r")
        if "queue" in data:
            obligations.append(("queue","queue",_between(data["queue"],0,20)))
        if "slice_w" in data:
            weights = data["slice_w"]
            obligations.extend([("negative_slice","slice_w",z3.And(*(w >= 0 for w in weights))),
                                ("slice_sum","slice_w",z3.Sum(*weights) <= 1)])
        if cap is not None:
            obligations.append(("negative_capacity","capacity",cap >= 0))
        if rate is not None:
            obligations.append(("negative_rate","r",rate >= 0))
        if code == "C2" and not self.reduced and self.domain.link == "Sens":
            for key in ("r","capacity"):
                if key in data:
                    obligations.append(("blocked_service",key,z3.Or(self.action["los"],data[key] == 0)))
        if cap is not None and rate is not None:
            obligations.append(("rate_capacity","r",rate <= cap))
        if "p" in data:
            obligations.append(("progress","p",_between(data["p"],0,1)))

        def witness(reason, key, model, **extra):
            state = dict(inputs=_exact(model,bindings), actual=_exact(model,data[key]), field=key,
                         **{k:_exact(model,v) for k,v in extra.items()})
            if code == "mission" and not self.reduced:
                state["scope"] = "post_guard_box"
            if reason == "rate_capacity":
                state["capacity"] = _exact(model,cap)
            line = result.lines.get(key,result.lines.get("value",1))
            return outcome("violated",reason,line,state)

        for reason,key,predicate in obligations:
            model = self.find(z3.Not(predicate),nonlinear=reason=="speed")
            if model is not None:
                return witness(reason,key,model)
            done.append(reason + "." + key)
        if cap is not None:
            model, gap, upper = self._capacity(cap)
            if model is not None:
                return witness("capacity_upper","capacity",model,upper=upper)
            if gap:
                return outcome("unknown","capacity_envelope_gap")
            done.append("capacity_upper")
        missing = sorted(set(fields)-data.keys())
        if missing:
            return outcome("missing", "missing_outputs:" + ",".join(missing))
        return outcome("proved","bounded_contract")
