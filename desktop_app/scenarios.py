"""Recreate the prospective layouts and their P05 reference-only hold inside a dedicated worker."""
from contextlib import contextmanager
import numpy as np


BANDWIDTH_PRESETS = (".15", ".20", ".25", ".35", ".50", ".75", "1")


def bandwidth_grid():
    """Static operator parameters only. No episode, seed, action or observation."""
    import yaml
    from truth_bench import SCENARIO_DIR

    values = {float(x) for x in BANDWIDTH_PRESETS}
    values.update(case["bw_scale_ood"] for case in prospective_scenes().values())
    for path in SCENARIO_DIR.glob("*.yaml"):
        values.add(float(yaml.safe_load(path.read_bytes())["bw_scale_ood"]))
    return sorted(values)


@contextmanager
def intermediate_sizes(n, *, neural=True):
    """Widen only the size enumeration in three input validators, in memory.

    No dimension padding, relabeling, parameter changes or edits to disk.
    This adapter is process-local and used by a single serial evaluator.
    """
    if n not in (48, 96):
        yield
        return
    from baselines import b1_zeroshot_llm as b1
    from baselines import b6_static_physics as b6
    targets = (b1._check, b6.specs)
    if neural:
        from baselines import b5_neural_blackbox_wm as b5
        targets += (b5.validate,)
    original = {fn: fn.__code__ for fn in targets}
    try:
        for fn, code in original.items():
            values = list(code.co_consts)
            if values.count((32, 64, 128)) != 1:
                raise RuntimeError("Changed size guard " + fn.__name__)
            values[values.index((32, 64, 128))] = (32, 48, 64, 96, 128)
            fn.__code__ = code.replace(co_consts=tuple(values))
        yield
    finally:
        for fn, code in original.items():
            fn.__code__ = code


def prospective_scenes():
    """Independent layouts driven by design index alone. No model input."""
    scenes = {}
    for i, n in enumerate((32,48,64,96,48,64,48,64,32,48,64,96), 1):
        case = f"P{i:02d}"
        size = float(22300 + 125*n + 113*i)
        peaks = []
        for j in range(3 + (i % 3)):
            peaks.append(dict(x=size*(.23+.54*((3*j+i) % 7)/6),
                              y=size*(.24+.52*((5*j+i) % 9)/8),
                              height_m=float((2200 if i == 5 else 1220)+97*j+13*i),
                              sigma_x=size*(.055+.008*j), sigma_y=size*(.068+.005*j)))
        onset = 17+i % 7
        scene = dict(scenario_id=case, group="C" if i >= 9 else "A",
                     context_text="A civil inspection network shares radio spectrum.",
                     n_nodes=n, n_subnets=6+i % 4, n_flows=(168 if i == 7 else 103+4*i),
                     horizon=50, dt_s=1., area_m=size, init_alt_m=float(1530+20*i),
                     bg_load_factor=.98 if i == 7 else round(.31+.045*i, 3),
                     terrain_peaks=peaks, jammers=[], bw_scale_nominal=1.,
                     ood_start_t=9999, bw_scale_ood=1.)
        if i == 5:
            scene.update(force_ridge_pair=True)
        if i == 6 or i >= 9:
            scene["jammers"].append(dict(jammer_id="broad", pos=[.46*size,.53*size,830.],
                                         power_w=float(280+22*i), target_bands=[0,1,2],
                                         mode="broadband", active_start_t=onset, active_end_t=50))
        if i == 8:
            # Node zero belongs to two subnets in the shared DAG generator.
            scene.update(relay_failure_step=onset, relay_node_id=0)
        if i >= 9:
            scene.update(ood_start_t=onset, bw_scale_ood=(.20,.22,.28,.22)[i-9],
                         node_churn_ratio=(.125,.1875,.15625,.25)[i-9],
                         node_churn_step=onset+1, churn_duration_steps=2,
                         evaluator_noise=dict(kind="drift_v1", seed=9800+i))
        scenes[case] = scene
    return scenes


def environment(scene):
    from truth_bench import AeroNetTruthEnv
    from truth_bench.physics import constrain_velocity, _cap_norm
    from truth_bench.terrain import terrain_height_xy

    records = []

    class RidgeReference(AeroNetTruthEnv):
        def step(self, joint_action=None, *, action=None):
            try:
                return super().step(joint_action, action=action)
            except ValueError as exc:
                if (str(exc) != "Terrain clearance conflicts with vertical speed limit"
                        or self.cfg["scenario_id"] != "P05"):
                    raise
            old = self.state
            request = action if joint_action is None else joint_action
            v = constrain_velocity(old.vel + _cap_norm(request.accel, self.max_accel_mps2)*self.dt_s,
                                   old.vel, self.dt_s, self.max_speed_mps, self.max_climb_mps,
                                   self.max_turn_rate_rad_s)
            xy = np.clip(old.pos[:,:2]+v[:,:2]*self.dt_s,0,self.area_m)
            floor = terrain_height_xy(*xy.T,self.peaks)+self.min_clearance_m
            blocked = old.alive & (floor-old.pos[:,2] > self.max_climb_mps*self.dt_s + 1e-9)
            if not blocked.any():
                raise ValueError("No conflicting node located")
            prior = self.max_speed_mps
            try:
                self.max_speed_mps = np.where(blocked, 0., prior)
                nxt, met = super().step(joint_action, action=action)
            finally:
                self.max_speed_mps = prior
            if (self.check_hard_invariants(old,nxt) or
                    not np.array_equal(old.pos[blocked],nxt.pos[blocked])):
                raise ValueError("Invalid reference hold")
            records.append(dict(slot=int(nxt.step_t),nodes=np.flatnonzero(blocked).tolist()))
            return nxt, met

    cls = RidgeReference if scene["scenario_id"] == "P05" else AeroNetTruthEnv
    return cls(scene), records
