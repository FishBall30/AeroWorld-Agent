"""Handwritten offline checks for the extended audit interface.

One synthetic 1 s slot, Sens link, 60 MHz at eta=1, queue limit 20 Mb.
The fixed coefficients are specific to this fixture. These rules are not
model-generated candidates, training data, skill templates or certificates.
"""
from __future__ import annotations


_CONTROL = {
    "step_physics": """def step_physics(state, action, cfg):
    velocity = np.where(state['alive'], state['velocity'], 0.)
    return {'z': np.maximum(state['z'], cfg['terrain'] + 30.), 'energy': state['energy'], 'velocity': velocity}
""",
    "step_comm": """def step_comm(state_phys, prev_comm, action, cfg):
    capacity = np.where(action['los'] & (action['gamma'] >= cfg['min_gamma']),
                        60. * np.minimum(cfg['mcs'], log2_env(action['gamma'])), 0.)
    rate = np.minimum(capacity, action['d'])
    queued = np.clip(prev_comm['queue'] + action['d'] - rate, 0., 20.)
    return {
        'capacity': capacity,
        'r': rate,
        'queue': queued,
        'slice_w': action['slice_w']
    }
""",
    "step_mission": """def step_mission(state_comm, prev_miss, cfg):
    increment = np.where(state_comm['r'] >= cfg['threshold'], 0.1, 0.)
    return np.clip(prev_miss['p'] + increment, 0., 1.)
""",
    "filter_observation": """def filter_observation(global_state, node_id, vis_mask, cfg):
    return np.where(vis_mask, global_state['r'], 0.)
""",
}

# Perturb one read or returned field. Keep the other outputs on the control
# data flow, even when a reported capacity or service rate has been changed.
_CHANGES = {
    "negative_queue": ("step_comm", "'queue': queued", "'queue': -1."),
    "capacity_upper": ("step_comm", "'capacity': capacity",
                       "'capacity': np.where(action['los'], 481., capacity)"),
    "blocked_service": ("step_comm", "'r': rate", "'r': np.where(action['los'], rate, 1.)"),
    "backward_read": ("step_physics", "    velocity =", "    future = state['queue']\n    velocity ="),
    "hidden_dependency": ("filter_observation", "np.where(vis_mask, global_state['r'], 0.)",
                          "global_state['queue']"),
}


def examples() -> dict[str, dict[str, str]]:
    """Return independent module dictionaries, control first and five single changes next."""
    cases = {"control": _CONTROL.copy()}
    for label, (function, before, after) in _CHANGES.items():
        source = _CONTROL[function]
        if source.count(before) != 1:
            raise ValueError(f"Expected a unique insertion point for {label}")
        cases[label] = _CONTROL | {function: source.replace(before, after, 1)}
    return cases
