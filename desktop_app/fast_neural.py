"""Display-only projection of a CPU B5 episode on a fixed flow graph.

The dense geometry and both attention layers are unchanged. Radio heads are
row-local. A radio row can reach a node only through a registered flow, and
the set of ordered source/destination pairs never changes in an open-loop
episode. Keep every band of each such pair, with the original flow order.
No cached forecast, simulated label or future observation enters this code.
"""
from functools import lru_cache

import numpy as np
import torch
from torch.nn import functional as F

from baselines import b5_neural_blackbox_wm as b5
from baselines.b5_neural_blackbox_wm import _cat, _flag, _score, _stack
from eval_suite.panel import action_at

from .telemetry import _forecast

_PACKED_ROWS = 224
_RADIO = ("sinr_linear", "cap_mbps", "jam_power_w")
_OUTPUT = ("flow_rate_mbps", "flow_delay_ms", "flow_delivered", "queue_mb",
           "flow_aoi_s", "dag_progress", "bw_scale")


def _tensor(block):
    return b5.tensor({k: np.array(v, copy=True)[None] for k, v in block.items()}, "cpu")


@lru_cache(maxsize=6)
def _layout(model, n, threads):
    """Match dense and compact GEMM rows, including SIMD remainder kernels.

    Some BLAS implementations round the last few rows of a tile differently.
    Identify these rows with repeated inputs through the actual trained heads.
    Only index classes are cached. An incompatible layout uses the dense path.
    """
    generator = torch.Generator().manual_seed(1133)
    probe = torch.randn(37, generator=generator)

    def signature(rows):
        latent = model.edges(rows)
        output = model.edge_out(latent)
        return torch.cat((latent, output), -1).reshape(-1, 76)

    a = signature(probe.expand(1, n, n, 37).contiguous())
    b = signature(probe.expand(1, _PACKED_ROWS, 37).contiguous())
    groups = []
    assigned = torch.zeros(len(a), dtype=torch.bool)
    while not assigned.all():
        row = a[(~assigned).nonzero()[0, 0]]
        dense = (a == row).all(-1)
        slots = (b == row).all(-1).nonzero().flatten()
        if not len(slots):
            return ()
        groups.append((dense, slots))
        assigned |= dense
    # Challenge the inferred mapping with different inputs on every row.
    test = torch.randn((1, n, n, 37), generator=generator)
    packed = torch.zeros(1, _PACKED_ROWS, 37)
    sample = torch.zeros(_PACKED_ROWS, dtype=torch.long)
    for dense, slots in groups:
        rows = dense.nonzero().flatten()
        sample[slots] = rows[torch.arange(len(slots)) % len(rows)]
    packed[0] = test.reshape(-1, 37)[sample]
    used = torch.cat([slots for _, slots in groups])
    if not torch.equal(signature(test)[sample[used]], signature(packed)[used]):
        return ()
    return tuple(groups)


@torch.inference_mode()
def prepare(net):
    """Probe CPU GEMM layouts once. No scenarios, actions or predictions."""
    for n in (32, 48, 64, 96, 128):
        _layout(net.model, n, torch.get_num_threads())
    _kernel(net.model)


def _pair_indices(model, src, dst, n):
    """Pack one slot per used pair. Duplicate flow IDs share that slot."""
    unique, back = torch.unique(src * n + dst, return_inverse=True)
    groups = _layout(model, n, torch.get_num_threads())
    if not groups:
        return None
    slots = torch.empty_like(unique)
    chosen = torch.zeros(_PACKED_ROWS, dtype=torch.long)
    for dense, compact in groups:
        mask = dense[unique]
        count = int(mask.sum())
        if count > len(compact):
            return None
        slots[mask] = compact[:count]
    chosen[slots] = unique
    return chosen // n, chosen % n, slots[back]


def _prepare(model, cfg):
    c = _tensor(cfg)
    src, dst, sub, k, stage = (c[key][0].long() for key in
                               ("src_node", "dst_node", "subnet_id", "link_type", "stage_idx"))
    n = cfg["n_nodes"]
    pairs = _pair_indices(model, src, dst, n)
    if pairs is None:
        return None
    i, j, back = pairs
    codes = (k[:, None] == torch.arange(3)).float()[None]
    group = torch.unique((src * n + dst) * 3 + k, return_inverse=True)[1][None]
    return dict(c, src=src, dst=dst, sub=sub, k=k, i=i, j=j, back=back, codes=codes,
                group=group, arrival=c["arrival_rate_mbps"] / 8.,
                dt=c["dt_s"][:, None].expand(1, n), stage=stage.float()[None] / 4.,
                index=(sub * 5 + stage)[None], ones=torch.ones_like(c["max_plr"]),
                minimum=c["min_rate_mbps"] / 4., delay=c["max_delay_ms"] / 200.)


def _pool(x, ids, groups):
    # Identical scatter order to B5. Keep shape operations in the traced graph.
    total = x.new_zeros((x.shape[0], groups, x.shape[-1]))
    return total.scatter_add_(1, ids[..., None].expand_as(x), x)


def _transition(model, s, a, c, memory):
    """Single-episode STGAT transition with fixed indices and projected radio rows."""
    x, v = s["pos"], s["vel"]
    tx, req = a["tx_power_scale"], a["slice_w_req"]
    inputs = _cat(x, v, a["accel"] / 5., _stack(s["energy"], s["alive"], tx, c["dt"]))
    coordinates = _cat(x, v)
    delta = coordinates[:, :, None] - coordinates[:, None]
    geometry = _cat(delta, _stack(delta[..., :3].norm(dim=-1), s["los_mat"]))
    node = model.node(inputs)
    for layer in model.attention:
        node = layer(node, geometry)
    nh = model.memory(node[0], memory[0])
    node = nh[None]
    motion = model.motion(node)
    los = _flag(_score(s["los_mat"], model.visible(geometry).squeeze(-1)))
    out = dict(pos=x + .001 * motion[..., :3], vel=v + .1 * motion[..., 3:6],
               energy=s["energy"] + .0001 * motion[..., 6],
               alive=_flag(_score(s["alive"], motion[..., 7])), los_mat=los)

    i, j, back = c["i"], c["j"], c["back"]
    bw = s["bw_scale"]
    station = model.pair(node)
    pair = _cat(geometry[:, i, j], s["sinr_linear"], s["cap_mbps"], s["jam_power_w"],
                station[:, i], station[:, j],
                _stack(tx[:, i], tx[:, j], bw[:, None].expand(1, i.shape[0]), los[:, i, j]))
    edge = model.edges(pair)
    sinr, cap, jam, link = model.edge_out(edge).chunk(4, -1)
    connected = _flag(_score((s["cap_mbps"] > 0).float(), link))
    out["sinr_linear"] = (s["sinr_linear"] + .08 * sinr).clamp(0., 2.)
    out["jam_power_w"] = (s["jam_power_w"] + .06 * jam).clamp(0., 2.)
    out["cap_mbps"] = F.relu(s["cap_mbps"] + .15 * cap) * connected
    change = model.global_head(_cat(node.mean(1), bw[:, None]))
    out["bw_scale"] = bw + change[:, 0] * _flag(change[:, 1])
    alloc = _stack(s["slice_w"], req, c["membership"].transpose(1, 2),
                   req.sum(-1, keepdim=True).expand_as(req), req.amax(-1, keepdim=True).expand_as(req),
                   tx[..., None].expand_as(req))
    out["slice_w"] = F.relu(s["slice_w"] + model.alloc(alloc).squeeze(-1))

    src, dst, sub, k = c["src"], c["dst"], c["sub"], c["k"]
    arrival, limit = c["arrival"], a["flow_rate_req"] / 8.
    demand = _stack(arrival, limit, s["queue_mb"], c["priority_weight"], c["ones"])
    competition = _pool(demand, c["group"], src.shape[0])[:, c["group"][0]]
    features = _stack(*(s[key] for key in b5.FLOW_STATE), arrival, c["minimum"], c["delay"],
                      c["max_plr"], c["priority_weight"], c["is_critical"], limit,
                      s["slice_w"][:, src, sub], out["slice_w"][:, src, sub], req[:, src, sub],
                      *(out[key][:, back, k] for key in ("cap_mbps", "sinr_linear", "jam_power_w")),
                      s["flow_band"] / 2., c["stage"])
    stations = model.station(node)
    flow = _cat(features, c["codes"], competition, stations[:, src], stations[:, dst], edge[:, back])
    fh = model.temporal(model.flow(flow)[0], memory[1])
    service = model.service(_cat(flow, fh[None]))
    out["queue_mb"] = (s["queue_mb"] + .3 * service[..., 0]).clamp(0., 1.)
    out["drop_mb"] = F.relu(service[..., 1])
    out["flow_rate_mbps"] = F.relu(arrival + service[..., 2])
    out["flow_delay_ms"] = service[..., 3].sigmoid()
    out["flow_plr"] = service[..., 4].sigmoid()
    out["flow_aoi_s"] = service[..., 5].sigmoid()
    out["flow_sla_ok"] = _flag(service[..., 6])
    out["flow_delivered"] = _flag(service[..., 7])
    out["flow_band"] = (service[..., 8:] + 3. * c["codes"]).argmax(-1).float()

    messages = _cat(model.message(fh[None]), _stack(out["flow_sla_ok"], out["flow_delivered"],
                    out["flow_aoi_s"], out["flow_plr"], c["ones"]))
    m = req.shape[-1]
    pooled = _pool(messages, c["index"], m * 5).view(1, m, 5, -1)
    prev, deps, rate = s["dag_progress"], c["parents"], c["stage_step_rate"][..., None]
    inputs = _cat(pooled, deps, _stack(prev, (deps @ prev[..., None]).squeeze(-1),
                  rate.expand_as(prev), s["subnet_closed"][..., None].expand_as(prev)))
    stages = model.stage(inputs)
    out["dag_progress"] = (prev + rate * _flag(model.progress(stages).squeeze(-1))).clamp(0., 1.)
    final = model.finish(_cat(stages.flatten(2), prev, _stack(s["subnet_closed"], s["subnet_lct_s"])))
    closed = _flag(_score(s["subnet_closed"], final[..., 0]))
    out["subnet_closed"] = closed
    out["subnet_lct_s"] = torch.where(closed.bool(), torch.where(s["subnet_closed"].bool(),
                                      s["subnet_lct_s"], final[..., 1].sigmoid()), -.02)
    return out, (nh, fh)


_STATE = (*b5.FLOW_STATE, "flow_band", "pos", "vel", "energy", "alive", "los_mat",
          "bw_scale", "slice_w", "dag_progress", "subnet_closed", "subnet_lct_s", *_RADIO)


class EpisodeKernel(torch.nn.Module):
    """Trace only the fixed batch-one transition. All episode sizes stay dynamic."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, s, a, c, h, g):
        x, (h, g) = _transition(self.model, b5.normalize(s), a, c, (h, g))
        state = b5.decode(x)
        return tuple(state[k] for k in _STATE), h, g


@lru_cache(maxsize=1)
def _kernel(model):
    # Synthetic shapes only, no simulation data, seeds, actions or checkpoint outputs.
    n, m, f = 32, 6, 100
    shapes = dict.fromkeys((*b5.FLOW_STATE, "flow_band"), (f,))
    shapes.update(pos=(n, 3), vel=(n, 3), energy=(n,), alive=(n,), los_mat=(n, n), bw_scale=(),
                  slice_w=(n, m), dag_progress=(m, 5), subnet_closed=(m,), subnet_lct_s=(m,))
    shapes.update(dict.fromkeys(_RADIO, (_PACKED_ROWS, 3)))
    state = {k: torch.zeros(1, *dims) for k, dims in shapes.items()}
    action = dict(accel=torch.zeros(1, n, 3), tx_power_scale=torch.ones(1, n),
                  slice_w_req=torch.zeros(1, n, m), flow_rate_req=torch.ones(1, f))
    cfg = {k: torch.zeros(f, dtype=torch.long) for k in ("src", "dst", "sub", "k", "back")}
    cfg.update({k: torch.zeros(1, f) for k in ("arrival", "delay", "max_plr", "priority_weight",
                                              "minimum", "ones", "stage", "is_critical")})
    cfg.update(i=torch.zeros(_PACKED_ROWS, dtype=torch.long), j=torch.zeros(_PACKED_ROWS, dtype=torch.long),
               dt=torch.ones(1, n), codes=torch.zeros(1, f, 3), membership=torch.zeros(1, m, n),
               group=torch.zeros(1, f, dtype=torch.long), index=torch.zeros(1, f, dtype=torch.long),
               parents=torch.zeros(1, m, 5, 5), stage_step_rate=torch.ones(1, m))
    args = (state, action, cfg, torch.zeros(n, 256), torch.zeros(f, 224))
    eager = EpisodeKernel(model).eval()
    # The pinned Windows PyTorch build still ships TorchScript. When
    # unavailable use the eager CPU kernel. Never cache a recurrent state.
    if not hasattr(torch.jit, "trace"):
        return eager
    try:
        traced = torch.jit.trace(eager, args, strict=True, check_trace=True)
    except (RuntimeError, ValueError, TypeError):
        return eager
    a, b = eager(*args), traced(*args)
    if any(not torch.equal(x, y) for x, y in zip((*a[0], *a[1:]), (*b[0], *b[1:]), strict=True)):
        return eager
    return traced


def _dense(state, cfg, net, actions):
    net.reset()
    records = []
    for a in actions:
        state = net.step(state, a, cfg)
        records.append(_forecast(state, "B5"))
    return records


@torch.inference_mode()
def neural_forecast(state, cfg, net):
    """Evaluate all slots using the actual CPU checkpoint. Never share GRU state."""
    actions = [action_at(cfg, t) for t in range(1, cfg["horizon"] + 1)]
    b5.validate(state, actions[0], cfg)
    model = net.model
    c = _prepare(model, cfg)
    if c is None:
        return _dense(state, cfg, net, actions)
    s = _tensor(state)
    for key in _RADIO:
        s[key] = s[key][:, c["i"], c["j"]]
    h = torch.zeros(cfg['n_nodes'], 256)
    g = torch.zeros(cfg['n_flows'], 224)
    kernel = _kernel(model)
    records = []
    for action in actions:
        fields, h, g = kernel(s, _tensor(action), c, h, g)
        s = dict(zip(_STATE, fields, strict=True))
        values = {k: np.asarray(s[k][0].numpy(), dtype=bool if k in b5.BOOL else np.float64)
                  for k in _OUTPUT}
        if any(not np.isfinite(v).all() for v in values.values()):
            raise ArithmeticError("Nonfinite B5 telemetry")
        records.append(_forecast(values, "B5"))
    return records
