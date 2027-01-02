"""B5. Edge-conditioned spatial attention and recurrent residual transitions.

Graph attention follows Veličković et al. (ICLR 2018), GRU gates follow Cho
et al. (EMNLP 2014). This is a task-specific network, not a pretrained model.
No simulator, hidden schedule, future measurement or analytic solver is used
in the forward pass. Unit conversions and graph incidence are public.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SCALARS = {"n_nodes", "n_subnets", "n_flows", "dt_s", "horizon"}
FLOW = {"src_node", "dst_node", "subnet_id", "link_type", "arrival_rate_mbps", "min_rate_mbps",
        "max_delay_ms", "max_plr", "priority_weight", "stage_idx", "is_critical"}
PUBLIC = SCALARS | FLOW | {"membership","parents","stage_step_rate"}
BOOL = {"alive", "los_mat", "flow_sla_ok", "flow_delivered", "subnet_closed"}
FLOW_STATE = ("queue_mb","drop_mb","flow_rate_mbps","flow_delay_ms","flow_plr","flow_aoi_s",
              "flow_sla_ok","flow_delivered")
SCALES = dict(pos=30000.,vel=30.,energy=1.e6,queue_mb=20.,drop_mb=8.,
              flow_rate_mbps=8.,subnet_lct_s=50.)
LOG = dict(sinr_linear=(1.,12.), jam_power_w=(1.e14,12.),
           flow_delay_ms=(1.,24.), flow_aoi_s=(1.,12.))
ACTION = {"accel", "slice_w_req", "tx_power_scale", "flow_rate_req"}


def normalize(state):
    out = dict(state)
    for k, scale in SCALES.items():
        out[k] = state[k]/scale
    for k, (factor, scale) in LOG.items():
        out[k] = torch.log1p(state[k]*factor)/scale
    x = state["cap_mbps"]
    out["cap_mbps"] = x/x.new_tensor([20.,120.,480.])
    return out


def decode(state):
    out = dict(state)
    for k, scale in SCALES.items():
        out[k] = state[k]*scale
    for k, (factor, scale) in LOG.items():
        out[k] = torch.expm1(state[k]*scale)/factor
    x = state["cap_mbps"]
    out["cap_mbps"] = x*x.new_tensor([20.,120.,480.])
    return out


def tensor(data, device):
    return {k: torch.as_tensor(np.asarray(v), dtype=torch.float32, device=device) for k,v in data.items()}


def _mlp(a,b,c):
    return nn.Sequential(nn.Linear(a,b), nn.SiLU(), nn.Linear(b,c))


def _pool(x, ids, groups):
    total = x.new_zeros((len(x),groups,x.shape[-1]))
    return total.scatter_add_(1, ids[...,None].expand_as(x), x)


def _score(x, delta):
    return (x*2.-1.)*4. + delta


def _flag(x):
    return (x >= 0.).float()


def _cat(*args):
    return torch.cat(args,dim=-1)


def _stack(*args):
    return torch.stack(args,dim=-1)


class SpatialAttention(nn.Module):
    """Four incoming attention distributions on a directed physical graph."""
    def __init__(self):
        super().__init__()
        self.value = nn.Linear(256,256)
        self.ends = nn.Linear(256,8)
        self.edge = _mlp(8,16,4)
        self.project = nn.Linear(256,256)
        self.update = _mlp(256,384,256)
        self.norm = nn.LayerNorm(256)
        self.out = nn.LayerNorm(256)

    def forward(self, node, geometry):
        b,n,_ = node.shape
        left,right = self.ends(node).chunk(2,-1)
        scores = left[:,:,None] + right[:,None,:] + self.edge(geometry)
        attention = F.leaky_relu(scores,.2).softmax(2).permute(0,3,1,2)
        value = self.value(node).view(b,n,4,64).transpose(1,2)
        message = (attention @ value).transpose(1,2).reshape(b,n,256)
        x = self.norm(node+self.project(message))
        return self.out(x+self.update(x))


class STGAT(nn.Module):
    """Batched fields use a leading episode dimension. The caller owns memory."""
    def __init__(self):
        super().__init__()
        self.node = _mlp(13,128,256)
        self.attention = nn.ModuleList([SpatialAttention(), SpatialAttention()])
        self.memory = nn.GRUCell(256,256)
        self.motion = _mlp(256,128,8)
        self.visible = _mlp(8,32,1)
        self.pair = nn.Linear(256,8)
        self.edges = _mlp(37,64,64)
        self.edge_out = _mlp(64,64,12)
        self.global_head = _mlp(257,64,2)
        self.alloc = _mlp(6,64,1)
        self.station = nn.Linear(256,32)
        self.flow = _mlp(159,320,320)
        self.temporal = nn.GRUCell(320,224)
        self.service = _mlp(383,192,11)
        self.message = nn.Linear(224,64)
        self.stage = _mlp(78,192,128)
        self.progress = nn.Linear(128,1)
        self.finish = _mlp(647,128,2)

    def forward(self, s, a, cfg, memory=None):
        x,v = s["pos"],s["vel"]
        b,n,_ = x.shape
        m = s["slice_w"].shape[-1]
        nh,fh = (None,None) if memory is None else memory
        tx = a["tx_power_scale"]
        dt = cfg["dt_s"][:,None].expand_as(tx)
        inputs = _cat(x,v,a["accel"]/5.,_stack(s["energy"],s["alive"],tx,dt))
        rel = x[:,:,None] - x[:,None,:]
        geometry = _cat(rel,v[:,:,None]-v[:,None,:],
                        _stack(rel.norm(dim=-1),s["los_mat"]))
        node = self.node(inputs)
        for layer in self.attention:
            node = layer(node,geometry)
        nh = self.memory(node.flatten(0,1),nh)
        node = nh.view(b,n,256)
        motion = self.motion(node)
        logits = dict(alive=_score(s["alive"],motion[...,7]),
                      los_mat=_score(s["los_mat"],self.visible(geometry).squeeze(-1)))
        out = dict(pos=x+.001*motion[...,:3], vel=v+.1*motion[...,3:6],
                   energy=s["energy"]+.0001*motion[...,6],
                   alive=_flag(logits["alive"]), los_mat=_flag(logits["los_mat"]))

        # Neural link and allocation heads. No simplex or capacity correction.
        bw = s["bw_scale"]
        station = self.pair(node)
        pair = _cat(geometry,s["sinr_linear"],s["cap_mbps"],s["jam_power_w"],
                    station[:,:,None].expand(-1,-1,n,-1),station[:,None].expand(-1,n,-1,-1),
                    _stack(tx[:,:,None].expand(-1,-1,n),tx[:,None].expand(-1,n,-1),
                           bw[:,None,None].expand(-1,n,n),out["los_mat"]))
        edge = self.edges(pair)
        sinr,cap,jam,link = self.edge_out(edge).chunk(4,-1)
        logits["link"] = _score((s["cap_mbps"]>0).float(),link)
        out["sinr_linear"] = (s["sinr_linear"]+.08*sinr).clamp(0.,2.)
        out["jam_power_w"] = (s["jam_power_w"]+.06*jam).clamp(0.,2.)
        out["cap_mbps"] = F.relu(s["cap_mbps"]+.15*cap)*_flag(logits["link"])
        global_out = self.global_head(_cat(node.mean(1),bw[:,None]))
        logits["change"] = global_out[:,1]
        out["bw_scale"] = bw+global_out[:,0]*_flag(logits["change"])
        req = a["slice_w_req"]
        alloc = _stack(s["slice_w"], req, cfg["membership"].transpose(1,2),
                       req.sum(-1,keepdim=True).expand_as(req),
                       req.amax(-1,keepdim=True).expand_as(req),tx[...,None].expand_as(req))
        out["slice_w"] = F.relu(s["slice_w"]+self.alloc(alloc).squeeze(-1))

        # Same-band flows on each ordered pair share an aggregate message.
        src,dst,sub,k,stage = (cfg[key].long() for key in
                               ("src_node","dst_node","subnet_id","link_type","stage_idx"))
        r = torch.arange(b,device=x.device)[:,None]
        group = (src*n+dst)*3+k
        arrival,limit = cfg["arrival_rate_mbps"]/8.,a["flow_rate_req"]/8.
        demand = _stack(arrival,limit,s["queue_mb"],cfg["priority_weight"],torch.ones_like(limit))
        competition = _pool(demand,group,3*n*n)[r,group]
        features = _stack(*(s[key] for key in FLOW_STATE),arrival,cfg["min_rate_mbps"]/4.,
                          cfg["max_delay_ms"]/200.,cfg["max_plr"],cfg["priority_weight"],
                          cfg["is_critical"],limit,s["slice_w"][r,src,sub],
                          out["slice_w"][r,src,sub],req[r,src,sub],
                          *(out[key][r,src,dst,k] for key in ("cap_mbps","sinr_linear","jam_power_w")),
                          s["flow_band"]/2.,stage.float()/4.)
        codes = (k[...,None]==torch.arange(3,device=x.device)).float()
        stations = self.station(node)
        flow = _cat(features,codes,competition,stations[r,src],stations[r,dst],edge[r,src,dst])
        fh = self.temporal(self.flow(flow).flatten(0,1),fh)
        latent = fh.view(b,-1,224)
        service = self.service(_cat(flow,latent))
        out["queue_mb"] = (s["queue_mb"]+.3*service[...,0]).clamp(0.,1.)
        out["drop_mb"] = F.relu(service[...,1])
        out["flow_rate_mbps"] = F.relu(arrival+service[...,2])
        out["flow_delay_ms"] = service[...,3].sigmoid()
        out["flow_plr"] = service[...,4].sigmoid()
        out["flow_aoi_s"] = service[...,5].sigmoid()
        logits["flow_sla_ok"],logits["flow_delivered"] = service[...,6],service[...,7]
        logits["flow_band"] = service[...,8:] + 3.*codes
        out["flow_band"] = logits["flow_band"].argmax(-1).float()
        for name in ("flow_sla_ok","flow_delivered"):
            out[name] = _flag(logits[name])

        # Reduce per-stage flow messages, then read directed parent progress.
        index = sub*5+stage
        messages = _cat(self.message(latent),_stack(out["flow_sla_ok"],out["flow_delivered"],
                         out["flow_aoi_s"],out["flow_plr"],torch.ones_like(arrival)))
        pooled = _pool(messages,index,m*5).view(b,m,5,-1)
        prev = s["dag_progress"]
        deps = cfg["parents"]
        stage_input = _cat(pooled, deps, _stack(prev,(deps@prev[...,None]).squeeze(-1),
                          cfg["stage_step_rate"][...,None].expand_as(prev),
                          s["subnet_closed"][...,None].expand_as(prev)))
        stages = self.stage(stage_input)
        logits["advance"] = self.progress(stages).squeeze(-1)
        out["dag_progress"] = (prev+cfg["stage_step_rate"][...,None]*_flag(logits["advance"])).clamp(0.,1.)
        final = self.finish(_cat(stages.flatten(2),prev,_stack(s["subnet_closed"],s["subnet_lct_s"])))
        logits["subnet_closed"] = _score(s["subnet_closed"],final[...,0])
        closed = _flag(logits["subnet_closed"])
        out["subnet_closed"] = closed
        out["subnet_lct_s"] = torch.where(closed.bool(),torch.where(s["subnet_closed"].bool(),
                                        s["subnet_lct_s"],final[...,1].sigmoid()),-.02)
        logits["lct"] = final[...,1]
        logits["bw_delta"] = global_out[:,0]
        return out, (nh,fh), logits


def _check(data, shapes):
    if set(data) != set(shapes):
        raise ValueError("Unexpected public field roster")
    for key, shape in shapes.items():
        v = np.asarray(data[key])
        if v.shape != shape or v.dtype.kind not in "biuf" or not np.isfinite(v).all():
            raise ValueError(f"Invalid public tensor {key}")


def validate(state, action, cfg):
    if set(cfg) not in (PUBLIC, PUBLIC | {"terrain_peaks", "bg_load_factor"}):
        raise ValueError("Unexpected configuration fields")
    n,m,f = (int(cfg[k]) for k in ("n_nodes","n_subnets","n_flows"))
    if (n not in (32,64,128) or not 6 <= m <= 10 or f < 100 or cfg["dt_s"] not in (.5,1.)):
        raise ValueError("Bad public dimensions")
    shapes = dict.fromkeys(FLOW_STATE+("flow_band",),(f,))
    shapes.update(pos=(n,3),vel=(n,3),energy=(n,),alive=(n,),los_mat=(n,n),bw_scale=(),
                  sinr_linear=(n,n,3),cap_mbps=(n,n,3),jam_power_w=(n,n,3),slice_w=(n,m),
                  dag_progress=(m,5),subnet_closed=(m,),subnet_lct_s=(m,))
    _check(state,shapes)
    _check(action,dict(accel=(n,3),tx_power_scale=(n,),slice_w_req=(n,m),flow_rate_req=(f,)))
    _check(cfg,dict.fromkeys(set(cfg)-PUBLIC | SCALARS,()) | dict.fromkeys(FLOW,(f,)) |
           dict(membership=(m,n),parents=(m,5,5),stage_step_rate=(m,)))
    for key, upper in (("src_node",n),("dst_node",n),("subnet_id",m),("link_type",3),("stage_idx",5)):
        ids = np.asarray(cfg[key])
        if ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= upper).any():
            raise ValueError(f"Invalid association {key}")
    if np.any(np.asarray(action["flow_rate_req"]) <= 0):
        raise ValueError("Positive rate caps required")


class B5:
    """One rollout per adapter. Reset recurrent state before the next episode."""
    def __init__(self, model: STGAT, device="cpu"):
        self.model = model.to(device).eval()
        self.device = device
        self.reset()

    @classmethod
    def load(cls, checkpoint: Path, device="cpu"):
        net = STGAT()
        net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        return cls(net,device)

    def reset(self):
        self._memory = None

    @torch.inference_mode()
    def step(self, old_state, action, cfg):
        validate(old_state,action,cfg)

        def pack(block):
            return tensor({k: np.array(v,copy=True)[None] for k,v in block.items()}, self.device)

        x, memory, _ = self.model(normalize(pack(old_state)),pack(action),pack(cfg),self._memory)
        result = {}
        for k, v in decode(x).items():
            dtype = bool if k in BOOL else np.int64 if k == "flow_band" else np.float64
            result[k] = np.asarray(v[0].cpu().numpy(),dtype=dtype)
            if not np.isfinite(result[k]).all():
                raise ArithmeticError(f"Nonfinite B5 output: {k}")
        self._memory = memory
        return result
