"""B5 development-only checks. No benchmark data, CUDA or external model."""
from copy import deepcopy
from dataclasses import fields

import numpy as np
import pytest
import torch

from baselines import b5_neural_blackbox_wm as net
from scripts import b5_data as data
from scripts import b5_train as train
from truth_bench import GlobalState


@pytest.fixture(scope="module")
def model():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(798114)
            yield net.STGAT()
    finally:
        torch.set_num_threads(old)


def _case(nodes=32, i=0):
    s,a,g = data.episode("validation",i,nodes=nodes,slots=2)
    return ({k:v[0] for k,v in s.items()}, {k:v[0] for k,v in a.items()}, g)


def test_disjoint_synthetic_design_and_public_associations():
    splits = {}
    for split, (_,size) in data.SPLITS.items():
        entries = [data.design(split,i) for i in range(size)]
        splits[split] = {seed for seed,_ in entries}
        assert len(splits[split]) == size and not splits[split] & {42,1024,2026}
        assert all(c["horizon"] == 50 and c["n_nodes"] == 32 and c["bw_scale_ood"] >= .35
                   and c["scenario_id"].startswith("offline-") for _,c in entries)
    assert len(splits["train"]) == 200 and not splits["train"] & splits["validation"]
    s,a,g = data.episode("train",1)
    assert set(g) == net.PUBLIC
    assert set(s) == {f.name for f in fields(GlobalState)}-{"report_history","step_t"}
    assert all(len(v)==51 for v in s.values()) and all(len(v)==50 for v in a.values())
    assert g["parents"][0,1,0] and not g["parents"][0,0,1]
    assert g["membership"][g["subnet_id"],g["src_node"]].all()
    ratios = a["flow_rate_req"]/g["arrival_rate_mbps"]
    assert .5 <= ratios.min() <= ratios.max() <= 2.
    assert s["subnet_closed"][-1].any()


@pytest.mark.parametrize("size,index", [(32,0),(64,7),(128,9)])
def test_step_all_fields_no_mutation_and_no_future_state(model,size,index):
    old, act, cfg = _case(size,index)
    before = deepcopy(old)
    wm = net.B5(model)
    output = wm.step(old,act,cfg)
    assert set(output) == set(old) and len(output) == 22
    for key,value in output.items():
        assert np.isfinite(value).all() and value.shape == np.asarray(old[key]).shape
        assert value.dtype.kind == ("b" if key in net.BOOL else "i" if key == "flow_band" else "f")
        assert np.array_equal(old[key],before[key])
    assert set(wm.step(output,act,cfg)) == set(old)
    wm.reset()
    extended = cfg | dict(terrain_peaks=4,bg_load_factor=.5)
    again = wm.step(old,act,extended)
    assert all(np.array_equal(output[k],again[k]) for k in output)


@pytest.mark.parametrize("bad", ["seed","step_t","ood_start_t","evaluator_noise","jammers",
                                   "ground_truth_cause","scenario_id","context_text","group"])
def test_reject_private_metadata(model,bad):
    old,act,cfg = _case()
    with pytest.raises(ValueError):
        net.B5(model).step(old,act,cfg | {bad: 1})


def test_reject_unknown_relationships_and_bad_shapes(model):
    s,a,g = _case()
    w = net.B5(model)
    with pytest.raises(ValueError):
        w.step(s,a,g | dict(dst_node=g["dst_node"]-128))
    with pytest.raises(ValueError):
        w.step(s,a | dict(flow_rate_req=a["flow_rate_req"][:-1]),g)
    with pytest.raises(ValueError):
        w.step(s | dict(energy=s["energy"]*np.nan),a,g)
    assert w._memory is None


def test_layers_cannot_read_downstream_state(model):
    s,a,g = _case()
    x = net.B5(model).step(s,a,g)
    y = net.B5(model).step(s | dict(dag_progress=s["dag_progress"]+1.),a,g)
    z = net.B5(model).step(s | dict(cap_mbps=s["cap_mbps"]+200.),a,g)
    for k in set(s)-{"dag_progress","subnet_closed","subnet_lct_s"}:
        assert np.array_equal(x[k],y[k])
    for k in ("pos","vel","energy","alive","los_mat"):
        assert np.array_equal(x[k],z[k])


def test_graph_messages_share_a_directed_band_and_respect_permutations(model):
    ids = torch.tensor([[1,0,1]])
    msg = torch.tensor([[[.25],[1.],[.25]]])
    assert net._pool(msg,ids,3).squeeze().tolist() == [1.,.5,0.]
    s,a,g = _case()
    x = net.B5(model).step(s,a,g)
    perm = np.arange(len(s["flow_band"]))[::-1]
    for k in (*net.FLOW_STATE,"flow_band"):
        s[k] = s[k][perm]
    for k in net.FLOW:
        g[k] = g[k][perm]
    a["flow_rate_req"] = a["flow_rate_req"][perm]
    y = net.B5(model).step(s,a,g)
    for k in net.FLOW_STATE:
        # Compare in network units before the high-gain exponential decoder.
        def units(v):
            if k in net.LOG:
                factor,scale = net.LOG[k]
                return np.log1p(factor*v)/scale
            return v
        np.testing.assert_allclose(units(x[k][perm]),units(y[k]),atol=1.e-6)


def test_one_window_gradients_checkpoint_and_free_rollout(tmp_path,model):
    network = deepcopy(model).train()
    assert 1_800_000 < sum(p.numel() for p in network.parameters()) < 2_200_000
    def tensors(block):
        return net.tensor({k:np.asarray(v)[None] for k,v in block.items()},"cpu")
    s,a,g = data.episode("train",1,slots=5)
    batch = net.normalize(tensors(s)),tensors(a),tensors(g)
    optimizer = torch.optim.AdamW(network.parameters(),lr=.0005)
    assert train.fit(network,batch,optimizer,epoch=8,steps=5) > 0.
    assert all(p.grad is not None and p.grad.isfinite().all() for p in network.parameters())
    path = tmp_path/"b5.pt"
    torch.save(network.state_dict(),path)
    restored = net.B5.load(path)
    history = []
    hook = restored.model.register_forward_hook(lambda mod, args, out: history.append(out[0]["pos"]))
    check = train.evaluate(restored.model,batch,steps=5)
    batch[0]["pos"][:,1:] += .5
    altered = train.evaluate(restored.model,batch,steps=5)
    hook.remove()
    assert check["mean"] != altered["mean"]
    assert all(torch.equal(history[t],history[t+5]) for t in range(5))
