"""Offline CLI for a 32-node network, projected proof and two scheduling slots."""
import json

import yaml

from agents.records import digest
from agents.v3 import synthesis
from downstream_mpc.qos import DirectFirst, QOS_ARM, TransmitterAirtimeRelayPlant
from downstream_mpc.wm_mpc_controller import _receipt
from eval_suite import assessment, panel
from eval_suite.sla import formal
from truth_bench import AeroNetTruthEnv, SCENARIO_DIR


def program():
    params = dict(draw=82, eta_bw=1., service=.93, prop=3, queue_cost=38, loss=.05,
                  delivery=.7, buffer_cap=20., burst_alpha=0., stale_weight=0.)
    draft = synthesis.compile_slots(json.dumps(params))
    edit = {k: params[k] for k in synthesis.fields(repair=True)}
    model = synthesis.compile_slots(json.dumps(edit), parent=draft, draw=params["draw"])
    if len(model["modules"]) != 4:
        raise ValueError("Expected a four-function program")
    proof = formal(model["modules"], "single")
    if not proof["ok"]:
        raise ValueError({k: v["status"] for k, v in proof["checks"].items()})
    return dict(model, selected=digest(model["modules"]))


def run(seed=42):
    case = yaml.safe_load((SCENARIO_DIR / "A01_nominal_32uav_lowload.yaml").read_bytes())
    env = AeroNetTruthEnv(case)
    env.reset(seed=seed)
    initial, cfg = panel.start(case, seed)
    assessment._pairing(env, cfg)
    if env.n_nodes != 32:
        raise ValueError("Unexpected scenario size")
    model = program()
    controller = DirectFirst(QOS_ARM, initial, cfg, model, airtime=True)
    plant = TransmitterAirtimeRelayPlant(env)
    receipt = None
    for tick in (1, 2):
        action, via, decision = controller.decide(receipt)
        state, metrics = plant.step(action, via, visible=controller.visible)
        if (state.step_t != tick or metrics.step_t != tick or decision["candidates"] < 1
                or metrics.extra["max_theta"] > 1 + 1e-9 or plant.fifo_differences):
            raise ValueError("Invalid scheduling transaction")
        receipt = _receipt(env, tick)
    return dict(nodes=env.n_nodes, verified_functions=len(model["modules"]),
                policy="AW-QoS-Pareto-DirectFirst", slots=tick, status="ok")


if __name__ == "__main__":
    print(json.dumps(run()))
