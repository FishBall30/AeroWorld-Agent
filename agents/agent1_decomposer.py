"""Decompose public descriptions under explicit evidence and graph constraints."""
from __future__ import annotations

import json
from typing import Annotated, Literal

import networkx as nx
from pydantic import Field, model_validator
import yaml

from agents.contracts import (CONTRACT_IDS, CausalDAGSpec, ContractID, Edge, FormalContractSpec,
                              canonical_dag, make_contracts)
from agents.public_context import context_facts
from agents.records import DEFAULT_LOG, ROOT, Strict, append_message, digest
from llm_backend.client import InvalidModelOutput, UnifiedLLMClient

Positive = Annotated[float, Field(gt=0)]
Scale = Annotated[float, Field(ge=.15, le=1.)]
Ratio = Annotated[float, Field(ge=0., le=1.)]
Nodes = Annotated[int, Field(ge=32, le=128)]
Subnets = Annotated[int, Field(ge=6, le=10)]
Flows = Annotated[int, Field(ge=100)]
BANDS = ("C2", "Coop", "Sens")


class PublicMeta(Strict):
    n_nodes: Nodes
    n_subnets: Subnets
    n_flows: Flows
    dt_s: Positive
    horizon: int = Field(gt=0)
    bg_load_factor: Ratio | None = None
    terrain_peaks: Annotated[int, Field(ge=0)] | None = None
    bw_scale_min: Scale | None = None
    max_queue_mb: Positive = 20.
    sla_window_ms: Positive | None = None
    causal_dag: list[Edge] | None = None

    @model_validator(mode="after")
    def domain(self):
        if self.n_nodes not in (32, 64, 128) or self.dt_s not in (.5, 1.):
            raise ValueError("Expected a primary §1 node count and time step")
        return self


class Time(Strict):
    dt_s: Positive
    horizon_steps: int = Field(gt=0)
    sla_window_ms: Positive | None


class Space(Strict):
    n_nodes: Nodes
    alt_bounds_m: tuple[float, float]
    terrain_peaks: Annotated[int, Field(ge=0)] | None


class Spectrum(Strict):
    bands_ghz: dict[str, Positive]
    bw_scale_min: Scale | None


class Waveform(Strict):
    min_sinr_db: dict[str, float]
    mcs_max_bps_hz: Positive


class Security(Strict):
    n_subnets: Subnets
    role_access_matrix: str


class Capability(Strict):
    n_dedicated_flows: Flows
    max_queue_mb: Positive
    bg_load_factor: Ratio | None


class SixDimensions(Strict):
    time: Time
    space: Space
    spectrum: Spectrum
    waveform: Waveform
    security: Security
    capability: Capability


class LinkProfile(Strict):
    bandwidth_hz: Positive
    mcs_max_bps_hz: Positive
    rho_nlos: Ratio


class Inventory(Strict):
    nodes: tuple[int, ...]
    subnets: tuple[int, ...]
    links: dict[str, LinkProfile]


class TypedMetaModel(Strict):
    scenario_id: str = Field(pattern=r"^public-[0-9a-f]{64}$")
    six_dim_spec: SixDimensions
    causal_dag: CausalDAGSpec
    z3_contracts: tuple[ContractID, ...]
    inventory: Inventory

    @property
    def formal_contracts(self) -> FormalContractSpec:
        d = self.six_dim_spec
        return make_contracts(self.causal_dag, max_queue_mb=d.capability.max_queue_mb,
                              alt_bounds_m=d.space.alt_bounds_m,
                              zero_nlos=[key for key in BANDS if self.inventory.links[key].rho_nlos == 0.],
                              n_subnets=d.security.n_subnets)

    @model_validator(mode="after")
    def references(self):
        d, inventory = self.six_dim_spec, self.inventory
        n, m = d.space.n_nodes, d.security.n_subnets
        if (n not in (32, 64, 128) or d.time.dt_s not in (.5, 1.)
                or self.z3_contracts != CONTRACT_IDS
                or d.space.alt_bounds_m[0] >= d.space.alt_bounds_m[1]
                or inventory.nodes != tuple(range(n)) or inventory.subnets != tuple(range(m))
                or d.security.role_access_matrix != f"{m}x{m}_sparse_ref"
                or any(set(mapping) != set(BANDS) for mapping in
                       (inventory.links, d.spectrum.bands_ghz, d.waveform.min_sinr_db))
                or d.waveform.mcs_max_bps_hz != max(l.mcs_max_bps_hz for l in inventory.links.values())):
            raise ValueError("Inconsistent dimensions, reference or contract list")
        return self


class Call(Strict):
    request_sha256: str
    status: Literal["verified", "conflict", "invalid"]
    cache_key: str | None = None
    hit: bool | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: float | None = None
    model: str | None = None


class SemanticMessage(Strict):
    kind: Literal["agent1"] = "agent1"
    output: TypedMetaModel
    contracts: FormalContractSpec
    text_evidence: dict[str, int | float]
    metadata_keys: list[str]
    defaults: list[str]
    missing: list[str]
    dag_repaired: bool
    extraction: Literal["verified", "evidence_fallback", "deterministic", "no_quantities"]
    attempts: list[Call]

    @model_validator(mode="after")
    def check_binding(self):
        if self.contracts != self.output.formal_contracts:
            raise ValueError("Contract parameters disagree with the public input")
        return self


def _graph(proposal):
    if proposal is None:
        return canonical_dag(), False
    graph = nx.DiGraph()
    graph.add_edges_from((e.source, e.target) for e in proposal)
    if not nx.is_directed_acyclic_graph(graph):
        # Repair once from the declared slot order. Unknown references fail before repair.
        return canonical_dag(), True
    return CausalDAGSpec.model_validate(proposal), False


def _extract(client, text, evidence):
    if not evidence:
        return "no_quantities", []
    if client is None:
        return "deterministic", []
    # Give field names but never the expected values or benchmark identifier.
    schema = dict(type="object", required=sorted(evidence), additionalProperties=False,
                  properties={key: {"type": "integer" if type(evidence[key]) is int else "number"}
                              for key in sorted(evidence)})
    calls = []
    for turn in range(2):
        instruction = ("Extract only the requested counts and ratios from the description. "
                       "Convert percentages to fractions between 0 and 1.")
        if turn:
            instruction += " Check the exact units and every stated value again."
        messages = [{"role": "system", "content": instruction}, {"role": "user", "content": text}]
        request = digest([messages, schema])
        try:
            reply = client.generate(0, messages, json_schema=schema)
        except InvalidModelOutput:
            calls.append(Call(request_sha256=request, status="invalid"))
            continue
        proposed = json.loads(reply.response_text)
        valid = proposed == evidence and all(
            type(proposed[k]) is int for k in evidence if type(evidence[k]) is int
        )
        calls.append(Call(request_sha256=request, status="verified" if valid else "conflict",
                          cache_key=reply.cache_key, hit=reply.from_cache, prompt_tokens=reply.prompt_tokens,
                          completion_tokens=reply.completion_tokens, cost_usd=reply.cost_usd,
                          latency_ms=reply.latency_ms, model=reply.model))
        if valid:
            return "verified", calls
    return "evidence_fallback", calls


class SemanticContractDecomposer:
    """The optional local model independently reads the numeric fields identified in the prose."""

    def __init__(self, *, client: UnifiedLLMClient | None = None, log_path=DEFAULT_LOG):
        self.client = client
        self.log_path = log_path
        self.profile = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf8"))["truth_bench"]
        # PyYAML treats exponent forms without an explicit sign in this file as text.
        for link in self.profile["links"].values():
            for field in ("freq_hz", "bw_nom_hz"):
                if isinstance(link[field], str):
                    link[field] = float(link[field])

    def decompose(self, context_text: str, scenario_meta: dict) -> TypedMetaModel:
        facts = context_facts(context_text)
        if type(scenario_meta) is not dict:
            raise ValueError("Use a public metadata mapping")
        if any(scenario_meta[k] != facts[k] for k in facts.keys() & scenario_meta.keys()):
            raise ValueError("Conflicting text and public metadata")
        p = self.profile
        base = dict(horizon=p["default_horizon"], dt_s=p["dt_s"], max_queue_mb=20.)
        data = PublicMeta.model_validate(base | facts | scenario_meta)
        dag, repaired = _graph(data.causal_dag)
        m = data.n_subnets
        links = p["links"]
        inventory = Inventory(nodes=tuple(range(data.n_nodes)), subnets=tuple(range(m)),
                              links={k: LinkProfile(bandwidth_hz=v["bw_nom_hz"],
                                                    mcs_max_bps_hz=v["mcs_max_bps_hz"],
                                                    rho_nlos=v["rho_nlos"]) for k, v in links.items()})
        dims = SixDimensions(
            time=Time(dt_s=data.dt_s, horizon_steps=data.horizon, sla_window_ms=data.sla_window_ms),
            space=Space(n_nodes=data.n_nodes, alt_bounds_m=tuple(p["alt_bounds_m"]), terrain_peaks=data.terrain_peaks),
            spectrum=Spectrum(bands_ghz={k: v["freq_hz"]/1.e9 for k, v in links.items()},
                              bw_scale_min=data.bw_scale_min),
            waveform=Waveform(min_sinr_db={k: v["min_sinr_db"] for k, v in links.items()},
                              mcs_max_bps_hz=max(v["mcs_max_bps_hz"] for v in links.values())),
            security=Security(n_subnets=m, role_access_matrix=f"{m}x{m}_sparse_ref"),
            capability=Capability(n_dedicated_flows=data.n_flows, max_queue_mb=data.max_queue_mb,
                                  bg_load_factor=data.bg_load_factor))
        identity = digest([context_text, dims.model_dump(mode="json"), inventory.model_dump(mode="json"),
                           dag.model_dump(mode="json", by_alias=True)])
        model = TypedMetaModel(scenario_id="public-" + identity, six_dim_spec=dims, inventory=inventory,
                               causal_dag=dag, z3_contracts=CONTRACT_IDS)
        status, calls = _extract(self.client, context_text, facts)
        message = SemanticMessage(
            output=model, contracts=model.formal_contracts, text_evidence=facts,
            metadata_keys=sorted(scenario_meta),
            defaults=sorted((base.keys() - scenario_meta.keys()) | {"alt_bounds_m", "links"}),
            missing=sorted(k for k in ("terrain_peaks", "bw_scale_min", "bg_load_factor", "sla_window_ms")
                           if getattr(data, k) is None),
            dag_repaired=repaired, extraction=status, attempts=calls)
        append_message(self.log_path, message)
        return model
