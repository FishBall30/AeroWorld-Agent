import numpy as np

QOS_ARM = "AW-QoS-Risk"

FADE_ARMS = ("FixedH4-NoConf", "FixedH4-Conf", "AdaptH-NoConf", "AdaptH-Conf")

QOS_CLASSES = ("URLLC", "mMTC", "eMBB")

def _relay_check(ok, reason):
    if not ok:
        raise ValueError(reason)

def _airtime_project(src, band, rate, cap, nodes):
    """Scale simultaneous reservations by transmitter and band, separately per plan."""
    src, band, rate, cap = np.broadcast_arrays(src, band, rate, cap)
    if (rate.ndim not in (1, 2) or not np.isfinite([rate, cap]).all()
            or np.any((rate < 0) | (cap < rate - 1e-9) | ((cap <= 0) & (rate > 0)))
            or np.any((src < 0) | (src >= nodes) | (band < 0) | (band > 2))):
        raise ValueError("Invalid reservation or transmitter")
    group = 3 * src + band
    if rate.ndim == 2:
        group = group + 3 * nodes * np.arange(len(rate))[:, None]
    fractions = np.divide(rate, cap, out=np.zeros_like(rate, dtype=float), where=cap > 0)
    theta = np.bincount(group.ravel(), weights=fractions.ravel())
    return rate / np.maximum(1., theta[group]), theta

def _shadow_update(state, specs, shadow_db, floor_w):
    """Apply amplitude-independent lognormal *power* shadowing before demodulation."""
    for k, link in enumerate(specs):
        bandwidth = link.bw_nom_hz * state.bw_scale
        native_noise = 4e-21 * bandwidth + state.jam_power_w[..., k]
        gamma = state.sinr_linear[..., k]
        gamma *= 10. ** (shadow_db[..., k] / 10.) * native_noise / (native_noise + floor_w)
        cap = np.minimum(np.log2(1. + gamma), link.mcs_max_bps_hz) * (bandwidth * 1e-6)
        state.cap_mbps[..., k] = np.where(gamma >= 10. ** (link.min_sinr_db / 10.), cap, 0.)
    state.jam_power_w = state.jam_power_w + floor_w

class TransmitterAirtimeRelayPlant:
    """Evaluator-only extension of the relay transaction for one-second slots.

    Start with the native physics and radio draw. Recompute *all* service,
    including direct-only slots, before committing reports, DAG and balances.
    A separate reservation and cohort implementation audits every transaction.
    """

    def __init__(self, env, *, airtime=True, fading_seed=None):
        from downstream_mpc.v3_fifo_review import Inventory
        from downstream_mpc.v3_relay_plant import RelayPlant

        _relay_check(env.dt_s == 1. and not env.extra_delay and env.state.step_t == 0,
                     "Required relay slot assumptions")
        self.env, self.airtime = env, airtime
        self.validator = RelayPlant(env)
        self.shadow = None
        if fading_seed is not None:
            self.rng = np.random.default_rng([fading_seed, env.n_flows, 606])
            self.shadow = self.rng.normal(0., 3.5, env.state.sinr_linear.shape)
        self.debt = np.zeros(env.n_flows)
        self.owner = np.full(env.n_flows, -1, dtype=np.int64)
        self.batches = [()] * env.n_flows
        self.audit = [Inventory() for _ in env.flows]
        self.fifo_differences = 0

    def step(self, action, flow_relay_node, *, visible):
        from dataclasses import replace
        from downstream_mpc.v3_fifo_review import _allocate
        from downstream_mpc.v3_relay_plant import allocate_hops, serve_fifo
        from truth_bench.links import SPEED_OF_LIGHT_MPS, flow_groups
        from truth_bench.mission_dag import step_mission
        from truth_bench.truth_perceptor import record_reports

        env = self.env
        cur, cache, f = env.state, env._flow_cache, env.n_flows
        request = self.validator._routes(flow_relay_node, visible)
        route = np.where(self.debt > 0., self.owner, request)
        routed = route >= 0
        idx = np.flatnonzero(routed)
        nxt, native = env.step(action)
        if self.shadow is not None:
            if nxt.step_t > 1:
                innovation = self.rng.normal(0., 3.5, self.shadow.shape)
                self.shadow = .7 * self.shadow + np.sqrt(1. - .7 ** 2) * innovation
            _shadow_update(nxt, env.link_specs, self.shadow, 1e-12)
        dst = np.where(routed, route, cache["dst"])
        ids = np.r_[np.arange(f), idx]
        i, j = np.r_[cache["src"], route[idx]], np.r_[dst, cache["dst"][idx]]
        k, m = nxt.flow_band[ids], cache["sub"][ids]
        cap = nxt.cap_mbps[i, j, k]
        limit = action.flow_rate_req
        req = np.minimum(cur.queue_mb + cache["arr_rate"], limit)
        req[route != request] = 0.
        demand = np.r_[req, np.minimum(req[idx] + self.debt[idx], limit[idx])]
        args = (i, j, k, m, demand, cache["prio_w"][ids], cap, action.slice_w_req)
        service = allocate_hops(*args)
        check_rate = _allocate(*args)
        scaled = 0
        if self.airtime:
            service, raw = _airtime_project(i, k, service, cap, env.n_nodes)
            occupancy = np.zeros((env.n_nodes, 3))
            np.add.at(occupancy, (i, k), np.divide(check_rate, cap,
                      out=np.zeros_like(check_rate), where=cap > 0))
            check_rate /= np.maximum(1., occupancy[i, k])
            scaled = int(np.sum(raw > 1.))
        _relay_check(np.array_equal(check_rate, service), "Independent hop allocation mismatch")
        first = service[:f]
        stock = self.debt + first
        service[f:] = np.minimum(service[f:], stock[idx])
        rate = first.copy()
        rate[idx] = service[f:]
        sl, link = flow_groups(i, j, k, m, env.n_nodes, env.n_subnets)
        _relay_check((np.bincount(link, weights=service)[link] <= cap + 1e-9).all()
                     and (np.bincount(sl, weights=service)[sl] <= cap*nxt.slice_w[i, m] + 1e-9).all(),
                     "Link or slice overrun")
        used = np.zeros((env.n_nodes, 3))
        np.add.at(used, (i, k), np.divide(service, cap, out=np.zeros_like(cap), where=cap > 0))
        c2 = float(service[k == 0].sum())
        if self.airtime:
            _relay_check(used.max() <= 1. + 1e-9 and c2 <= env.n_nodes * 20. * nxt.bw_scale + 1e-9,
                         "Per-band transmitter airtime exceeded")

        left = np.maximum(0., stock - rate)
        debt = np.where(routed & ~nxt.alive[dst], 0., np.minimum(left, env.max_queue_mb))
        source = np.maximum(0., cur.queue_mb + (cache["arr_rate"] - first))
        queue = np.minimum(source, env.max_queue_mb)
        drop = source - queue + (left - debt)
        balance = cur.queue_mb + self.debt + cache["arr_rate"] - (queue + debt + drop + rate)
        _relay_check(np.max(np.abs(balance)) <= 1e-9, "Source and relay inventory mismatch")

        distance = np.maximum(np.linalg.norm(nxt.pos[i] - nxt.pos[j], axis=1), 10.)
        prop = distance / SPEED_OF_LIGHT_MPS * 1000.
        success = 1. - .05 * np.exp(-.35 * np.maximum(nxt.sinr_linear[i, j, k], 0.))
        delay = prop[:f] + 1000. * queue / np.maximum(first, 1e-6)
        quality = success[:f].copy()
        step = nxt.step_t
        for b in np.flatnonzero((self.debt > 0.) | (debt > 0.)):
            d, q = self.audit[b].step(step, self.debt[b], first[b], rate[b], debt[b],
                                      delay[b], quality[b])
            self.batches[b], delay[b], quality[b] = serve_fifo(
                self.batches[b], step, 1., first[b], rate[b], debt[b], delay[b], quality[b])
            self.fifo_differences += int(d != delay[b] or q != quality[b])
        _relay_check(not self.fifo_differences and
                     all(abs(inv.volume() - v) <= 1e-9 for inv, v in zip(self.audit, debt, strict=True)),
                     "Independent FIFO cohort disagreement")
        delay[idx] += prop[f:] + 1000. * debt[idx] / np.maximum(rate[idx], 1e-6)
        quality[idx] *= success[f:]
        loss = np.clip(drop / np.maximum(cache["arr_rate"], 1e-9), 0., 1.)
        plr = np.where(rate > 0., np.clip(1. - (1. - loss) * quality, 0., 1.), 1.)
        draw = np.random.default_rng([env._report_seed, step, 0x414f49]).random(f)
        delivered = (rate > self.debt) & (draw >= plr)
        age = np.where(delivered, delay * 1e-3 + 1., cur.flow_aoi_s + 1.)
        sla = ((rate >= cache["min_rate"] - 1e-9) & (delay <= cache["max_delay"] + 1e-9)
               & (plr <= cache["max_plr"] + 1e-9))
        nxt.queue_mb, nxt.drop_mb, nxt.flow_rate_mbps = queue, drop, rate
        nxt.flow_delay_ms, nxt.flow_plr, nxt.flow_aoi_s = delay, plr, age
        nxt.flow_sla_ok, nxt.flow_delivered = sla, delivered
        reports = record_reports(cur, 1., nxt.flow_band, delay, delivered)
        nxt.report_history = (*cur.report_history, reports)[-env._history_slots:]
        nxt.dag_progress, nxt.subnet_closed, nxt.subnet_lct_s = step_mission(
            cur.dag_progress, cur.subnet_closed, cur.subnet_lct_s, sla & delivered, age,
            env.subnets, env.flows, step, 1., env.aoi_max_s, env._mission_plan)
        self.debt, self.owner = debt, np.where(debt > 0., route, -1)
        env.state = nxt
        extra = dict(max_theta=float(used.max()), c2_mbps=c2, scaled_groups=scaled,
                     balance_error_mb=float(np.max(np.abs(balance))), routed=int(len(idx)),
                     debt_mb=float(debt.sum()))
        metrics = replace(native, msr_all=float(sla.mean()), msr_critical=float(sla[cache["crit"]].mean()),
                          total_throughput_mbps=float(rate.sum()), active_dedicated_channels=int(sla.sum()),
                          avg_delay_ms=float(delay.mean()), avg_aoi_s=float(age.mean()),
                          mean_dag_progress=float(nxt.dag_progress.mean()),
                          subnets_closed=int(nxt.subnet_closed.sum()), extra=extra)
        return nxt.clone(), metrics

def _aci_adjustments(aci, step, peaks, sources, adaptive, conf):
    """Use the same issued ACI intervals in every arm, changing two switches only.

    No extrapolation before a finite conformal order statistic exists. Once
    calibrated, use even wide finite ranks in fixed-H arms. An adaptive arm
    uses the common safe prefix, with one-step planning on empty prefixes.
    """
    _, safe = aci.publish(step, peaks)
    active = sources[peaks[sources] > 0]
    h = int(safe[active].min()) if len(active) else 0
    depth = min(50 - step, (h or 1) if adaptive else 4)
    count = np.maximum(0, step - aci.lags[:depth])[:, None]
    rank = ((count + 1) * (aci.den - aci.alpha[:depth]) + aci.den - 1) // aci.den
    valid = (count >= 6) & (rank > 0) & (rank <= count) & (peaks > 0)
    lower = aci.lo[step - 1, :depth]
    ratio = np.ones_like(lower)
    if conf:
        np.divide(lower, peaks, out=ratio, where=valid)
        np.minimum(1., ratio, out=ratio)
    return h, ratio, int(valid.sum())

class _TieredPlanner:
    """Public point-only proposal pool and lexicographic held-action search.

    Candidates depend on settled reports, prior motion commands, traffic
    contracts and nominal arrivals alone. Model queues affect scores, never
    the common slate. Hidden terrain, fading and event timing stay in the plant.
    """

    def __init__(self, arm, initial, cfg, source, airtime):
        from downstream_mpc.wm_mpc_controller import Planner

        _relay_check(arm in (*FADE_ARMS, QOS_ARM), "Unknown tiered arm")
        self.p = Planner("full", initial, cfg, relay=True, source=source)
        self.airtime, self.arm = airtime, arm
        self.visible = self.p.visible
        self.sources = np.unique(self.p.s)
        self.config = cfg
        self.geometry = []
        self.point = []
        if arm in FADE_ARMS:
            phi = np.arange(self.p.n) * (2. * np.pi / self.p.n)
            self.p.accel = np.column_stack((.45*np.cos(phi), .45*np.sin(phi), .12*np.cos(2*phi)))

    def _point_path(self, receipt, depth):
        from agents.v3.slot_worker import free_radio, turn_velocity, motion_bounds
        from scipy.spatial.distance import cdist

        p = self.p
        while len(self.point) < p.t + depth:
            prev = p.state
            vel = turn_velocity(prev["vel"], p.accel)
            box = motion_bounds()
            pos = np.clip(prev["pos"] + vel, box["pos_lo"], box["pos_hi"])
            energy = np.maximum(0., prev["energy"] - p.program["draw"] * prev["alive"])
            live = prev["alive"] & (energy > 0.)
            p.state = dict(pos=pos, vel=vel, energy=energy, alive=live, los_mat=prev["los_mat"])
            cap = free_radio(pos, live, prev["los_mat"], p.tx, p.s, p.d, p.k)["free_cap"]
            self.point.append(cap)
            self.geometry.append(cdist(pos, pos))
        path = np.stack(self.point[p.t:p.t+depth])
        if receipt is not None:
            links = receipt[1]
            eta = float(np.clip(links.max()/20., .15, 1.))
            live = np.any(links > 0., axis=1)
            path *= eta
            path[..., 0] = np.minimum(path[..., 0], links)
            if eta < .30:
                dist = np.stack(self.geometry[p.t:p.t+depth])
                path[..., 1:] *= ((dist <= 2200.) / (1. + (dist / 2200.)**2))[..., None]
            path *= (live[:, None] & live[None, :])[None, ..., None]
        return path

    def _candidates(self, cap):
        p = self.p
        direct = cap[p.s, p.d]
        fastest = direct.argmax(axis=1)
        control = np.where((p.k < 2) & (direct[:, 0] >= p.arr), 0, fastest)
        # Two-hop alternatives must use a visible first relay and the same
        # band on both hops. Prefer an existing tenant and excess capacity.
        bottleneck = np.minimum(cap[p.s], cap[:, p.d].transpose(1, 0, 2))
        bottleneck *= self.visible[p.s, :, None]
        bottleneck[p.idx, p.s] = bottleneck[p.idx, p.d] = 0.
        merit = bottleneck * (1. + p.base[:, p.sub].T[..., None])
        via = np.argsort(-merit, axis=1, kind="stable")[:, :3]
        choices = {}
        for bands, backup, margin in ((control, True, 1.), (fastest, True, 1.),
                                      (control, False, 1.), (control, True, .85),
                                      (fastest, True, .80)):
            primary = direct[p.idx, bands]
            cost = p.arr / np.maximum(primary * p.prio, 1e-12)
            order = np.lexsort((cost, p.k))
            quota = np.zeros_like(p.base)
            rem = np.ones(p.n)
            free = np.ones((p.n, 3))
            booked = np.zeros((p.n, p.n, 3, p.m))
            band, relay, limits = bands.copy(), p.direct.copy(), np.zeros_like(p.arr)

            def grant(a, b, k, mid, tenant, load):
                hops = ((a, b),) if mid < 0 else ((a, mid), (mid, b))
                reserve = []
                for src, dst in hops:
                    capacity = cap[src, dst, k] * margin
                    if capacity < load:
                        return False
                    frac = load / capacity
                    extra = max(0., booked[src, dst, k, tenant] + frac - quota[src, tenant])
                    if extra > rem[src] or (self.airtime and frac > free[src, k]):
                        return False
                    reserve.append((src, dst, frac, extra))
                for src, dst, frac, extra in reserve:
                    booked[src, dst, k, tenant] += frac
                    quota[src, tenant] += extra
                    rem[src] -= extra
                    free[src, k] -= frac
                return True

            for b in order.tolist():
                i, j, tenant, load = p.s[b], p.d[b], p.sub[b], p.arr[b]
                k = bands[b]
                if grant(i, j, k, -1, tenant, load):
                    limits[b] = p.cap_limit[b]
                    continue
                if not backup:
                    continue
                for alt in dict.fromkeys((k, fastest[b], 0, 2, 1)):
                    if alt != k and grant(i, j, alt, -1, tenant, load):
                        limits[b], band[b] = p.cap_limit[b], alt
                        break
                    for mid in via[b, :, alt]:
                        if bottleneck[b, mid, alt] >= load and grant(i, j, alt, mid, tenant, load):
                            relay[b], limits[b], band[b] = mid, p.cap_limit[b], alt
                            break
                    if limits[b]:
                        break
            quota /= np.maximum(quota.sum(axis=1, keepdims=True), 1e-12)
            # A backlog on a shared path must not displace a protected flow.
            dest = np.where(relay >= 0, relay, p.d)
            key = (p.s*p.n + dest)*3 + band
            group = np.bincount(key, weights=p.arr*(limits > 0))[key]
            sharing = group > p.arr + 1e-9
            share = cap[p.s, dest, band] * p.arr / np.maximum(group, 1e-12)
            limits[sharing] = np.minimum(limits[sharing], share[sharing])
            plan = quota, band, relay, limits
            choices.setdefault(tuple(x.tobytes() for x in plan), plan)
        return tuple(np.stack(x) for x in zip(*choices.values(), strict=True))

    def _lexicographic(self, plans, path):
        from downstream_mpc.v3_relay_plant import prepare_hops

        p = self.p
        quota, bands, request, limits = plans
        nplans = len(quota)
        queue, debt, owner = p.queue, p.debt, p.owner
        # A separate column per SLA class precludes any lower-tier exchange.
        counts = np.zeros((nplans, 3), dtype=int)
        clearance = np.zeros(nplans)
        band = np.tile(bands, (1, 2))
        prev_route = None
        for j, cap in enumerate(path):
            via = np.where(debt > 0., owner, request)
            if prev_route is None or not np.array_equal(prev_route, via):
                hop = np.where(via >= 0, via, p.d)
                src = np.concatenate((np.broadcast_to(p.s, hop.shape), hop), axis=1)
                dst = np.concatenate((hop, np.broadcast_to(p.d, hop.shape)), axis=1)
                project = prepare_hops(src, dst, band, np.tile(p.sub, 2), np.tile(p.prio, 2), quota)
                prev_route = via
            offered = np.where(via == request, np.minimum(queue + p.arr, limits), 0.)
            onward = np.where(via >= 0, np.minimum(offered + debt, limits), 0.)
            capacity = cap[src, dst, band]
            rates = project(np.concatenate((offered, onward), axis=1), capacity)
            if self.airtime:
                rates, _ = _airtime_project(src, band, rates, capacity, p.n)
            first = rates[:, :p.f]
            served = np.where(via >= 0, np.minimum(first + debt, rates[:, p.f:]), first)
            source = np.maximum(0., queue + p.arr - first)
            stock = np.maximum(0., debt + first - served)
            queue, debt = np.minimum(20., source), np.minimum(20., stock)
            owner = np.where(debt > 0., via, -1)
            if j == 0:
                initial = queue, debt, owner
            delay = (p.program["prop"] * (1 + (via >= 0))
                     + 1000.*queue / np.maximum(first, 1e-6)
                     + 1000.*debt / np.maximum(served, 1e-6))
            loss = ((source - queue) + (stock - debt)) / p.arr
            good = ((served >= p.cfg["min_rate_mbps"] - 1e-9)
                    & (delay <= p.cfg["max_delay_ms"]) & (loss <= p.cfg["max_plr"]))
            for k in range(3):
                counts[:, k] += good[:, p.k == k].sum(axis=1)
            clearance += (served / p.arr).sum(axis=1)
        ix = int(np.lexsort((-clearance, -counts[:, 2], -counts[:, 1], -counts[:, 0]))[0])
        p.queue, p.debt, p.owner = (x[ix].copy() for x in initial)
        return ix

    def decide(self, receipt):
        from downstream_mpc.wm_mpc_controller import _hash_fields
        from truth_bench.state_types import JointAction

        p = self.p
        conf = self.arm == QOS_ARM or self.arm.endswith("-Conf")
        adaptive = self.arm == QOS_ARM or self.arm.startswith("Adapt")
        _relay_check((p.t == 0) == (receipt is None), "Missing previous settlement")
        if receipt is None:
            h, valid, supported = 0, 0, 0
            rho = np.ones((1 if adaptive else 4, p.n))
        else:
            step, links = receipt
            _relay_check(step == p.t, "Out-of-order receipt")
            self.visible = links > 0
            peaks = links.max(axis=1) / 20.
            h, rho, valid = _aci_adjustments(p.intervals, step, peaks, self.sources, adaptive, conf)
            supported = int(np.sum(peaks > 0.)) * len(rho)
        path = self._point_path(receipt, len(rho))
        plans = self._candidates(path[0])
        ix = self._lexicographic(plans, path*rho[..., None, None])
        quota, band, via, limits = (x[ix] for x in plans)
        act = JointAction(p.accel, quota, p.tx, flow_link_override=band, flow_rate_req=limits)
        p.t += 1
        log = dict(h_safe=h, depth=len(rho), supported=supported, calibrated=valid,
                   partial=int(np.sum((rho > 0.) & (rho < 1.))), zero=int(np.sum(rho == 0.)),
                   rho_sha256=_hash_fields(rho), candidate_sha256=_hash_fields(*plans),
                   candidates=len(plans[0]), selected=ix)
        return act, via, log

PARETO = "AW-QoS-Pareto"

MIN_FACTOR = .25

def _near_support(distance):
    return (distance <= 2450.) / (1. + (distance/3200.)**2)

def _protect_bursts(p, cap, via, bands, demand, limits, airtime, nominal):
    """Intersect both hop constraints on a single rate request per flow.

    A flow with a relay can contend on the second transmitter even when
    nobody shares its source. In each shared group reserve urgent demand
    first, then divide residual time in proportion to elastic reservations.
    """
    extra = np.flatnonzero(via >= 0)
    ids = np.r_[p.idx, extra]
    src = np.r_[p.s, via[extra]]
    dst = np.r_[np.where(via >= 0, via, p.d), p.d[extra]]
    k = bands[ids]
    physical = cap[src, dst, k]
    booked = np.divide(demand[ids], physical, out=np.zeros_like(physical),
                       where=(limits[ids] > 0) & (physical > 0))
    urgent = p.k[ids] == 0
    elastic = (~urgent) & (booked > 0)
    group = src*3 + k if airtime else (src*p.n + dst)*3 + k
    reserved = np.bincount(group, weights=urgent*booked)[group]
    rest = np.bincount(group, weights=elastic*booked)[group]
    peers = np.bincount(group, weights=elastic)[group]
    bounded = elastic & ((reserved > 0) | (peers > 1) | (nominal & (k == 0)))
    budget = np.maximum(0., 1.-reserved[bounded]) / rest[bounded]
    np.minimum.at(limits, ids[bounded], demand[ids[bounded]] * budget)
    return limits

class ParetoPlanner(_TieredPlanner):
    """Use the same settled-report clock, forecast horizon and tiered objective."""

    def _point_path(self, receipt, depth):
        # Access only the nominal geometry path, before the older distance gate.
        path = super()._point_path(None, depth)
        self.nominal = receipt is None or receipt[1].max() > 10.
        if receipt is not None:
            links = receipt[1]
            eta = float(np.clip(links.max()/20., .15, 1.))
            live = links.max(axis=1) > 0.
            path *= eta
            path[..., 0] = np.minimum(path[..., 0], links)
            if eta < .30:
                dist = np.stack(self.geometry[self.p.t:self.p.t+depth])
                path[..., 1:] *= _near_support(dist)[..., None]
            path *= (live[:, None] & live[None, :])[None, ..., None]
        return path

    def _candidates(self, point):
        p = self.p
        cap = point.copy()
        if self.nominal:
            cap[..., 0] *= MIN_FACTOR
        # Reserve the entire urgent stock on each hop. The single request
        # bounds both upstream injection and downstream service.
        urgent = p.k == 0
        load = np.where(urgent, p.arr + 1.05*p.queue + p.debt, p.arr)
        direct = cap[p.s, p.d]
        possible = np.minimum(cap[p.s], cap[:, p.d].transpose(1, 0, 2))
        possible *= self.visible[p.s, :, None]
        possible[p.idx, p.s] = possible[p.idx, p.d] = 0.
        # Favor tenant reuse, then short detours. No relay identities or
        # future availability are prescribed.
        dist = self.geometry[p.t]
        length = dist[p.s] + dist[:, p.d].T
        merit = possible * (1.+p.base[:, p.sub].T[..., None]) / (1.+length[..., None]/60000.)
        ranked = np.argsort(-merit, axis=1, kind="stable")
        choices = {}
        # Compare contract-priority order to scarce-path-first admission.
        # Cold and high-demand flows can only use relays after a receipt.
        preferred = np.lexsort((-p.prio, p.k))
        scarce = np.lexsort((-p.prio, direct[:, 0] < load, direct[:, 1:].max(1) >= load, p.k))
        for order in (preferred, scarce):
            quota, rem = np.zeros_like(p.base), np.ones(p.n)
            remaining = np.ones((p.n, 3))
            booked = np.zeros((p.n, p.n, 3, p.m))
            band, relay, limits = p.k.copy(), p.direct.copy(), np.zeros_like(p.arr)

            def reserve(i, j, k, tenant, mb, mid=-1):
                hops = ((i, j),) if mid < 0 else ((i, mid), (mid, j))
                updates = []
                for src, dst in hops:
                    capacity = cap[src, dst, k]
                    if capacity < mb:
                        return False
                    frac = mb / capacity
                    if self.airtime and frac > remaining[src, k]:
                        return False
                    key = src, dst, k, tenant
                    add = max(0., booked[key] + frac - quota[src, tenant])
                    if add > rem[src]:
                        return False
                    updates.append((key, frac, add))
                for key, frac, add in updates:
                    src = key[0]
                    booked[key] += frac
                    quota[src, tenant] += add
                    rem[src] -= add
                    remaining[src, k] -= frac
                return True

            for f in order.tolist():
                src, dst, tenant, mb = p.s[f], p.d[f], p.sub[f], load[f]
                # A two-hop C2 detour can avoid a loaded directed link but
                # cannot create time at an already saturated transmitter.
                for k in ((0, 2, 1) if p.k[f] < 2 else (2, 1)):
                    if self.airtime and mb > remaining[src, k]*cap[src, :, k].max():
                        continue
                    if not reserve(src, dst, k, tenant, mb):
                        if possible[f, :, k].max() < mb:
                            continue
                        for mid in ranked[f, :, k]:
                            if (possible[f, mid, k] >= mb
                                    and reserve(src, dst, k, tenant, mb, mid)):
                                relay[f] = mid
                                break
                        if relay[f] < 0:
                            continue
                    limits[f] = mb if urgent[f] else p.cap_limit[f]
                    band[f] = k
                    break
            quota /= np.maximum(quota.sum(axis=1, keepdims=True), 1e-12)
            _protect_bursts(p, cap, relay, band, load, limits, self.airtime, self.nominal)
            plans = quota, band, relay, limits
            choices.setdefault(tuple(x.tobytes() for x in plans), plans)
        return tuple(np.stack(x) for x in zip(*choices.values(), strict=True))

class DirectFirst(ParetoPlanner):
    """Give feasible direct broadband traffic a clearance window after URLLC."""

    def _candidates(self, point):
        p = self.p
        cap = point.copy()
        if self.nominal:
            cap[..., 0] *= MIN_FACTOR
        direct = cap[p.s, p.d]
        near = (p.k == 2) & (direct[:, 2] >= p.arr)
        urgent = p.k == 0
        tier = np.select([urgent, near, p.k == 1], [0, 1, 2], default=3)
        # For a direct high-rate link budget a full bounded queue if possible.
        # No queue estimate can reveal how much unsignalled service was lost.
        demand = np.where(urgent, p.arr + 1.05*p.queue + p.debt, p.arr)
        clearance = np.minimum(p.cap_limit, direct[:, 2])
        possible = np.minimum(cap[p.s], cap[:, p.d].transpose(1, 0, 2))
        possible *= self.visible[p.s, :, None]
        possible[p.idx, p.s] = possible[p.idx, p.d] = 0.
        dist = self.geometry[p.t]
        length = dist[p.s] + dist[:, p.d].T
        merit = possible * (1.+p.base[:, p.sub].T[..., None]) / (1.+length[..., None]/60000.)
        ranked = np.argsort(-merit, axis=1, kind="stable")
        options = {}
        for order in (np.lexsort((-p.prio, tier)),
                      np.lexsort((-p.prio, direct[:, 0] < demand, direct[:, 1:].max(1) >= demand, tier))):
            w = np.zeros_like(p.base)
            remaining = np.ones((p.n, 3))
            free = np.ones(p.n)
            booked = np.zeros((p.n,p.n,3,p.m))
            band, via, limits = p.k.copy(), p.direct.copy(), np.zeros_like(p.arr)
            load = demand.copy()

            def grant(f, k, mid=-1):
                i, j, m = p.s[f], p.d[f], p.sub[f]
                hops = ((i,j),) if mid < 0 else ((i,mid),(mid,j))
                mb = clearance[f] if near[f] and k == 2 and mid < 0 else demand[f]
                for a,b in hops:
                    room = min(remaining[a,k], free[a]+w[a,m]-booked[a,b,k,m])
                    mb = min(mb, room*cap[a,b,k])
                if mb < demand[f]:
                    return False
                for a,b in hops:
                    frac = mb/cap[a,b,k]
                    remaining[a,k] -= frac
                    booked[a,b,k,m] += frac
                    extra = max(0., booked[a,b,k,m]-w[a,m])
                    free[a] -= extra
                    w[a,m] += extra
                load[f], band[f], via[f] = mb, k, mid
                limits[f] = min(p.cap_limit[f], mb) if urgent[f] else p.cap_limit[f]
                return True

            for f in order.tolist():
                for k in ((0,2,1) if p.k[f] < 2 else (2,1)):
                    if grant(f,k) or (possible[f,:,k].max() >= demand[f] and any(
                            grant(f,k,mid) for mid in ranked[f,:,k] if possible[f,mid,k] >= demand[f])):
                        break
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            _protect_bursts(p, cap, via, band, load, limits, True, self.nominal)
            plans = w, band, via, limits
            options.setdefault(tuple(x.tobytes() for x in plans), plans)
        return tuple(np.stack(x) for x in zip(*options.values(), strict=True))


UNIFIED = "AW-QoS-Unified"


class UnifiedParetoPlanner(ParetoPlanner):
    """Receipt-driven lexicographic planning with residual broadband service."""

    def __init__(self, arm, initial, cfg, source, airtime):
        _relay_check(arm in (UNIFIED, QOS_ARM), "Unknown unified arm")
        super().__init__(QOS_ARM, initial, cfg, source, airtime)

    def _point_path(self, receipt, depth):
        path = _TieredPlanner._point_path(self, None, depth)
        self.nominal = receipt is None or receipt[1].max() > 10.
        if receipt is not None:
            links = receipt[1]
            eta = float(np.clip(links.max() / 20., .15, 1.))
            live = links.max(axis=1) > 0.
            path *= eta
            path[..., 0] = np.minimum(path[..., 0], links)
            if eta < .30:
                # Smooth attenuation, with zero support only at physical
                # outages. Never use private high-band observations.
                distance = np.stack(self.geometry[self.p.t:self.p.t + depth])
                path[..., 1:] /= 1. + (distance[..., None] / 3200.) ** 4
            path *= (live[:, None] & live[None, :])[None, ..., None]
        return path

    def _candidates(self, point):
        p = self.p
        cap = point.copy()
        if self.nominal:
            cap[..., 0] *= MIN_FACTOR
        direct = cap[p.s, p.d]
        broad = p.k == 2
        near = broad & (direct[:, 2] >= p.cap_limit)
        urgent = p.k == 0
        tier = np.select([urgent, near, p.k == 1], [0, 1, 2], default=3)
        # For a direct high-rate link budget a full bounded queue if possible.
        # No queue estimate can reveal how much unsignalled service was lost.
        demand = np.where(urgent, p.arr + 1.05*p.queue + p.debt, p.arr)
        clearance = np.minimum(p.cap_limit, direct[:, 2])
        possible = np.minimum(cap[p.s], cap[:, p.d].transpose(1, 0, 2))
        possible *= self.visible[p.s, :, None]
        possible[p.idx, p.s] = possible[p.idx, p.d] = 0.
        dist = self.geometry[p.t]
        length = dist[p.s] + dist[:, p.d].T
        merit = possible * (1.+p.base[:, p.sub].T[..., None]) / (1.+length[..., None]/60000.)
        ranked = np.argsort(-merit, axis=1, kind="stable")
        options = {}
        for order in (np.lexsort((-p.prio, tier)),
                      np.lexsort((-p.prio, direct[:, 0] < demand, direct[:, 1:].max(1) >= demand, tier))):
            w = np.zeros_like(p.base)
            remaining = np.ones((p.n, 3))
            free = np.ones(p.n)
            booked = np.zeros((p.n,p.n,3,p.m))
            band, via, limits = p.k.copy(), p.direct.copy(), np.zeros_like(p.arr)
            load = demand.copy()

            def grant(f, k, mid=-1):
                i, j, m = p.s[f], p.d[f], p.sub[f]
                hops = ((i,j),) if mid < 0 else ((i,mid),(mid,j))
                mb = clearance[f] if near[f] and k == 2 and mid < 0 else demand[f]
                for a,b in hops:
                    room = free[a] + w[a, m] - booked[a, b, k, m]
                    if self.airtime:
                        room = min(room, remaining[a, k])
                    mb = min(mb, room*cap[a,b,k])
                if mb < demand[f]:
                    return False
                for a,b in hops:
                    frac = mb/cap[a,b,k]
                    if self.airtime:
                        remaining[a, k] -= frac
                    booked[a,b,k,m] += frac
                    extra = max(0., booked[a,b,k,m]-w[a,m])
                    free[a] -= extra
                    w[a,m] += extra
                load[f], band[f], via[f] = mb, k, mid
                limits[f] = min(p.cap_limit[f], mb) if urgent[f] else p.cap_limit[f]
                return True

            # On the nominal path keep the fixed tenant share available
            # for a sudden bandwidth change. Never displace urgent stock.
            core = order[urgent[order]]
            for f in core.tolist():
                for k in (0, 2, 1):
                    if grant(f, k) or (possible[f, :, k].max() >= demand[f] and any(
                            grant(f, k, mid) for mid in ranked[f, :, k] if possible[f, mid, k] >= demand[f])):
                        break
            protected = broad & (direct[:, 2] > 0.)
            i, m = p.s[protected], p.sub[protected]
            floor = np.zeros_like(w)
            # A supported Sens channel at the MCS threshold can
            # carry this much traffic even after a fourfold contraction.
            from truth_bench.env import DEFAULT_LINK_SPECS
            spec = DEFAULT_LINK_SPECS[2]
            rate = MIN_FACTOR * spec.bw_nom_hz * 1e-6 * np.log2(1. + 10. ** (spec.min_sinr_db / 10.))
            need = np.zeros_like(w)
            np.add.at(need, (i, m), p.arr[protected] / rate)
            share = np.minimum(p.base, need) if self.nominal else np.zeros_like(w)
            floor[i, m] = np.maximum(0., share[i, m] - w[i, m])
            reserve = floor * np.minimum(1., np.maximum(0., free) / np.maximum(floor.sum(1), 1e-12))[:, None]
            w += reserve
            free -= reserve.sum(1)
            for f in order[~urgent[order]].tolist():
                # Preserve a direct clearance window. A speculative detour
                # cannot see the true high-band interference or relay stock.
                if broad[f]:
                    if near[f]:
                        grant(f, 2)
                    continue
                for k in (0, 1):
                    if grant(f, k) or (possible[f, :, k].max() >= demand[f] and any(
                            grant(f, k, mid) for mid in ranked[f, :, k] if possible[f, mid, k] >= demand[f])):
                        break
            _protect_bursts(p, cap, via, band, load, limits, self.airtime, self.nominal)
            # Preserve same-link priority under a backlog burst. A full
            # elastic queue would otherwise compete inside the urgent slice.
            lanes = np.zeros((p.n, p.n, 3), dtype=bool)
            stop = np.where(via < 0, p.d, via)
            lanes[p.s[urgent], stop[urgent], band[urgent]] = True
            forwarded = urgent & (via >= 0)
            lanes[via[forwarded], p.d[forwarded], band[forwarded]] = True
            collision = lanes[p.s, stop, band] | ((via >= 0) & lanes[via, p.d, band])
            guard = ~urgent & collision
            limits[guard] = np.minimum(limits[guard], load[guard])
            # Residual direct Sens requests do not draw C2 time. A tenant
            # can reuse existing weight across different directed links.
            # The plant projects actual grants, including any unexpected
            # backlog, onto the applicable physical resource constraints.
            residual = broad & (limits == 0.) & (direct[:, 2] > 0.)
            if self.airtime:
                residual &= remaining[p.s, 2] > 0.
            eligible = np.flatnonzero(residual)
            i, m = p.s[eligible], p.sub[eligible]
            request = p.cap_limit[eligible] / direct[eligible, 2]
            budget = np.maximum(0., free)
            if self.airtime:
                budget = np.minimum(budget, np.maximum(0., remaining[:, 2]))
            total = np.bincount(i, weights=request, minlength=p.n)
            np.add.at(w, (i, m), budget[i] * request / total[i])
            ready = eligible[w[i, m] > 0.]
            limits[ready] = p.cap_limit[ready]
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            plans = w, band, via, limits
            options.setdefault(tuple(x.tobytes() for x in plans), plans)
        return tuple(np.stack(x) for x in zip(*options.values(), strict=True))


REGIME = "AW-QoS-Regime"


# Keep the byte-identical historical planner above for sealed replay.
class RegimeDirectFirst(DirectFirst):
    """Preserve direct priority, enforcing sender time only on a shared radio."""

    def _candidates(self, point):
        p = self.p
        cap = point.copy()
        if self.nominal:
            cap[..., 0] *= MIN_FACTOR
        direct = cap[p.s, p.d]
        near = (p.k == 2) & (direct[:, 2] >= p.arr)
        urgent = p.k == 0
        tier = np.select([urgent, near, p.k == 1], [0, 1, 2], default=3)
        # For a direct high-rate link budget a full bounded queue if possible.
        # No queue estimate can reveal how much unsignalled service was lost.
        demand = np.where(urgent, p.arr + 1.05*p.queue + p.debt, p.arr)
        clearance = np.minimum(p.cap_limit, direct[:, 2])
        possible = np.minimum(cap[p.s], cap[:, p.d].transpose(1, 0, 2))
        possible *= self.visible[p.s, :, None]
        possible[p.idx, p.s] = possible[p.idx, p.d] = 0.
        dist = self.geometry[p.t]
        length = dist[p.s] + dist[:, p.d].T
        merit = possible * (1.+p.base[:, p.sub].T[..., None]) / (1.+length[..., None]/60000.)
        ranked = np.argsort(-merit, axis=1, kind="stable")
        options = {}
        for order in (np.lexsort((-p.prio, tier)),
                      np.lexsort((-p.prio, direct[:, 0] < demand, direct[:, 1:].max(1) >= demand, tier))):
            w = np.zeros_like(p.base)
            remaining = np.ones((p.n, 3))
            free = np.ones(p.n)
            booked = np.zeros((p.n,p.n,3,p.m))
            band, via, limits = p.k.copy(), p.direct.copy(), np.zeros_like(p.arr)
            load = demand.copy()

            def grant(f, k, mid=-1):
                i, j, m = p.s[f], p.d[f], p.sub[f]
                hops = ((i,j),) if mid < 0 else ((i,mid),(mid,j))
                mb = clearance[f] if near[f] and k == 2 and mid < 0 else demand[f]
                for a,b in hops:
                    room = free[a] + w[a, m] - booked[a, b, k, m]
                    if self.airtime:
                        room = min(room, remaining[a, k])
                    mb = min(mb, room*cap[a,b,k])
                if mb < demand[f]:
                    return False
                for a,b in hops:
                    frac = mb/cap[a,b,k]
                    if self.airtime:
                        remaining[a, k] -= frac
                    booked[a,b,k,m] += frac
                    extra = max(0., booked[a,b,k,m]-w[a,m])
                    free[a] -= extra
                    w[a,m] += extra
                load[f], band[f], via[f] = mb, k, mid
                limits[f] = min(p.cap_limit[f], mb) if urgent[f] else p.cap_limit[f]
                return True

            for f in order.tolist():
                for k in ((0,2,1) if p.k[f] < 2 else (2,1)):
                    if grant(f,k) or (possible[f,:,k].max() >= demand[f] and any(
                            grant(f,k,mid) for mid in ranked[f,:,k] if possible[f,mid,k] >= demand[f])):
                        break
            w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
            _protect_bursts(p, cap, via, band, load, limits, self.airtime, self.nominal)
            plans = w, band, via, limits
            options.setdefault(tuple(x.tobytes() for x in plans), plans)
        return tuple(np.stack(x) for x in zip(*options.values(), strict=True))
