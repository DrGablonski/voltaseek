#!/usr/bin/env python3
"""tools/ds4_lane_census.py - read a DS4_LANE_CENSUS file (src/ds4/ds4_lane_census.hpp) and report where the decode
CPU lane's time goes: by expert format, how concentrated the heat is, which experts the recode cache would pay off for
per GB of RAM, how well the current recode budget is spent, and how much RAM cold copies hold.

The lane is bound by unpacking (IQ1_S ~15-18 GB/s a socket, not DDR4's ~55), so the model is time = bytes read /
(sockets x a format's GB/s a socket), an expert's matrices read once a call whatever its token count.  The default
GB/s are offline numbers (2x Xeon E5-2699 v3, 18 threads a socket, 1-2 tokens), each in its own format's bytes -
by them a recode pays off far less than the engine's Broadwell notes on the recode cache say (iq1x 1.6x the bytes at
~1.8x the GB/s; q4x 2x the bytes at ~1.6x), so calibrate them on the box before acting on the numbers:
    numactl -N0 -m0 ds4_iq1_fast_test --bench --threads 14     (iq1_s, iq1x)
    numactl -N0 -m0 ds4_iq2_rows_test --bench --threads 14     (iq2_xxs, iq2_xs, iq2_s, q4x, q4x16)
and pass them as --bw iq1_s=15.2,iq1x=27.0,...

    python3 tools/ds4_lane_census.py census.csv [--bw fmt=GBps,...] [--sockets 2] [--budgets 0.5,1,2,3,5] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

GB = 1024 ** 3
DEFAULT_BW = {   # GB/s a socket (see the docstring)
    "iq1_s": 17.0, "iq2_xxs": 28.0, "iq2_xs": 30.0, "iq2_s": 36.0,
    "iq1x": 30.0, "q4x": 44.0, "q4x16": 45.0,
}
KIND = {0: None, 1: "q4x", 2: "iq1x", 3: "q4x16", 4: "q4x16", 5: "iq1_lut"}


@dataclass
class Layer:
    il: int
    gu_type: str
    dn_type: str
    gu_kind: int
    dn_kind: int
    gu_raw: int
    dn_raw: int
    gu_rc: int
    dn_rc: int
    lane_calls: int


@dataclass
class Expert:
    il: int
    e: int
    in_ram: bool
    rc_gu: bool
    rc_dn: bool
    prof: int
    calls: int
    rows: int
    rc_gu_calls: int
    rc_dn_calls: int
    extra: dict = field(default_factory=dict)


def parse(path: str) -> tuple[dict[int, Layer], list[Expert]]:
    layers: dict[int, Layer] = {}
    experts: list[Expert] = []
    with open(path) as f:
        head = f.readline().strip()
        if head != "# ds4 lane census v1":
            raise SystemExit(f"{path}: not a ds4 lane census v1 file")
        for n, line in enumerate(f, 2):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split(",")
            if p[0] == "L" and len(p) == 11:
                layers[int(p[1])] = Layer(int(p[1]), p[2].lower(), p[3].lower(), int(p[4]), int(p[5]),
                                          *map(int, p[6:11]))
            elif p[0] == "E" and len(p) == 11:
                v = list(map(int, p[1:]))
                experts.append(Expert(v[0], v[1], bool(v[2]), bool(v[3]), bool(v[4]), *v[5:]))
            else:
                raise SystemExit(f"{path}:{n}: unexpected record: {line}")
    return layers, experts


def ms(nbytes: float, fmt: str, bw: dict[str, float], sockets: int) -> float:
    if fmt not in bw:
        raise SystemExit(f"no GB/s for format {fmt!r}: pass --bw {fmt}=<GB/s a socket>")
    return nbytes / (sockets * bw[fmt] * 1e9) * 1e3


def analyse(layers: dict[int, Layer], experts: list[Expert], bw: dict[str, float], sockets: int,
            budgets: list[float]) -> dict:
    steps = max((l.lane_calls for l in layers.values()), default=0)
    if steps == 0:
        raise SystemExit("the census has no lane calls yet (decode with DS4_LANE_CENSUS set, then read it)")
    out: dict = {"steps": steps, "sockets": sockets, "bw": bw}

    # time and bytes by format, each role as it was served (raw or recoded)
    fmt: dict[str, dict[str, float]] = {}

    def add(name: str, calls: float, nbytes: int) -> None:
        d = fmt.setdefault(name, {"calls": 0.0, "gb": 0.0, "ms": 0.0})
        d["calls"] += calls / steps
        d["gb"] += calls * nbytes / steps / GB
        d["ms"] += calls * ms(nbytes, name, bw, sockets) / steps

    for x in experts:
        l = layers.get(x.il)
        if l is None or x.calls == 0:
            continue
        gk, dk = KIND[l.gu_kind], KIND[l.dn_kind]
        add(l.gu_type, x.calls - x.rc_gu_calls, l.gu_raw)
        if x.rc_gu_calls:
            add(gk, x.rc_gu_calls, l.gu_rc)
        add(l.dn_type, x.calls - x.rc_dn_calls, l.dn_raw)
        if x.rc_dn_calls:
            add(dk, x.rc_dn_calls, l.dn_rc)
    lane_ms = sum(d["ms"] for d in fmt.values())
    out["lane_ms_per_step"] = lane_ms
    out["formats"] = {k: dict(v, share=v["ms"] / lane_ms if lane_ms else 0.0)
                      for k, v in sorted(fmt.items(), key=lambda kv: -kv[1]["ms"])}

    # heat: how few experts carry the lane's calls
    hot = sorted((x for x in experts if x.calls), key=lambda x: -x.calls)
    total = sum(x.calls for x in hot)
    cover = {}
    for q in (0.5, 0.8, 0.95):
        acc = 0
        for i, x in enumerate(hot, 1):
            acc += x.calls
            if acc >= q * total:
                cover[f"{int(q * 100)}%"] = i
                break
    out["heat"] = {"experts_called": len(hot), "calls_per_step": total / steps, "experts_to_cover_calls": cover}

    # recode value: ms a step saved per GB of RAM, for each role not yet recoded (candidates) and each recoded (held)
    cand, held = [], []
    for x in experts:
        l = layers.get(x.il)
        if l is None:
            continue
        for role, kind, raw, rc, has, rc_calls, typ in (
                ("gu", l.gu_kind, l.gu_raw, l.gu_rc, x.rc_gu, x.rc_gu_calls, l.gu_type),
                ("dn", l.dn_kind, l.dn_raw, l.dn_rc, x.rc_dn, x.rc_dn_calls, l.dn_type)):
            if not kind or not rc:
                continue
            save_call = ms(raw, typ, bw, sockets) - ms(rc, KIND[kind], bw, sockets)
            if has:
                v = rc_calls / steps * save_call
                held.append({"il": x.il, "e": x.e, "role": role, "kind": KIND[kind], "gb": rc / GB,
                             "ms_per_step": v, "ms_per_gb": v / (rc / GB)})
            elif x.calls:
                v = x.calls / steps * save_call
                cand.append({"il": x.il, "e": x.e, "role": role, "from": typ, "kind": KIND[kind], "gb": rc / GB,
                             "ms_per_step": v, "ms_per_gb": v / (rc / GB)})
    losing = [c for c in cand if c["ms_per_step"] <= 0.0]   # (with these GB/s the recode is no faster)
    cand = sorted((c for c in cand if c["ms_per_step"] > 0.0), key=lambda c: -c["ms_per_gb"])
    held.sort(key=lambda c: c["ms_per_gb"])
    curve, gb, saved, i = [], 0.0, 0.0, 0
    for b in budgets:
        while i < len(cand) and gb + cand[i]["gb"] <= b:
            gb += cand[i]["gb"]
            saved += cand[i]["ms_per_step"]
            i += 1
        curve.append({"budget_gb": b, "used_gb": gb, "roles": i, "ms_per_step_saved": saved})
    out["recode_more"] = {"curve": curve, "top": cand[:20], "roles_that_would_not_pay": len(losing)}
    held_gb = sum(h["gb"] for h in held)
    out["recode_held"] = {"roles": len(held), "gb": held_gb,
                          "ms_per_step_saved": sum(h["ms_per_step"] for h in held),
                          "unused_gb": sum(h["gb"] for h in held if h["ms_per_step"] == 0.0),
                          "losing_gb": sum(h["gb"] for h in held if h["ms_per_step"] < 0.0),
                          "worst": held[:20]}

    # cold RAM copies: what placement could give back for recodes (an expert's raw bytes, both roles)
    cold = [x for x in experts if x.in_ram and x.calls <= 0.001 * steps]
    cold_gb = sum((layers[x.il].gu_raw + layers[x.il].dn_raw) / GB for x in cold if x.il in layers)
    out["cold_ram_copies"] = {"experts": len(cold), "gb": cold_gb, "threshold_calls_per_step": 0.001}
    return out


def report(r: dict) -> str:
    s = [f"lane census: {r['steps']} decode steps (the busiest layer's lane calls), {r['sockets']} sockets",
         f"modelled lane time: {r['lane_ms_per_step']:.2f} ms a step (bytes / GB/s; compare the anatomy line)", "",
         "by format (as served)      calls/step   GB/step   ms/step   share"]
    for k, v in r["formats"].items():
        s.append(f"  {k:<24} {v['calls']:10.1f} {v['gb']:9.3f} {v['ms']:9.2f} {v['share'] * 100:6.1f} %")
    h = r["heat"]
    s += ["", f"heat: {h['experts_called']} experts called, {h['calls_per_step']:.1f} expert calls a step; "
          + ", ".join(f"{k} of calls in the hottest {v}" for k, v in h["experts_to_cover_calls"].items())]
    s += ["", "recoding more (best ms a step per GB first):"]
    for c in r["recode_more"]["curve"]:
        s.append(f"  budget {c['budget_gb']:5.2f} GB: {c['roles']:5d} roles, {c['used_gb']:5.2f} GB, "
                 f"saves {c['ms_per_step_saved']:.2f} ms a step")
    if r["recode_more"]["roles_that_would_not_pay"]:
        s.append(f"  ({r['recode_more']['roles_that_would_not_pay']} called roles would not get faster recoded "
                 f"at these GB/s)")
    for c in r["recode_more"]["top"][:10]:
        s.append(f"    L{c['il']:<3} e{c['e']:<4} {c['role']} {c['from']}->{c['kind']:<6} {c['gb'] * 1024:6.1f} MB "
                 f"saves {c['ms_per_step']:.3f} ms/step, {c['ms_per_gb']:.2f} ms/step/GB")
    hd = r["recode_held"]
    s += ["", f"recode cache now: {hd['roles']} roles, {hd['gb']:.2f} GB, saves {hd['ms_per_step_saved']:.2f} ms a "
          f"step; {hd['unused_gb']:.2f} GB never served a call, {hd['losing_gb']:.2f} GB slower than the raw rows"]
    for c in hd["worst"][:5]:
        s.append(f"    least worth it: L{c['il']} e{c['e']} {c['role']} {c['kind']} {c['ms_per_gb']:.3f} ms/step/GB")
    cr = r["cold_ram_copies"]
    s += ["", f"cold RAM copies (<= {cr['threshold_calls_per_step']} calls a step): {cr['experts']} experts, "
          f"{cr['gb']:.2f} GB (what placement could trade for recodes)"]
    return "\n".join(s)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("census")
    ap.add_argument("--bw", default="", help="fmt=GB/s a socket, comma separated (overrides the defaults)")
    ap.add_argument("--sockets", type=int, default=2)
    ap.add_argument("--budgets", default="0.5,1,2,3,5", help="extra recode GB to price")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    bw = dict(DEFAULT_BW)
    for kv in filter(None, a.bw.split(",")):
        k, v = kv.split("=")
        bw[k.strip().lower()] = float(v)
    layers, experts = parse(a.census)
    r = analyse(layers, experts, bw, max(1, a.sockets), [float(b) for b in a.budgets.split(",")])
    print(json.dumps(r, indent=1) if a.json else report(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
