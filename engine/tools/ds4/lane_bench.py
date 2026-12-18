#!/usr/bin/env python3
"""Drive one --lane-bench process from a script or interactive stdin."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def emit(**event):
    print(json.dumps(event, separators=(",", ":")), flush=True)


def fields(line):
    return dict(item.split("=", 1) for item in line.split()[1:])


def receive(proc):
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("benchmark engine exited before completing the command")
    return line.rstrip()


def drive(proc, prompts, commands):
    ready = receive(proc)
    if not ready.startswith("READY "):
        raise RuntimeError("missing READY from --lane-bench")
    setup = fields(ready)
    emit(event="ready", **setup)
    fly = setup.get("fly") == "1"
    reference = {}
    cpu = {}
    failed = False
    for line in commands:
        line = line.strip()
        if line == "QUIT":
            break
        if not line or line.startswith("#"):
            continue
        if line.split()[0] == "CPU":
            args = line.split()[1:]
            if len(args) != 2 or any(x not in ("0", "1") for x in args):
                emit(event="error", reason="expected CPU iq1_lut iq2_fast (0/1)")
                return 1
            proc.stdin.write(line + "\n")
            proc.stdin.flush()
            reply = receive(proc)
            cpu = dict(iq1_lut=args[0], iq2_fast=args[1])
            if not reply.startswith("CPU ") or fields(reply) != cpu:
                emit(event="error", reason=reply)
                return 1
            emit(event="CPU", **cpu)
            continue
        try:
            verb, index, length, confidence, modes = line.split()
            index, length = int(index), int(length)
            modes = [(int(x[:-1]), x[-1]) if x.endswith(("e", "g")) else (int(x), "")
                     for x in modes.split(",")]
            if verb not in ("SOLO", "PAIR") or not 1 <= index <= len(prompts):
                raise ValueError("invalid test or prompt")
        except ValueError as exc:
            emit(event="error", reason=str(exc))
            failed = True
            continue
        key = (verb, index, length, confidence if fly else None)
        for mode, suffix in modes:
            extra = " eager" if suffix == "e" else ""
            proc.stdin.write(f"{verb} {mode} {length} {confidence} {prompts[index - 1]}{extra}\n")
            proc.stdin.flush()
            ids, drafts, details, metrics = [], [], [], {}
            while True:
                result = receive(proc)
                if result.startswith("ERROR "):
                    emit(event="error", reason=result)
                    failed = True
                    break
                if result.startswith("IDS "):
                    ids.append(result)
                elif result.startswith("FLY_IDS "):
                    drafts.append(result)
                elif result.startswith("SOLO "):
                    metrics = fields(result)
                elif result.startswith("DONE "):
                    if len(ids) != (2 if verb == "PAIR" else 1) or (verb == "SOLO" and not metrics):
                        raise RuntimeError("incomplete engine result")
                    if len(drafts) != (6 if fly and verb == "PAIR" else 0):
                        raise RuntimeError("incomplete FLy result")
                    same = reference.setdefault(key, (ids, drafts)) == (ids, drafts)
                    counters = fields(result)
                    if int(counters["min_rows"]) != mode:
                        raise RuntimeError("wrong planner mode")
                    splits = int(counters["solo_splits"]) + int(counters["pair_splits"])
                    if bool(int(counters.get("eager", 0))) != (suffix == "e"):
                        raise RuntimeError("wrong graph control")
                    launches = int(counters.get("graph_launches", 0))
                    hits = int(counters.get("pair_replays" if verb == "PAIR" else "replays", 0))
                    covered = (not suffix or (splits > 0 and
                               (launches == 0 if suffix == "e" else launches > 0 and hits > 0)))
                    failed |= not same or not covered or (mode == 0 and (splits != 0 or launches != 0))
                    emit(event=verb, prompt_id=index, limit=length, confidence=confidence,
                         same=same, covered=covered, details=details, **cpu, **counters, **metrics)
                    break
                else:
                    details.append(result)
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path, help="one CSV of token IDs per line")
    parser.add_argument("engine", nargs=argparse.REMAINDER, help="engine invocation including --lane-bench")
    args = parser.parse_args()
    prompts = args.prompts.read_text().splitlines()
    if not args.engine or not prompts:
        parser.error("prompts and engine command required")
    with subprocess.Popen(args.engine, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            status = drive(proc, prompts, sys.stdin)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
        finally:
            proc.stdin.close()
        return proc.wait() or status


if __name__ == "__main__":
    sys.exit(main())
