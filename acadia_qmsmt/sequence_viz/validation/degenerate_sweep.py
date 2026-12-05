"""Every loopback case with its shape parameters at their edge values, traced off the board.

A count of zero removes a construct, one pulse removes an adjacency, one block removes every
boundary; repeat_until_op at loop_count = 0 hangs the board (its counter never comes back to 0).
For each case and each value in EDGES that changes the case's trace:

* the trace must not raise and must place at least one block (a value acadia itself refuses to
  compile, e.g. an empty synchronizer, is reported as REJECTED, not as a fault);
* the drawing must not raise, and every construct whose body ran must have a box (a tab);
* a run that never ends (stopped at the block limit) and the emulator's problems (a wrapped
  length field, a full descriptor FIFO, ...) are reported: they are true statements about the
  sequence, not viewer faults.

A value that leaves the trace unchanged is a parameter the case does not use and is skipped.
Exits 1 on a viewer fault. No board needed.

    python degenerate_sweep.py [CASE ...]
"""
import sys
import logging
import contextlib
import io
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timing_validation as tv                                   # noqa: E402
from loopback_timing_cases import CASES                          # noqa: E402
from acadia_qmsmt.sequence_viz import plotting, trace_runtime    # noqa: E402

EDGES = {
    "loop_count": (0, 1),
    "inner_loop_count": (0, 1),
    "n_blocks": (1, 2),
    "chain_tests": (0, 1),
    "chain_body": (0, 1),
    "join_cycles": (0, 1),
    "count_rounds": (0, 1),
    "count_cycles": (0, 1),
    "train_pairs": (0, 1),
    "xeb_depth": (0, 1),
    "fifo_pairs": (0, 1),
    "fuzz_steps": (1, 2),
    "rb_num_pulses": (1, 2),
    "test_register_value": (0, 1),
}
FAULTS = ("TRACE RAISED", "EMPTY", "DRAW RAISED", "NO BOX")


def trace_case(case, **fields):
    runtime = tv.build_runtime(case, iterations=10)
    for name, value in fields.items():
        setattr(runtime, name, value)
    with contextlib.redirect_stdout(io.StringIO()):
        return trace_runtime(runtime, envelopes=False)


def shape(trace):
    return (tuple((p.index, p.start, p.stop) for p in trace.placements),
            tuple((c.channel, c.start, c.length) for c in trace.commands))


def verdict(trace):
    """(status, detail) of one traced combination."""
    if not (trace.placements or trace.blocks):
        return "EMPTY", "no block placed"
    try:
        figure, axes = plt.subplots(figsize=(10, 5))
        plotting.draw(axes, trace)
        regions = plotting.branch_regions(trace)
        plt.close(figure)
    except Exception as exc:                                     # noqa: BLE001
        plt.close("all")
        return "DRAW RAISED", f"{type(exc).__name__}: {exc}"
    boxed = {info.get("key") for _start, _stop, _context, info in regions}
    missing = [e["key"] for e in trace.control_flow_summary()
               if e.get("reached", True) and e.get("taken") is not False and e.get("count") != 0
               and e["key"] not in boxed]
    if missing:
        return "NO BOX", f"{len(missing)} reached construct(s) without a box: {missing[:3]}"
    if trace.capped:
        return "NEVER ENDS", "stopped at the block limit: the board would not finish"
    if trace.problems:
        return "PROBLEM", trace.problems[0][:150]
    return "ok", f"{len(trace.placements)} placements, {len(regions)} boxes"


def raised(exc):
    """(status, detail) of a trace that raised: REJECTED when acadia's own code raised it."""
    where = traceback.extract_tb(exc.__traceback__)[-1].filename
    status = "REJECTED" if "/acadia/" in where and "sequence_viz" not in where else "TRACE RAISED"
    return status, f"{type(exc).__name__}: {str(exc)[:150]}"


def main():
    logging.disable(logging.WARNING)
    cases = sys.argv[1:] or list(CASES)
    counts, findings = {}, []
    for case in cases:
        try:
            baseline = shape(trace_case(case))
        except Exception as exc:                                 # noqa: BLE001
            status, detail = raised(exc)
            findings.append((case, "-", "-", status, detail))
            counts[status] = counts.get(status, 0) + 1
            print(f"  {case}: {status} -- {detail}", flush=True)
            continue
        for field, values in EDGES.items():
            for value in values:
                try:
                    trace = trace_case(case, **{field: value})
                except Exception as exc:                         # noqa: BLE001
                    status, detail = raised(exc)
                else:
                    if shape(trace) == baseline:
                        continue                                 # the case does not use it
                    status, detail = verdict(trace)
                counts[status] = counts.get(status, 0) + 1
                if status != "ok":
                    findings.append((case, field, value, status, detail))
                    print(f"  {case}.{field}={value}: {status} -- {detail}", flush=True)
    print(f"\n{sum(counts.values())} edge combinations that change a trace, over {len(cases)} cases")
    for status, count in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"   {status:13s} {count}")
    faults = [f for f in findings if f[3] in FAULTS]
    print(f"{'FAILED' if faults else 'PASSED'}: {len(faults)} viewer fault(s); "
          f"{len(findings) - len(faults)} reports about the sequence itself")
    return 1 if faults else 0


if __name__ == "__main__":
    raise SystemExit(main())
