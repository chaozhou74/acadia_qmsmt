"""A pin on one execution of a nested construct changes that execution only.

The pin key ``(first block, depth, outer)`` names one execution: ``outer`` holds the passes of
the loops around it, as each drawn box reports in ``branch_regions`` (``info["outer"]``). The
construct key ``(first block, depth)`` pins every execution; a one-execution pin wins over it.

1. nested_cool_n (2 outer passes of a 2-pass do-while inner loop): every execution of the inner
   loop is numbered from pass 0 and recorded with its own outer pass; pinning the 2nd execution
   to 1 pass changes only it; a construct pin of 3 changes the rest; clearing restores.
2. test_in_loop_true (a taken test inside a counted loop): pinning one execution to "skipped"
   drops that execution's pulse only.
No board needed.
"""
import contextlib
import io
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timing_validation as tv                                   # noqa: E402
from acadia_qmsmt.sequence_viz import plotting, trace_runtime    # noqa: E402

logging.disable(logging.WARNING)


def traced(case, **fields):
    runtime = tv.build_runtime(case, iterations=10)
    for name, value in fields.items():
        setattr(runtime, name, value)
    with contextlib.redirect_stdout(io.StringIO()):
        return trace_runtime(runtime, envelopes=False)


def executions(trace, level):
    """(outer, value) per execution of the constructs at ``level``, in program order."""
    return [e for (_first, depth), runs in trace.executions.items() if depth == level for e in runs]


# 1. a do-while loop inside a loop
trace = traced("nested_cool_n", loop_count=2, inner_loop_count=2)
assert executions(trace, 1) == [((0,), 2), ((1,), 2)], executions(trace, 1)
inner = [info for *_span, info in plotting.branch_regions(trace) if info["level"] == 2]
assert [(i["outer"], i["iteration"]) for i in inner] == [((0,), 0), ((0,), 1), ((1,), 0), ((1,), 1)], inner
key = inner[0]["key"]
trace.loop_counts[(*key, (1,))] = 1
trace.relayout()
assert executions(trace, 1) == [((0,), 2), ((1,), 1)], executions(trace, 1)
trace.loop_counts[key] = 3
trace.relayout()
assert executions(trace, 1) == [((0,), 3), ((1,), 1)], executions(trace, 1)
trace.loop_counts.clear()
trace.relayout()
assert executions(trace, 1) == [((0,), 2), ((1,), 2)], executions(trace, 1)
print("PASS 1 do-while inside a loop: each execution numbered from 0 with its outer pass; one "
      "execution pinned alone, the construct pin for the rest, cleared back")

# 2. a test inside a loop
trace = traced("test_in_loop_true")
runs = executions(trace, 1)
assert len(runs) >= 2 and all(value is True for _outer, value in runs), runs
pulses = len([c for c in trace.commands if c.pulse])
second = runs[1][0]
key = next(info["key"] for *_span, info in plotting.branch_regions(trace) if info["level"] == 2)
trace.path_choices[(*key, second)] = False
trace.relayout()
after = executions(trace, 1)
assert [value for _outer, value in after] == [True, False] + [True] * (len(runs) - 2), after
assert len([c for c in trace.commands if c.pulse]) == pulses - 1
print(f"PASS 2 test inside a loop: execution {second} pinned to skipped drops its one pulse "
      f"({pulses} -> {pulses - 1}), the other {len(runs) - 1} still run")
