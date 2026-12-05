"""A masked test pair selects exactly one arm, decided from the cache value.

A register loaded from the cache, then ``test((reg & 3) == 1)`` playing ``masked_true`` and
``test((reg & 3) != 1)`` playing ``masked_false``. Cache 0 / 1 / 2 / 5 must play only
masked_false / masked_true / masked_false / masked_true, both tests decided from data (not
assumed), and the skipped arm leaves no command and no hover target. Run at all four sweep points, in the order 0 1 2 3 2 1 0. No board needed.
"""
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from acadia_qmsmt import IOConfig, QMsmtRuntime
from acadia_qmsmt.sequence_viz import tracing
from acadia_qmsmt.sequence_viz.interactive import SequenceView
from acadia_qmsmt.utils import load_yaml

VALUES = (0, 1, 2, 5)
EXPECTED = ("masked_false", "masked_true", "masked_false", "masked_true")


class MaskedPair(QMsmtRuntime):
    stimulus: IOConfig

    def main(self):
        io = self.io("stimulus")
        spc = int(io._samples_per_cycle)
        pulses = {name: {"name": name, "data": np.full(cycles * spc, 0.2 + 0j)}
                  for name, cycles in (("masked_true", 6), ("masked_false", 9))}
        memories = {name: io.get_waveform_memory(p) for name, p in pulses.items()}
        cache = self.acadia.CacheArray(shape=(1,), dtype=np.dtype("<i4"))

        def sequence(a):
            reg = a.sequencer().Register()
            reg.load(cache[0])
            with a.sequencer().test((reg & 3) == 1):
                with a.channel_synchronizer():
                    a.schedule_waveform(memories["masked_true"], io.channel)
            with a.sequencer().test((reg & 3) != 1):
                with a.channel_synchronizer():
                    a.schedule_waveform(memories["masked_false"], io.channel)

        self.acadia.compile(sequence)
        self.acadia.attach()
        for p in pulses.values():
            io.load_pulse(p)
        for value in VALUES:
            cache[0] = value
            self.acadia.run()


config = load_yaml(str(Path(__file__).with_name("validation_board_config.yaml")))
trace = tracing.trace_runtime(MaskedPair(stimulus=config["stimulus0"]), capture_points=True)
assert trace.n_points == len(VALUES), trace.n_points
for point in (0, 1, 2, 3, 2, 1, 0):
    trace.select_point(point)
    played = [c.pulse for c in trace.commands if c.pulse]
    assert played == [EXPECTED[point]], (VALUES[point], played)
    tests = [e for e in trace.control_flow_summary() if e["kind"] == "test"]
    assert len(tests) == 2 and all(e["source"] == "data" for e in tests), tests
    assert [e["taken"] for e in tests] == [EXPECTED[point] == "masked_true",
                                           EXPECTED[point] == "masked_false"], tests
    fig, ax = plt.subplots()
    view = SequenceView(trace, ax)
    hovered = {entry[3] for entry in view._hover_index if entry[0] is not None}
    skipped = "masked_true" if EXPECTED[point] == "masked_false" else "masked_false"
    assert skipped not in hovered, (VALUES[point], hovered)
    plt.close(fig)
print("PASS masked pair: cache 0/1/2/5 plays only masked_false/true/false/true, both tests "
      "decided from data, the skipped arm has no command and no hover target, points 0-3 in any order")
