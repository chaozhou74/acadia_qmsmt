"""A wait read from the cache keeps its length whatever is captured.

The cache holds 2 and 7 cycles at two sweep points. Every combination of envelopes on/off,
point capture on/off and the selected point must draw that point's wait: the cache values are
needed for timing, only waveform arrays are optional. No board needed.
"""
from itertools import product
from pathlib import Path
import numpy as np
import yaml
from acadia_qmsmt import IOConfig, QMsmtRuntime
from acadia_qmsmt.sequence_viz import tracing

LENGTHS = (2, 7)


class CachedWait(QMsmtRuntime):
    stimulus: IOConfig

    def main(self):
        io = self.io("stimulus")
        cache = self.acadia.CacheArray(shape=(1,), dtype=np.dtype("<i4"))

        def sequence(a):
            register = a.sequencer().Register()
            register.load(cache[0])
            with a.channel_synchronizer():
                a.dwell(io.channel, register, length_is_minus_one=True)

        self.acadia.compile(sequence)
        self.acadia.attach()
        for cycles in LENGTHS:
            cache[0] = cycles - 1
            self.acadia.run()


config = yaml.safe_load(Path(__file__).with_name("validation_board_config.yaml").read_text())
checked = 0
for envelopes, capture_points, point in product((True, False), (True, False), (0, 1)):
    trace = tracing.trace_runtime(CachedWait(stimulus=config["stimulus0"]), point=point,
                                  envelopes=envelopes, capture_points=capture_points)
    lengths = [c.length for p in trace.placements for c in p.commands if not c.is_padding]
    assert lengths == [LENGTHS[point]], (envelopes, capture_points, point, lengths, trace.problems)
    checked += 1
print(f"PASS cached wait in all {checked} combinations of envelopes, point capture and point")
