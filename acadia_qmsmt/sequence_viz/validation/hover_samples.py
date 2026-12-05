"""The hover reads the sample the DMA plays at the cursor, from the plot's envelope source.

1. A command that plays only the first half of its memory (second half zero): near the end of
   the bar the hover reads the played half (0.4), not the unplayed tail (0). With envelope
   source "config" it shows nothing: the pulse is defined in the runtime, not the config.
2. ``test_pulse`` loaded at a different scale and phase than its config: the hover reads the
   loaded memory with envelope source "memory", and the nominal pulse with "config".
No board needed.
"""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from acadia_qmsmt.utils import load_yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from acadia_qmsmt import IOConfig, QMsmtRuntime
from acadia_qmsmt.sequence_viz import tracing
from acadia_qmsmt.sequence_viz.interactive import SequenceView

HALF = 8      # cycles


class PrefixAndScale(QMsmtRuntime):
    stimulus: IOConfig

    def main(self):
        io = self.io("stimulus")
        spc = int(io._samples_per_cycle)
        half = dict(name="half_played",
                    data=np.concatenate([np.full(HALF * spc, 0.4 + 0j), np.zeros(HALF * spc, complex)]))
        memory = io.get_waveform_memory(half)
        nominal = io.get_waveform_memory("test_pulse")

        def sequence(a):
            word = int(a.waveform_dma_command(memory))
            with a.channel_synchronizer():
                a.schedule_direct(io.channel, (word & ~0xFFFF) | (HALF - 1))   # the first half only
            with a.channel_synchronizer():
                a.schedule_waveform(nominal, io.channel)

        self.acadia.compile(sequence)
        self.acadia.attach()
        io.load_pulse(half)
        io.load_pulse("test_pulse", scale=0.15, phase=np.pi / 2)              # not the config
        self.acadia.run()


def hover(view, command, fraction):
    """The readout value at ``fraction`` of the way along ``command``'s bar."""
    ns = view.trace.ns_per_cycle / view.divisor
    x = (command.start + fraction * command.length) * ns
    lane = len(view.trace.channels) - 1 - view.trace.channels.index(command.channel)
    return view._iq_at(SimpleNamespace(xdata=x, ydata=lane, inaxes=view.ax))


config = load_yaml(str(Path(__file__).with_name("validation_board_config.yaml")))
trace = tracing.trace_runtime(PrefixAndScale(stimulus=config["stimulus0"]), capture_points=True)
commands = {c.pulse: c for c in trace.commands if c.pulse}
assert commands["half_played"].length == HALF, commands["half_played"]
for source in ("memory", "config"):
    fig, ax = plt.subplots()
    view = SequenceView(trace, ax, envelope_source=source)
    near_end = hover(view, commands["half_played"], 0.95)
    if source == "memory":
        assert near_end is not None and abs(near_end - 0.4) < 1e-3, (source, near_end)
    else:   # a pulse defined only in the runtime has no config entry to show
        assert near_end is None, near_end
    middle = hover(view, commands["test_pulse"], 0.5)
    memory_mid = trace.envelope(commands["test_pulse"].io_name, "test_pulse", "memory")
    config_mid = trace.envelope(commands["test_pulse"].io_name, "test_pulse", "config")
    expected = (memory_mid if source == "memory" else config_mid)[len(memory_mid) // 2]
    assert abs(middle - expected) < 0.02, (source, middle, expected)
    plt.close(fig)
assert abs(abs(memory_mid[len(memory_mid) // 2]) - abs(config_mid[len(config_mid) // 2])) > 0.1
print("PASS hover: played prefix read near the bar end (0.4, not the unplayed 0); "
      "memory vs config source followed; phase shown in the readout")
