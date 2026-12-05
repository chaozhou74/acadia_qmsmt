"""A pulse memory that is played but never written is flagged; a deliberate zero is not.

On the board an unloaded memory plays whatever an earlier run left in it. The trace reports it
in ``unloaded_pulses()`` and the plot outlines it in red with "not loaded" and a warning above.
A pulse loaded at zero amplitude is a real pulse and stays unflagged, and so is a memory the
runtime fills by copying samples straight into it (np.copyto, zeros here) instead of calling
load_pulse. Without envelopes the loads are not recorded, so nothing is flagged. No board needed.

    python unloaded_memory.py [figure.png]
"""
import sys
from pathlib import Path
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
from acadia_qmsmt import IOConfig, QMsmtRuntime
from acadia_qmsmt.sequence_viz import tracing, plot_trace


class Unloaded(QMsmtRuntime):
    stimulus: IOConfig

    def main(self):
        io = self.io("stimulus")
        cycles = 8 * int(io._samples_per_cycle)
        zero = dict(name="zero_loaded", data=np.zeros(cycles, complex))
        never = dict(name="never_loaded", data=np.full(cycles, 0.3 + 0j))
        copied = dict(name="copied_zero", data=np.full(cycles, 0.2 + 0j))
        memories = {p["name"]: io.get_waveform_memory(p) for p in (zero, never, copied)}

        def sequence(a):
            for name in ("zero_loaded", "never_loaded", "copied_zero"):
                with a.channel_synchronizer():
                    a.schedule_waveform(memories[name], io.channel)

        self.acadia.compile(sequence)
        self.acadia.attach()
        io.load_pulse(zero)                 # never_loaded is scheduled but not loaded
        np.copyto(memories["copied_zero"].array, 0)     # written without load_pulse
        self.acadia.run()


config = yaml.safe_load(Path(__file__).with_name("validation_board_config.yaml").read_text())
trace = tracing.trace_runtime(Unloaded(stimulus=config["stimulus0"]), capture_points=True)
unloaded = trace.unloaded_pulses()
assert {p for _io, p in unloaded} == {"never_loaded"}, unloaded
assert "NEVER LOADED" in trace.summary()
fig, ax = plot_trace(trace)
texts = [t.get_text() for t in ax.texts]
assert any(t == "not loaded" for t in texts), texts
assert any(t.startswith("Warning: 1 pulse memory") for t in texts), texts
copied_samples = trace.envelope(next(io for io, p in trace.written_pulses if p == "copied_zero"), "copied_zero")
assert copied_samples is not None and not np.any(copied_samples), "a copied zero stays a real zero pulse"
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], dpi=110)
blind = tracing.trace_runtime(Unloaded(stimulus=config["stimulus0"]), capture_points=True, envelopes=False)
assert blind.unloaded_pulses() == set(), blind.unloaded_pulses()
print("PASS unwritten memory flagged (red box, 'not loaded', warning); a loaded zero and a memory "
      "filled by np.copyto are not; nothing flagged without recorded loads")
