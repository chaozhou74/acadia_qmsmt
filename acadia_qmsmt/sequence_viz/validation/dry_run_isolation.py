"""Tracing a live runtime leaves it as it was, and never reaches the real data manager.

The runtime's main() changes a pulse setting inside its config (scale 0.3 -> 0.9), adds a
duplicate pulse, and hands data to the PC itself with self.data.serve() and sync(). After
trace_runtime the setting is back at 0.3, the duplicate is gone, and neither data-manager call
reached the runtime's own data manager, which is back in place. No board needed.
"""
from pathlib import Path
import numpy as np
from acadia_qmsmt import IOConfig, QMsmtRuntime
from acadia_qmsmt.sequence_viz import tracing
from acadia_qmsmt.utils import load_yaml


class ChangesItsSettings(QMsmtRuntime):
    stimulus: IOConfig

    def main(self):
        io = self.io("stimulus")
        io._config["pulses"]["test_pulse"]["scale"] = 0.9      # a setting changed inside a pulse
        io.duplicate_pulse("test_pulse", "test_pulse_extra")

        def sequence(a):
            with a.channel_synchronizer():
                io.schedule_pulse("test_pulse")

        self.acadia.compile(sequence)
        self.acadia.attach()
        io.load_pulse("test_pulse")
        self.acadia.run()
        self.data.serve()
        self.data.sync()


class RecordingManager:
    """Stands in for the runtime's DataManager and records serve() / sync() calls."""
    def __init__(self):
        self.calls = []

    def serve(self, *a, **k):
        self.calls.append("serve")

    def sync(self, *a, **k):
        self.calls.append("sync")

    def __getattr__(self, name):
        return lambda *a, **k: None


config = load_yaml(str(Path(__file__).with_name("validation_board_config.yaml")))
runtime = ChangesItsSettings(stimulus=config["stimulus0"])
manager = runtime.data_manager = RecordingManager()
before = runtime.io("stimulus")._config["pulses"]["test_pulse"]["scale"]
tracing.trace_runtime(runtime, capture_points=True)
after = runtime.io("stimulus")._config["pulses"]
assert after["test_pulse"]["scale"] == before, (before, after["test_pulse"]["scale"])
assert "test_pulse_extra" not in after, sorted(after)
assert manager.calls == [], manager.calls
assert runtime.data_manager is manager
print(f"PASS a traced runtime keeps its settings (scale {before} after main() set 0.9, duplicate "
      f"removed) and its direct serve()/sync() calls never reach its data manager")
