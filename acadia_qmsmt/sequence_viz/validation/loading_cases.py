"""Opening a run: four cases. No board needed.

1. A runtime with its own load(): an older run's kwargs.json lacks a field added later, and the
   runtime's load() sets it to the value that run used. The trace uses that value, and the load()
   reads no recorded data (DataManager is put back afterwards).
2. The acadia_qmsmt.py saved in the run cannot be imported: the trace falls back to the installed
   package and says so, with the reason (trace.used_saved_qmsmt False, trace.saved_qmsmt_error).
3. An installed acadia that lacks something the viewer relies on: the trace stops with
   UnsupportedSDK naming what is missing, instead of failing deep inside.
4. Nothing stale: the same folder traced again after its kwargs.json or runtime.py changed shows
   the change, even an edit of the same size within the same second while a __pycache__ sits in
   the folder (here one is left on purpose: make_folder imports runtime.py with bytecode on).
"""
import json
import logging
import shutil
import tempfile
from pathlib import Path

import acadia
import acadia_qmsmt.qmsmt as qmsmt_module
from acadia_qmsmt.utils import load_yaml
from acadia_qmsmt.sequence_viz import trace_folder
from acadia_qmsmt.sequence_viz.tracing import UnsupportedSDK

logging.getLogger("sequence_viz").setLevel(logging.ERROR)   # case 2's fallback warning is expected
CONFIG = load_yaml(str(Path(__file__).with_name("validation_board_config.yaml")))

SOURCE = '''
import numpy as np
from acadia import DataManager
from acadia_qmsmt import IOConfig, QMsmtRuntime


class LoadCase(QMsmtRuntime):
    stimulus: IOConfig
    cycles: int = 6
    extra_pulse: bool = True          # "added later": runs saved before it have no such field
    LOADS = []

    @classmethod
    def load(cls, directory):
        """As cz_xeb.load: a run whose kwargs.json predates extra_pulse loads with it off."""
        import json, os
        with open(os.path.join(directory, "kwargs.json")) as fh:
            kwargs = cls._untransform_arg(json.load(fh))
        kwargs.setdefault("extra_pulse", False)
        inst = cls(**kwargs)
        inst.data_manager = DataManager()
        inst.data_manager.load(str(directory))           # would read every record
        cls.LOADS.append(type(inst.data_manager).__name__)
        inst.local_directory = str(directory)
        return inst

    def main(self):
        io = self.io("stimulus")
        spc = int(io._samples_per_cycle)
        pulses = [{"name": "first", "data": np.full(self.cycles * spc, 0.2 + 0j)},
                  {"name": "extra", "data": np.full(3 * spc, 0.2 + 0j)}]
        memories = [io.get_waveform_memory(p) for p in pulses]

        def sequence(a):
            with a.channel_synchronizer():
                a.schedule_waveform(memories[0], io.channel)
            if self.extra_pulse:
                with a.channel_synchronizer():
                    a.schedule_waveform(memories[1], io.channel)

        self.acadia.compile(sequence)
        self.acadia.attach()
        for p in pulses:
            io.load_pulse(p)
        self.acadia.run()
'''


def make_folder(root, name, source=SOURCE, drop=()):
    """A run folder as a deploy writes it; `drop` removes fields from kwargs.json (an older run)."""
    import importlib.util
    folder = Path(root) / name
    folder.mkdir(parents=True)
    (folder / "runtime.py").write_text(source)
    spec = importlib.util.spec_from_file_location(f"loading_case_{name}", folder / "runtime.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    runtime = module.LoadCase(stimulus=CONFIG["stimulus0"])
    runtime.local_directory = str(folder)
    runtime.remote_directory = "/tmp/not_deployed"
    shutil.copy(qmsmt_module.__file__, folder / "acadia_qmsmt.py")
    runtime._dump_fields()
    kwargs = json.loads((folder / "kwargs.json").read_text())
    for field in drop:
        kwargs.pop(field)
    (folder / "kwargs.json").write_text(json.dumps(kwargs))
    return folder


def pulses(trace):
    return [(c.pulse, c.length) for c in trace.commands if c.pulse]


with tempfile.TemporaryDirectory(prefix="loading_cases_") as root:
    # 1. own load(): the older run gets extra_pulse False, as it ran; no record is read
    old = make_folder(root, "old_run", drop=("extra_pulse",))
    new = make_folder(root, "new_run")
    real_dm = acadia.DataManager
    trace = trace_folder(old, envelopes=False)
    assert pulses(trace) == [("first", 6)], pulses(trace)
    assert acadia.DataManager is real_dm and acadia.runtime.DataManager is real_dm
    assert pulses(trace_folder(new, envelopes=False)) == [("first", 6), ("extra", 3)]
    print("PASS 1 own load(): an older run is drawn as it ran (no extra pulse), no record read")

    # 2. a saved acadia_qmsmt.py that cannot be imported: fallback, said with its reason
    broken = make_folder(root, "broken_saved_qmsmt")
    (broken / "acadia_qmsmt.py").write_text("raise ImportError('this saved copy is damaged')\n")
    trace = trace_folder(broken, envelopes=False)
    assert trace.used_saved_qmsmt is False, trace.used_saved_qmsmt
    assert "damaged" in (trace.saved_qmsmt_error or ""), trace.saved_qmsmt_error
    assert "INSTALLED acadia_qmsmt" in trace.summary() and "damaged" in trace.summary()
    assert trace_folder(new, envelopes=False).saved_qmsmt_error is None
    print("PASS 2 broken saved qmsmt: drawn with the installed one, and the reason is reported")

    # 3. an acadia without something the viewer needs: a clear error, nothing drawn
    from acadia.system import DMASynchronizer
    kept = DMASynchronizer.__dict__["merge_schedules"]
    delattr(DMASynchronizer, "merge_schedules")
    try:
        trace_folder(new, envelopes=False)
        raise AssertionError("traced with merge_schedules missing")
    except UnsupportedSDK as exc:
        assert "DMASynchronizer.merge_schedules" in str(exc) and "pyacadia" in str(exc), exc
        message = str(exc)
    finally:
        setattr(DMASynchronizer, "merge_schedules", kept)
    assert pulses(trace_folder(new, envelopes=False)) == [("first", 6), ("extra", 3)]
    print(f"PASS 3 older acadia: {message[:110]}...")

    # 4. nothing stale: change kwargs.json, then runtime.py, and trace the same folder again
    kwargs = json.loads((new / "kwargs.json").read_text())
    kwargs["cycles"] = 9
    (new / "kwargs.json").write_text(json.dumps(kwargs))
    assert pulses(trace_folder(new, envelopes=False)) == [("first", 9), ("extra", 3)]
    (new / "runtime.py").write_text(SOURCE.replace("3 * spc", "5 * spc"))
    got = pulses(trace_folder(new, envelopes=False))
    assert got == [("first", 9), ("extra", 5)], got
    print("PASS 4 nothing stale: a changed kwargs.json and a changed runtime.py both show on the next trace")
