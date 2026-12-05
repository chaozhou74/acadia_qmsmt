"""Complementary tests on a measured value draw exactly one arm, both marked assumed.

A register is loaded from a CMACC result register (unknown off-hardware), then tested by a pair
of complementary comparisons, each guarding a pulse on its own channel. The emulator decides an
unknown value as one value (the unknown bits 0), so exactly one arm runs, never both or neither,
and both tests are reported as assumed. With a known value (pinned) the arm follows the value.
No board needed.
"""
from pathlib import Path
import operator
import numpy as np
import yaml
from acadia_qmsmt import IOConfig, QMsmtRuntime
from acadia_qmsmt.sequence_viz import tracing

OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, ">=": operator.ge,
       ">": operator.gt, "<=": operator.le}


class PairRuntime(QMsmtRuntime):
    stimulus_a: IOConfig
    stimulus_b: IOConfig
    first: str
    second: str
    literal: int

    def main(self):
        a_io, b_io = self.io("stimulus_a"), self.io("stimulus_b")
        waves = {io: dict(name="p", data=np.full(6 * int(io._samples_per_cycle), .1 + 0j))
                 for io in (a_io, b_io)}
        memories = {io: io.get_waveform_memory(wave) for io, wave in waves.items()}

        def sequence(a):
            value = a.sequencer().Register()
            address = a._firmware.sequencer_bus_decoder["module2_registers"].address().value()
            value.load(a.sequencer().bus_read(address, latency=a._bus_latency("module2_registers")))
            for op, io in ((self.first, a_io), (self.second, b_io)):
                with a.sequencer().test(OPS[op](value, self.literal)):
                    with a.channel_synchronizer():
                        a.schedule_waveform(memories[io], io.channel)

        self.acadia.compile(sequence)
        self.acadia.attach()
        for io, wave in waves.items():
            io.load_pulse(wave)
        self.acadia.run()


config = yaml.safe_load(Path(__file__).with_name("validation_board_config.yaml").read_text())
checked = 0
# acadia compiles == / != against any literal, and < / >= only against 0
PAIRS = [("==", "!=", 0), ("==", "!=", 1), ("==", "!=", 5), ("<", ">=", 0), (">=", "<", 0)]
for first, second, literal in PAIRS:
    if True:
        rt = PairRuntime(stimulus_a=config["stimulus0"], stimulus_b=config["stimulus2"],
                         first=first, second=second, literal=literal)
        trace = tracing.trace_runtime(rt, capture_points=True)
        played = sorted({c.channel for p in trace.placements for c in p.commands
                         if not c.is_padding and c.pulse})
        tests = [e for e in trace.control_flow_summary() if e["kind"] == "test"]
        assert len(played) == 1, (first, second, literal, played)
        assert [e["source"] for e in tests] == ["assumed", "assumed"], tests
        name = next(n for n in trace.register_summary() if n["name"].startswith("REG"))["name"]
        for known in (-2, 0, 1, 5):
            trace.register_overrides[name] = known & 0xFFFFFFFF
            trace.relayout()
            ran = [bool(OPS[op](known, literal)) for op in (first, second)]
            got = [e["taken"] for e in trace.control_flow_summary() if e["kind"] == "test"]
            assert got == ran, (first, second, literal, known, got, ran)
        trace.register_overrides.clear()
        checked += 1
print(f"PASS {checked} complementary pairs: one arm drawn and both assumed; "
      f"{4 * checked} pinned values follow the comparison")
