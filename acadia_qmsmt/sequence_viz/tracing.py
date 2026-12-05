"""
Trace the pulse sequence a :class:`QMsmtRuntime` compiles.

Every timing-relevant operation -- ``schedule_pulse``, ``dwell``, the ADC capture
inside ``measure`` -- funnels through ``Acadia.channel_synchronizer``. On exiting
a synchronizer block, ``DMASynchronizer.merge_schedules`` performs the barrier
reconciliation and produces a per-channel, temporally-ordered command list with
lengths already in cycles.

We hook that function rather than reimplementing its timing model, so the
rendered timeline is the timeline the hardware plays. ``merge_schedules``
extends the subschedule lists in place, so reading its ``schedules`` argument
back after the call yields the subschedule structure *including* the alignment
dwells acadia inserted -- which is what makes barriers and padding visible.
"""
import linecache
from collections import OrderedDict
import re
import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from acadia.compiler import ManagedResource, Operation
from acadia.system import DMASynchronizer

from .dryrun import (UNWRITTEN_BYTE, StopDryRun, already_traced, branch_recorder,
                     describe_operation, hardware_stubbed,
                     preserved_runtime_state)

KIND = {
    DMASynchronizer.ARBITRARY_CONTINUED: "ARB_CONT",
    DMASynchronizer.ARBITRARY: "ARB",
    DMASynchronizer.CONSTANT_CONTINUED: "CONST_CONT",
    DMASynchronizer.DWELL: "DWELL",
    DMASynchronizer.DIRECT: "DIRECT",
}


def _same_context(a, b):
    """Whether two block-level control-flow contexts are the same ``test``/``loop``/
    ``repeat_until`` occurrence: every ``with`` the dry run records gets its own id, and
    every block compiled inside it carries a copy of the same context."""
    return a.get("id") == b.get("id")


# A sequencer register/DSP as the rest of this module names one. Used to pick the
# register leaves out of a condition tree (anything else in there is a literal, a bus
# read or some other operand that is not a thing a user could pin).
REGISTER_NAME_RE = re.compile(r"^(?:REG|DSP)\d+$")


def _operation_leaves(node, out):
    """Collect the non-numeric leaf names of an ``Operation`` tree into ``out``."""
    if isinstance(node, Operation):
        for arg in node._args:
            _operation_leaves(arg, out)
    elif not isinstance(node, (int, np.integer, float, np.floating, bool)):
        out.add(str(node))


def _same_conditional(a, b):
    """Whether two blocks' full ``conditional`` tuples (outermost context first) are
    the same nesting path -- element-wise :func:`_same_context`, since tuple ``==``
    would otherwise hit the same non-bool-comparison problem one level down."""
    return len(a) == len(b) and all(_same_context(x, y) for x, y in zip(a, b))


def _operation_value(node, register_value=lambda name: None):
    """Evaluate a compiled condition/length expression to a concrete number, or
    ``None`` if some part of it isn't known.

    ``node`` is whatever the sequencer recorded for a ``test``/``repeat_until``
    condition or a command length: a plain number, an ``acadia.compiler.Operation``
    tree (built by applying Python operators to register/DSP handles -- see
    ``acadia.compiler.Operable``), or a bare Register/DSP handle. A leaf that isn't
    already numeric is looked up by its rendered name (``"REG0"``, ``"DSP2"``) via
    ``register_value``; the default never resolves one, so a tree of pure literals
    (acadia's own barrier-padding ``max()``/subtraction arithmetic, most commonly)
    folds to a concrete number while anything touching a real register does not.

    This calls the SAME operator object (``node._op``, e.g. ``operator.ne``) that
    produced the compiled instruction, rather than re-implementing comparison
    semantics -- consistent with the rest of this package hooking acadia's own
    machinery instead of re-modelling it.
    """
    if isinstance(node, Operation):
        args = [_operation_value(a, register_value) for a in node._args]
        if any(a is None for a in args):
            return None
        try:
            return node._op(*args)
        except Exception:
            return None
    if isinstance(node, (int, np.integer, float, np.floating, bool)):
        return node
    return register_value(str(node))


# Every ``Register()``/``DSP()`` call site in this codebase is a plain assignment --
# ``rounds_reg = a.sequencer().Register()``, never a tuple-unpack or an attribute target --
# so the variable a register is bound to can be read straight off its own source line.
# See ``_register_spy`` below.
REGISTER_ASSIGN_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\S")


def _runtime_source_file(runtime):
    """The file the runtime's own ``main()`` is written in, or None.

    This is where ``sequence()`` -- and so every register the EXPERIMENTER declared --
    lives, for a live runtime, an installed one, or one rebuilt from a data folder's
    saved ``runtime.py`` alike. Used by :func:`_register_spy` to tell those apart
    from registers the libraries allocate for themselves.
    """
    try:
        return type(runtime).main.__code__.co_filename
    except Exception:
        return None


def _register_spy(names_out, source_file):
    """A stand-in for ``ManagedResource.__call__`` that records the Python variable every
    ``Register``/``DSP`` the dry run creates is assigned to (into ``names_out``), keyed the
    way the compiled program names them (``"REG0"``, ``"DSP2"``).

    Read off the source line of the call site (the caller's frame and ``linecache``): a
    register is usually a local, not ``self.foo``. Only call sites in ``source_file`` (the
    runtime's own ``main()``, see :func:`_runtime_source_file`) are named: registers the
    libraries allocate (acadia's scratch DSP for a register expression, qmsmt's measurement
    helpers) keep their bare ``REGn``/``DSPn`` name. Anything that is not a simple
    assignment is left unnamed, and naming never breaks a dry run.

    :return: ``(original __call__, spy)``.
    """
    ABBREVIATION = {"Register": "REG", "DSP": "DSP"}
    orig_call = ManagedResource.__call__

    def spy(type_self, *args, **kwargs):
        instance = orig_call(type_self, *args, **kwargs)
        try:
            prefix = ABBREVIATION.get(getattr(type_self, "__name__", ""))
            if prefix is None or source_file is None:
                return instance
            frame = sys._getframe(1)
            if frame.f_code.co_filename == source_file:
                line = linecache.getline(source_file, frame.f_lineno)
                match = REGISTER_ASSIGN_RE.match(line)
                if match:
                    names_out[f"{prefix}{instance._resource_id}"] = match.group(1)
        except Exception:      # never let naming break a dry run
            pass
        return instance

    return orig_call, spy


@dataclass
class Command:
    """One DMA command placed on the timeline. Times are in sequencer cycles."""
    channel: str
    kind: str
    start: int
    length: int
    is_padding: bool = False
    symbolic: Optional[str] = None
    resolution: str = "unknown"       # "cache" (known at this point) | "override" | "unknown"
    pulse: Optional[str] = None
    io_name: Optional[str] = None
    address: Optional[int] = None
    # A symbolic length that happens to be pure literal arithmetic (acadia's own
    # barrier-padding max()/subtraction over already-known pulse lengths, typically)
    # folds to a concrete number here -- but ONLY for decluttering the register panel
    # (see SequenceTrace.register_summary). It is deliberately NEVER promoted to
    # `length`/a non-symbolic command: the schedule this is read from can carry a
    # padding entry that acadia's compiler elides rather than emitting as its own DMA
    # instruction, so trusting this value for layout invents commands that do not
    # exist in the archived compiled.log (confirmed against archived runs -- see
    # docs/DEVELOPER_NOTES.md).
    static_length: Optional[int] = None
    # a schedule_direct command: the whole DMA word comes from `symbolic` (a register)
    direct: bool = False
    # a register length issued as length - 1 (acadia's length_is_minus_one): it plays one more
    length_offset: int = 0

    @property
    def stop(self):
        return self.start + self.length


@dataclass
class Block:
    """One ``channel_synchronizer`` block."""
    index: int
    start: int
    length: int
    trigger: bool
    blocking: bool
    barriers: list = field(default_factory=list)
    commands: list = field(default_factory=list)
    subschedules: list = field(default_factory=list)   # commands grouped by barrier
    conditional: tuple = ()     # control-flow blocks this sits inside, outermost first
    gap_after: int = 0          # dead cycles before the next block's first sample
    gap_breakdown: dict = field(default_factory=dict)

    @property
    def stop(self):
        return self.start + self.length


@dataclass
class Placement:
    """One *execution* of a block. Duck-types :class:`Block` so renderers need no change.

    A block appears once in ``SequenceTrace.blocks`` (the compiled structure) but once per
    iteration in ``SequenceTrace.placements`` (what actually runs), which is the whole point
    of branch-aware layout: a ``loop(3)`` body is compiled once and executed three times.
    """
    index: int                  # index into SequenceTrace.blocks
    iteration: int              # 0-based pass through the enclosing loop
    start: int = 0
    length: int = 0
    trigger: bool = True
    blocking: bool = True
    barriers: list = field(default_factory=list)
    commands: list = field(default_factory=list)
    conditional: tuple = ()
    gap_after: int = 0
    gap_breakdown: dict = field(default_factory=dict)
    path: tuple = ()            # pass index at each nesting level of ``conditional`` (0 for a test)

    @property
    def stop(self):
        return self.start + self.length



#: What a layout (emulator.lay_out) writes into the trace; relayout keeps these per (point, pins).
LAYOUT_RESULTS = ("placements", "last_run", "problems", "capped", "unresolved", "registers",
                  "register_cycles", "flow_state", "repeat_counts", "executions",
                  "assumed_paths", "assumed_from")
#: Layouts kept per trace; the oldest is dropped first.
MAX_KEPT_LAYOUTS = 64


def _frozen(pins):
    """A pins dict as a hashable, order-independent key."""
    return tuple(sorted(((repr(k), repr(v)) for k, v in (pins or {}).items())))


@dataclass
class SequenceTrace:
    """A full traced sequence, ready to render."""
    blocks: list = field(default_factory=list)
    channels: list = field(default_factory=list)
    channel_ios: dict = field(default_factory=dict)
    envelopes: dict = field(default_factory=dict)         # from the pulse config
    loaded_envelopes: dict = field(default_factory=dict)  # from DAC memory
    written_pulses: set = field(default_factory=set)      # (io, pulse) load_pulse wrote
    loads_recorded: bool = False     # written_pulses is known (envelopes were captured)
    samples_per_cycle: dict = field(default_factory=dict)
    ns_per_cycle: float = 1.0
    runtime_class: str = ""
    source: str = ""
    point: int = 0
    unresolved: int = 0
    used_saved_qmsmt: bool = None    # None for a live runtime
    saved_qmsmt_error: str = None    # why the folder's saved acadia_qmsmt.py could not be used

    snapshots: list = field(default_factory=list)   # one per acadia.run()
    _point_peaks: Optional[dict] = field(default=None, repr=False)  # see peak_over_points
    placements: list = field(default_factory=list)   # what executes, loops unrolled
    loop_counts: dict = field(default_factory=dict)  # block index (or (block, depth)) -> iterations to draw
    repeat_counts: dict = field(default_factory=dict)  # block index -> resolved repeat_until count
    path_choices: dict = field(default_factory=dict)  # block index (or (block, depth)) -> take test body?
    # (first block, depth) -> what the last layout ran for that loop / test and why; read by
    # control_flow_summary
    flow_state: dict = field(default_factory=dict)
    # per construct key: (passes of the constructs around it, count or taken) of each execution,
    # in program order (from the last layout)
    executions: dict = field(default_factory=dict)
    laid_out: bool = False           # relayout has run: an empty `placements` then means nothing runs
    capped: bool = False             # the last layout stopped at emulator.MAX_BLOCKS blocks
    _layouts: OrderedDict = field(default_factory=OrderedDict, repr=False)   # see relayout
    assumed_paths: set = field(default_factory=set)   # tests we could not decide
    assumed_from: Optional[int] = None    # first cycle decided on an assumed measurement value
    registers: dict = field(default_factory=dict)         # "REG0" -> {source, cache_word}
    register_cycles: dict = field(default_factory=dict)   # resolved for this point
    register_overrides: dict = field(default_factory=dict)  # user-supplied cycles
    register_names: dict = field(default_factory=dict)      # "REG0" -> "t_echo"
    point_offset: int = 0            # when only one point was captured
    truncated_points: bool = False
    addr_names: dict = field(default_factory=dict)   # (channel num, word addr) -> (io, pulse)
    point_cache: dict = field(default_factory=dict)  # this point's full cache, word -> value
    channel_nums: dict = field(default_factory=dict)  # "DAC2" -> 2, for addr_names
    # the program, bus description, block addresses and constructs for the emulator (see
    # emulator.emulation_input); None if they could not be read (emu_error says why)
    emu: Optional[dict] = field(default=None, repr=False)
    emu_error: Optional[str] = None
    problems: list = field(default_factory=list)      # what the last layout could not model
    last_run: object = field(default=None, repr=False)

    @property
    def n_points(self):
        """Sweep points captured. Every one shares the same compiled schedule."""
        return len(self.snapshots)

    def select_point(self, index):
        """Show sweep point ``index`` -- no re-tracing needed.

        Re-reads the pulse data from that point's snapshot and, if the point's
        cache values imply a different register-driven length, re-runs the layout.
        """
        if self.snapshots:
            if not 0 <= index < len(self.snapshots):
                raise IndexError(
                    f"point {index} out of range (captured {len(self.snapshots)})")
            snapshot = self.snapshots[index]
            self.loaded_envelopes = {
                key: (array[:, 0].astype(np.float64)
                      + 1j * array[:, 1].astype(np.float64)) / INT16_FULL_SCALE
                for key, array in snapshot["memories"].items()}
            self.written_pulses = set(snapshot.get("written") or ())
            self.loads_recorded = bool(snapshot.get("loads_recorded"))
            self.point_cache = snapshot["cache"]   # full cache, for a cache-pointer stream
        self.point = index + self.point_offset
        self.relayout()
        return self

    def relayout(self):
        """Lay out the sequence as executed, building :attr:`placements`: the emulator
        (``emulator.py``) runs the assembled program for the selected point, and every
        command a DMA channel played becomes part of a placement. Re-run after selecting a
        point or changing a pin."""
        from .emulator import lay_out
        self.laid_out = True
        if self.emu is None:
            self.placements = []
            self.problems = [f"the program could not be read for emulation: {self.emu_error}"]
            return self
        # A layout depends only on the point and the pins: kept per (point, pins), so returning
        # to a point already shown (stepping back and forth, dragging the slider) costs nothing.
        key = (self.point, _frozen(self.loop_counts), _frozen(self.path_choices),
               _frozen(self.register_overrides))
        kept = self._layouts.get(key)
        if kept is not None:
            self._layouts.move_to_end(key)
            for name, value in kept.items():
                setattr(self, name, value)
            return self
        lay_out(self)
        self._layouts[key] = {name: getattr(self, name, None) for name in LAYOUT_RESULTS}
        while len(self._layouts) > MAX_KEPT_LAYOUTS:
            self._layouts.popitem(last=False)
        return self

    @property
    def commands(self):
        """Commands as executed (loops unrolled). Falls back to the compiled structure
        before the first layout."""
        return [c for b in self.drawn_blocks for c in b.commands]

    @property
    def drawn_blocks(self):
        """What executes: the placements once laid out -- empty when nothing runs, e.g. both
        sides of a test pair pinned off -- else, before the first layout, the compiled blocks."""
        return self.placements if self.laid_out else self.blocks

    @property
    def static_commands(self):
        """Commands as COMPILED, each appearing once. This is what ``compiled.log``
        contains, so cross-checks must use it rather than the unrolled view."""
        return [c for b in self.blocks for c in b.commands]

    def register_value(self, name):
        """This point's value for register/DSP ``name``, or None if not known.

        An explicit :attr:`register_overrides` entry wins over the per-point cache,
        so pinning a register is the one lever that works for a value the hardware
        only produces at run time (a measurement result) -- which is what makes a
        branch on it previewable.
        """
        if name in self.register_overrides:
            return int(self.register_overrides[name])
        value = self.register_cycles.get(name)
        return int(value) if value is not None else None


    @property
    def length_cycles(self):
        return max((b.stop for b in self.drawn_blocks), default=0)

    @property
    def length_ns(self):
        return self.length_cycles * self.ns_per_cycle

    def register_label(self, name):
        """``REG0`` plus what it is fed from -- ``t_echo = cache[0]`` if aliased."""
        alias = self.register_names.get(name, name)
        source = self.registers.get(name, {}).get("source")
        return f"{alias} = {source}" if source else alias

    def condition_registers(self):
        """Register/DSP names that gate a ``test``, the ones worth pinning, taken from the
        condition trees themselves.

        :return: ``{name: True only if every test it gates was decided from known values in
            the last layout}``. A scratch register is reused, so one unknown use is enough to
            need a control.
        """
        control = getattr(self.last_run, "control", None)
        assumed = control.assumed if control is not None else None
        found = {}
        for block in self.blocks:
            for context in block.conditional:
                if context.get("kind") != "test":
                    continue
                leaves = set()
                _operation_leaves(context.get("condition_obj"), leaves)
                decided = assumed is not None and context.get("id") not in assumed
                for leaf in leaves:
                    if REGISTER_NAME_RE.match(leaf):
                        found[leaf] = found.get(leaf, True) and decided
        return found

    def control_flow_summary(self):
        """Every ``loop`` / ``repeat_until`` / ``test`` of the sequence, for a UI that pins them.

        One entry per construct in program order, outermost first::

            {key, tag, kind, depth, label, condition, compiled_count, count, taken, source,
             reached, settable}

        ``key`` is ``(first block, depth)``: write it into :attr:`loop_counts` (a loop's passes)
        or :attr:`path_choices` (whether a test's body runs), then :meth:`relayout`. ``count`` /
        ``taken`` / ``source`` are what the last layout ran and why: ``pinned``, ``data`` (the
        program decided it from known values) or ``assumed`` (it depends on a measured value,
        decided as if the unknown bits were 0); ``count`` / ``taken`` is None when executions
        differ. ``reached`` is False inside a branch that did not run. Every construct takes a
        pin (``settable``). ``tag`` is a short name for the construct, ``@<first block>``, with
        ``.<level>`` added where two constructs begin at the same block -- the name its tab on
        the drawing carries.
        """
        entries = []

        def walk(indices, depth):
            i = 0
            while i < len(indices):
                context = (self.blocks[indices[i]].conditional[depth]
                           if depth < len(self.blocks[indices[i]].conditional) else None)
                j = i + 1
                if context is not None:
                    while (j < len(indices)
                           and depth < len(self.blocks[indices[j]].conditional)
                           and _same_context(self.blocks[indices[j]].conditional[depth], context)):
                        j += 1
                    body = indices[i:j]
                    entries.append(flow_entry(body, depth, context))
                    walk(body, depth + 1)
                i = j

        def flow_entry(body, depth, context):
            kind, condition = context.get("kind"), context.get("condition")
            state = self.flow_state.get((body[0], depth))
            if kind == "test":
                label = f"test {condition or ''}".strip()
            elif kind == "repeat_until":
                label = f"repeat until {condition or ''}".strip()
            else:
                label = f"loop x{context.get('count') or 1}"
            return {"key": (body[0], depth), "kind": kind, "depth": depth, "label": label,
                    "condition": condition, "compiled_count": context.get("count"),
                    "count": (state or {}).get("count"), "taken": (state or {}).get("taken"),
                    "source": (state or {}).get("source"), "reached": state is not None,
                    "settable": True}

        walk(list(range(len(self.blocks))), 0)
        starts = {}
        for entry in entries:
            starts[entry["key"][0]] = starts.get(entry["key"][0], 0) + 1
        for entry in entries:
            block, depth = entry["key"]
            entry["tag"] = f"@{block}" if starts[block] == 1 else f"@{block}.{depth + 1}"
        return entries

    def register_summary(self):
        """Describe every register / length-symbol for a per-register UI control.

        Three kinds appear:

        * **cache-fed** registers (``resolution`` "cache") resolve themselves from the
          per-point cache, so their value is shown but not settable -- it is already
          right, and follows the sweep point. One may drive a command length
          (``is_length``, in cycles) or only a ``test``/``repeat_until`` condition
          (the raw register value -- which, when it is a loop target, is the count the
          loop is drawn for).
        * **device-fed** registers (``resolution`` "device") come from live hardware --
          a CMACC measurement result -- so they have no value off-hardware. Settable:
          pinning one decides the ``test`` it gates,
          which is the only way to preview a specific arm of a feedforward branch.
        * **register/DSP-driven command lengths** not recoverable from the cache
          (``resolution`` "unknown"/"override"). Settable, in cycles.

        Everything settable is set through :attr:`register_overrides`; note the units
        differ by kind -- a length override is in cycles, while a device-fed register's
        is the raw register word the condition compares against (0 vs the bit the
        runtime masks for, typically), so ``value_cycles`` is only literally cycles
        when ``is_length``.

        :return: ``[{name, alias, label, source, resolution, value_cycles, is_length,
            settable}, ...]``, deduped by name, identified registers first.
        """
        # a symbolic length that folded to a plain number (Command.static_length) is
        # not a register at all -- just acadia's own padding arithmetic over already-
        # known pulse lengths -- so it does not belong in a REGISTER control panel
        resolved = {c.symbolic: (c.resolution, c.length)
                    for c in self.commands if c.symbolic and c.static_length is None}

        def entry(name, resolution, cycles, is_length):
            return {"name": name,
                    # "alias" is just the display name (the runtime's own variable
                    # name, if one was found -- see _register_spy -- else the
                    # bare "REG0"/"DSP0"); "label" adds "= source" for a caption/
                    # tooltip. A UI row header wants the short one.
                    "alias": self.register_names.get(name, name),
                    "label": self.register_label(name),
                    "source": self.registers.get(name, {}).get("source") or "",
                    "resolution": resolution, "value_cycles": cycles,
                    "is_length": is_length,
                    # "cache" is the one kind that is NOT settable: it already carries
                    # this point's real value, and overriding it would just desync the
                    # picture from the sweep point being shown.
                    "settable": resolution in ("override", "unknown", "device")}

        gating = self.condition_registers()

        entries = {}
        for name, info in self.registers.items():             # cache/device registers
            if name in resolved:                              # also drives a length
                entries[name] = entry(name, *resolved[name], True)
            elif info["cache_word"] is not None:              # cache-fed
                entries[name] = entry(name, "cache",
                                      self.register_value(name), False)
            elif name in gating:                              # device-fed, gates a test
                # register_value, not register_cycles: a device register has no cache
                # value, so its displayed value is whatever the user pinned it to
                entries[name] = entry(name, "device",
                                      self.register_value(name), False)
            # a device register that neither drives a length nor gates a test is
            # acadia's own scratch (the DSP it grabs to evaluate a register
            # expression) -- nothing an experimenter can act on, so it is left out
        for name, (resolution, cycles) in resolved.items():   # DSP-driven lengths
            if name not in entries:
                entries[name] = entry(name, resolution, cycles, True)
        for name, resolves in gating.items():                 # registers gating a test
            # one that already resolves per point needs no control (and offering to
            # pin it would just invite desyncing the picture from the sweep point)
            if name not in entries and not resolves:
                entries[name] = entry(name, "device", self.register_value(name), False)
        return list(entries.values())

    def envelope(self, io_name, pulse, source="memory"):
        """Complex waveform for a pulse, in DAC full-scale units.

        ``source="memory"`` is what the FPGA would actually have played at this
        sweep point -- it is read back out of the DAC waveform memory, so it
        carries the swept scale, the detune and the phase. ``source="config"``
        recomputes from the yaml/duplicate config instead, which is the nominal
        pulse and ignores anything ``load_pulse`` overrode at runtime.

        Memory is ground truth and is never second-guessed: whatever the
        snapshot holds is what the FPGA would play, including all zeros. A pulse
        deliberately loaded at zero amplitude is a real thing a sequence does
        (tomography loads its Z point at ``scale=0``; host-side arm selection
        zeroes the pulses of the arms it is not running), and an untouched
        memory does not contain the config envelope either -- so inferring
        "never loaded" from the samples being zero, as this used to, drew
        pulses at full config amplitude that the hardware never played.

        The config is used only when the snapshot has no entry for the pulse at
        all. Whether a memory was actually written is reported separately by
        :meth:`summary` from the recorded ``load_pulse`` calls
        (:attr:`written_pulses`), where it belongs -- a scheduled pulse that was
        never loaded is a bug in the sequence, not something to paper over here.
        """
        if source == "memory":
            samples = self.loaded_envelopes.get((io_name, pulse))
            if samples is not None and len(samples):
                return samples
        return self.envelopes.get((io_name, pulse))

    def unloaded_pulses(self):
        """``{(io, pulse)}`` played at this point whose memory ``load_pulse`` never wrote
        (up to and including this point): the board plays whatever that memory held from
        earlier runs. Empty when loads were not recorded (a trace without envelopes)."""
        if not self.loads_recorded:
            return set()
        return {(c.io_name, c.pulse) for c in self.commands
                if c.pulse and c.io_name and not c.is_padding} - self.written_pulses

    def peak_over_points(self, io_name, pulse, source="memory"):
        """Largest ``|envelope|`` of a pulse across every captured sweep point, in DAC
        full-scale units. Falls back to the current point when there are no snapshots."""
        if source != "memory" or not self.snapshots:
            samples = self.envelope(io_name, pulse, source)
            return float(np.abs(samples).max()) if samples is not None and len(samples) else 0.0
        if self._point_peaks is None:
            peaks = {}
            for snapshot in self.snapshots:
                for key, array in snapshot["memories"].items():
                    if len(array):
                        peak = float(np.hypot(array[:, 0].astype(np.float64),
                                              array[:, 1].astype(np.float64)).max())
                        peaks[key] = max(peaks.get(key, 0.0), peak / INT16_FULL_SCALE)
            self._point_peaks = peaks
        if (io_name, pulse) in self._point_peaks:
            return self._point_peaks[(io_name, pulse)]
        samples = self.envelopes.get((io_name, pulse))
        return float(np.abs(samples).max()) if samples is not None and len(samples) else 0.0

    @property
    def dead_time_ns(self):
        """Total inter-block dead time: the gaps between the placements as laid out."""
        return sum(b.gap_after for b in self.drawn_blocks) * self.ns_per_cycle

    def summary(self):
        of_n = f" of {self.n_points}" if self.n_points > 1 else ""
        lines = [
            f"{self.runtime_class}  ({self.source})",
            f"  sweep point {self.point}{of_n}, {len(self.blocks)} synchronizer "
            f"blocks, {len(self.commands)} commands",
            f"  {self.length_ns:.1f} ns on {len(self.channels)} channels: "
            f"{', '.join(self.channels)}",
        ]
        gapped = [b for b in self.drawn_blocks if b.gap_after]
        if gapped:
            lines.append(f"  {self.dead_time_ns:.1f} ns dead across "
                         f"{len(gapped)} blocking block boundaries "
                         f"({100 * self.dead_time_ns / max(self.length_ns, 1):.1f}% "
                         f"of the sequence)")
        if self.unresolved:
            how = {"cache": "from cache", "override": "overridden", "unknown": "not known"}
            shown = {}
            for c in self.commands:
                if c.symbolic and c.static_length is None:
                    shown[self.register_label(c.symbolic)] = (
                        f"{c.length * self.ns_per_cycle:.0f} ns "
                        f"({how[c.resolution]})")
            lines.append(f"  {self.unresolved} register/DSP-driven length(s): "
                         + ", ".join(f"{n} -> {v}" for n, v in sorted(shown.items())))
        # a scheduled pulse whose memory load_pulse never wrote plays whatever was
        # left in that memory, not the pulse in the yaml (rule: fpga_pulse_duplication)
        unloaded = sorted(self.unloaded_pulses())
        if unloaded:
            lines.append("  SCHEDULED BUT NEVER LOADED: "
                         + ", ".join(f"{io}.{pl}" for io, pl in unloaded)
                         + " -- these play whatever the memory held")
        if self.truncated_points:
            lines.append("  point capture stopped at max_points")
        if self.used_saved_qmsmt is False:
            lines.append("  traced against the INSTALLED acadia_qmsmt "
                         "(the folder's saved copy was not used"
                         + (f": {self.saved_qmsmt_error}" if self.saved_qmsmt_error else "") + ")")
        return "\n".join(lines)

    def to_text(self, max_blocks=None):
        """Per-channel textual timeline, in ns."""
        out = [self.summary(), ""]
        drawn = self.drawn_blocks
        for blk in drawn[:max_blocks]:
            out.append(f"=== block {blk.index}  "
                       f"[{blk.start * self.ns_per_cycle:.1f} -> "
                       f"{blk.stop * self.ns_per_cycle:.1f} ns]  "
                       f"trigger={blk.trigger} blocking={blk.blocking}"
                       + (f"  barriers={len(blk.barriers)}" if blk.barriers else ""))
            for ch in self.channels:
                cmds = [c for c in blk.commands if c.channel == ch]
                if not cmds:
                    continue
                out.append(f"  {ch}")
                for c in cmds:
                    length = (f"<{self.register_label(c.symbolic)}>" if c.symbolic
                              else f"{c.length * self.ns_per_cycle:8.1f} ns")
                    out.append(f"    {c.start * self.ns_per_cycle:10.1f} ns  "
                               f"{'pad ' if c.is_padding else 'user'}  "
                               f"{c.kind:11s} {length}  {c.pulse or ''}")
            if blk.gap_after:
                out.append(f"  -> {blk.gap_after * self.ns_per_cycle:.1f} ns dead "
                           f"before the next block")
        if max_blocks is not None and len(drawn) > max_blocks:
            out.append(f"... {len(drawn) - max_blocks} more blocks")
        return "\n".join(out)


class UnsupportedSDK(RuntimeError):
    """The installed acadia lacks something the sequence viewer relies on."""


#: The acadia internals the viewer wraps or calls while it dry-runs a runtime.
SDK_NEEDS = (
    ("acadia.system", "DMASynchronizer", ("create_schedules", "merge_schedules", "__exit__")),
    ("acadia.system", "Acadia", ("compile", "attach", "run", "waveform_dma_command",
                                 "schedule_direct", "_bus_latency")),
    ("acadia.sequencer", "Sequencer", ("test", "loop", "repeat_until", "bus_read")),
    ("acadia.compiler", "Operation", ()),
    ("acadia.compiler", "ManagedResource", ()),
)


def check_sdk():
    """Raise UnsupportedSDK, naming what is missing and which acadia is installed, before a trace
    that would otherwise fail deep inside (or draw a different program) on an older acadia."""
    import importlib
    missing = []
    for module_name, class_name, attributes in SDK_NEEDS:
        try:
            klass = getattr(importlib.import_module(module_name), class_name)
        except (ImportError, AttributeError):
            missing.append(f"{module_name}.{class_name}")
            continue
        missing += [f"{class_name}.{name}" for name in attributes if not hasattr(klass, name)]
    if missing:
        import acadia
        try:
            from importlib.metadata import version
            installed = f"pyacadia {version('pyacadia')}"
        except Exception:                                            # noqa: BLE001
            installed = "acadia of unknown version"
        raise UnsupportedSDK(f"the installed {installed} ({list(acadia.__path__)[0]}) lacks what the "
                             f"sequence viewer needs: {', '.join(missing)}. Update acadia.")


def trace_runtime(runtime, point=0, envelopes=True,
                  capture_points=True, max_points=4096, single_iteration=True,
                  resolve_registers=None, register_names=None,
                  allow_instruments=False):
    """Dry-run ``runtime.main()`` and return the :class:`SequenceTrace`.

    The sequence is compiled once, so the schedule is shared by every sweep
    point; only the pulse data and the cache differ. With ``capture_points`` the
    dry run therefore continues through the whole sweep, snapshotting the DAC
    memories and the cache at each ``acadia.run()``, and any point can then be
    selected with :meth:`SequenceTrace.select_point` without tracing again.

    :param point: which point to select for display afterwards.
    :param capture_points: run the whole sweep and snapshot every point. With
        ``False`` the dry run stops at ``point``, which is quicker for one look at
        a huge sweep.
    :param single_iteration: force ``runtime.iterations = 1`` for the dry run.
        Iterations repeat the same points, so this is what keeps the run bounded
        -- the DR-tomography runtime is 96 points but 1.92M runs otherwise. The
        field is restored afterwards.
    :param max_points: snapshot cap; the dry run stops once it is reached.
    :param resolve_registers: ``{"REG0": cycles}`` to pin specific registers,
        overriding the cache. Use for a register fed by something with no static
        value -- a measurement result, say. ``trace.registers`` lists the names
        and where each is fed from.
    :param register_names: ``{"REG0": "t_echo"}`` display aliases, overriding the name
        already auto-derived from the runtime's own source (the variable a
        ``Register()``/``DSP()`` was assigned to, e.g. ``rounds_reg = a.sequencer()
        .Register()`` names it ``rounds_reg`` with no need to pass this at all --
        see ``_register_spy``). Only needed to relabel one, or when the source
        line isn't a plain assignment and nothing was auto-derived.
    :param envelopes: compute pulse waveforms as well as the schedule.
    :param allow_instruments: let the runtime reach the instrument server during the
        dry run. Off by default, because those calls move real hardware -- see
        :class:`~sequence_viz.dryrun.InstrumentAccessBlocked`.
    """
    from acadia import DataManager

    check_sdk()
    if already_traced(runtime):
        raise RuntimeError(
            "this runtime has already been traced -- construct a fresh one.\n"
            "Its Acadia holds the compiled sequencer program from the previous "
            "trace, and acadia.compile() compiles every sequencer instance, so a "
            "second pass fails on the stale one. Forcing it through would also be "
            "wrong: waveform memories and registers are allocated afresh each "
            "pass. Use trace_folder(), which builds a new runtime per call, or "
            "select_point() -- one trace already captures every sweep point.")

    raw_blocks = []
    pending_user_ids = []
    snapshots = []
    branch_stack = []
    state = {"runs": 0}

    orig_create = DMASynchronizer.create_schedules
    orig_merge = DMASynchronizer.merge_schedules
    orig_exit = DMASynchronizer.__exit__

    def spy_create(calls):
        schedules = orig_create(calls)
        pending_user_ids.append({id(c) for sub in schedules
                                 for cmds in sub.values() for c in cmds})
        return schedules

    def spy_merge(schedules, indeterminate_types):
        combined = orig_merge(schedules, indeterminate_types)
        # merge_schedules extended `schedules` in place with the alignment
        # dwells, so it now carries the barrier structure as actually compiled
        raw_blocks.append({
            "subschedules": [{ch: list(cmds) for ch, cmds in sub.items()}
                             for sub in schedules],
            "user_ids": pending_user_ids.pop() if pending_user_ids else set(),
            "conditional": tuple(dict(b) for b in branch_stack),
        })
        return combined

    def spy_exit(self, *a):
        before = len(raw_blocks)
        sequencer = getattr(getattr(runtime, "acadia", None), "_active_sequencer", None)
        instances = sequencer.Instruction.instances if sequencer is not None else None
        first = len(instances) if instances is not None else None
        try:
            return orig_exit(self, *a)
        finally:
            if len(raw_blocks) > before:
                raw_blocks[-1]["trigger"] = self._dma_trigger
                raw_blocks[-1]["blocking"] = self._dma_block
                if instances is not None:
                    # the instructions this block's exit emitted (its pushes, trigger, poll)
                    raw_blocks[-1]["instructions"] = (instances, first, len(instances))

    pool = {}          # content hash -> array, so unchanged memories are shared
    written_ids = set()   # id() of every waveform memory load_pulse writes

    # Patch the class the runtime's OWN io objects use, not the installed one: with
    # use_saved_qmsmt the runtime comes from the acadia_qmsmt saved in the data folder, so
    # `acadia_qmsmt.qmsmt.InputOutput` here is a different class object and patching it would
    # silently record nothing. Walk each io's MRO to the class that actually defines
    # load_pulse, so subclasses are covered too.
    def _load_pulse_owners(rt):
        owners = {}
        ios = list(getattr(rt, "_ios", {}).values())
        for io in ios:
            for base in type(io).__mro__:
                if "load_pulse" in base.__dict__:
                    owners.setdefault(base, base.__dict__["load_pulse"])
                    break
        if not owners:      # _ios not built yet -- fall back to the installed class
            try:
                from acadia_qmsmt.qmsmt import InputOutput
                owners[InputOutput] = InputOutput.__dict__["load_pulse"]
            except Exception:
                pass
        return owners

    def _target_memory(io, memory_arg):
        """The waveform memory a load_pulse call wrote to, if resolvable.

        ``memory`` may be a pulse name, a pulse-config dict, or a
        ``WaveformMemory`` already.
        """
        if memory_arg is None:
            return None
        if getattr(memory_arg, "__array_interface__", None) is not None \
                or hasattr(memory_arg, "array"):
            return memory_arg
        name = memory_arg.get("name") if isinstance(memory_arg, dict) else memory_arg
        if not isinstance(name, str):
            return None
        return (io._pulse_cache.get(name) or {}).get("memory")

    def _make_spy(orig):
        def spy_load_pulse(self, memory=None, *a, **k):
            out = orig(self, memory, *a, **k)
            try:
                target = _target_memory(self, memory)
                if target is not None:
                    written_ids.add(id(target))
            except Exception:      # never let bookkeeping break a dry run
                pass
            return out
        return spy_load_pulse

    def on_run(self, *a, **k):
        if not capture_points:
            if state["runs"] >= point:
                raise StopDryRun()
            state["runs"] += 1
            return
        snapshots.append(_snapshot(runtime, pool, written_ids) if envelopes
                         else {"memories": {}, "written": set(),
                               "cache": _cache_words(runtime)})
        state["runs"] += 1
        if len(snapshots) >= max_points:
            raise StopDryRun()

    restore_iterations = _MISSING = object()
    if single_iteration and capture_points and hasattr(runtime, "iterations"):
        restore_iterations = runtime.iterations
        runtime.iterations = 1

    # the reads that build the trace (pulse caches, config envelopes) have to
    # happen before the runtime's state is put back, so everything is inside.
    # the defaults below are set inside too, so they get cleaned up with it.
    with preserved_runtime_state(runtime):
        if not hasattr(runtime, "data_manager"):
            runtime.data_manager = DataManager()
        if not hasattr(runtime, "local_directory"):
            runtime.local_directory = "."

        DMASynchronizer.create_schedules = staticmethod(spy_create)
        DMASynchronizer.merge_schedules = staticmethod(spy_merge)
        DMASynchronizer.__exit__ = spy_exit
        load_pulse_owners = _load_pulse_owners(runtime)
        for _cls, _orig in load_pulse_owners.items():
            _cls.load_pulse = _make_spy(_orig)
        source_names = {}
        orig_managed_call, managed_spy = _register_spy(source_names, _runtime_source_file(runtime))
        ManagedResource.__call__ = managed_spy
        try:
            with hardware_stubbed(on_run, runtime=runtime,
                                  allow_instruments=allow_instruments), \
                 branch_recorder(branch_stack):
                try:
                    runtime.main()
                except StopDryRun:
                    pass
        finally:
            DMASynchronizer.create_schedules = staticmethod(orig_create)
            DMASynchronizer.merge_schedules = staticmethod(orig_merge)
            DMASynchronizer.__exit__ = orig_exit
            for _cls, _orig in load_pulse_owners.items():
                _cls.load_pulse = _orig
            ManagedResource.__call__ = orig_managed_call
            if restore_iterations is not _MISSING:
                runtime.iterations = restore_iterations

        if not raw_blocks:
            raise RuntimeError(
                "no synchronizer blocks were traced -- main() never reached a "
                "channel_synchronizer, or it stopped earlier than expected")

        trace = _build_trace(runtime, raw_blocks)
        trace.register_overrides = dict(resolve_registers or {})
        # source_names are read straight off the runtime's own Register()/DSP() call
        # sites (see _register_spy); an explicit register_names entry overrides one.
        trace.register_names = {**source_names, **dict(register_names or {})}
        trace.truncated_points = bool(max_points) and len(snapshots) >= max_points
        if capture_points:
            trace.snapshots = snapshots
            selected = point
        else:
            # only the requested point was reached, so it is the only snapshot
            # the cache is kept even without envelopes: timing and conditions need it
            trace.snapshots = [_snapshot(runtime, pool, written_ids) if envelopes
                               else {"memories": {}, "written": set(), "cache": _cache_words(runtime)}]
            trace.point_offset = point
            selected = 0

    trace.select_point(selected)
    return trace


def _cache_words(runtime):
    """Every sequencer-cache word currently set, by absolute word index."""
    words = {}
    for instance in runtime.acadia.CacheArray.instances:
        array = getattr(instance, "_array", None)
        if array is None:
            continue
        for offset, value in enumerate(np.asarray(array).reshape(-1)):
            words[instance.index + offset] = int(value)
    return words


def _snapshot(runtime, pool, written_ids=()):
    """DAC memory contents and cache words as of right now.

    A memory counts as written when ``load_pulse`` wrote it (``written_ids``, ``id()``s
    collected by the spy installed in :func:`trace_runtime`) or when its bytes no longer hold
    the dry run's fill (``dryrun.UNWRITTEN_BYTE``): a runtime that copies samples in directly
    counts, and a deliberately zero pulse is told apart from a memory nothing touched.
    """
    memories = {}
    written = set()
    for io_name, io in runtime._ios.items():
        if not io.channel.is_dac:
            continue
        for pulse, entry in io._pulse_cache.items():
            memory = entry.get("memory")
            if memory is None or getattr(memory, "__array_interface__", None) is None:
                continue
            array = np.array(memory.array, copy=True)
            raw = array.reshape(-1).view(np.uint8)      # the bytes, without another copy
            if id(memory) in written_ids or not raw.size or np.any(raw != UNWRITTEN_BYTE):
                written.add((io_name, pulse))       # by load_pulse or any other write
            else:
                array = np.zeros_like(array)        # never written: no pulse data of its own
            digest = (array.shape, array.tobytes())
            memories[(io_name, pulse)] = pool.setdefault(digest, array)
    return {"memories": memories, "written": written, "loads_recorded": True,
            "cache": _cache_words(runtime)}


def _pulse_address_map(runtime):
    """(channel number, word address) -> (io name, pulse name) for scheduled pulses."""
    names, spc = {}, {}
    for io_name, io in runtime._ios.items():
        if not io.channel.is_dac:
            continue
        width = io.channel.interface_width_bytes
        spc[str(io.channel)] = getattr(io, "_samples_per_cycle", None)
        for pulse, entry in io._pulse_cache.items():
            mem = entry.get("memory")
            if mem is not None and getattr(mem, "_resource", None) is not None:
                names[(io.channel.num(), mem._resource._resource_id // width)] = \
                    (io_name, pulse)
    return names, spc


def _build_trace(runtime, raw_blocks):
    """Build the structure. Times are filled in by :meth:`SequenceTrace.relayout`,
    which is re-run whenever a point with different register values is selected."""
    acadia = runtime.acadia
    addr_names, spc = _pulse_address_map(runtime)

    channel_ios = {}
    for io_name, io in runtime._ios.items():
        channel_ios.setdefault(str(io.channel), []).append(io_name)

    trace = SequenceTrace(
        ns_per_cycle=1e9 / acadia.sequencer_clock_frequency(),
        runtime_class=type(runtime).__name__,
        channel_ios=channel_ios,
        samples_per_cycle=spc,
    )
    trace.addr_names = addr_names
    trace.channel_nums = {str(io.channel): io.channel.num() for io in runtime._ios.values()}
    for index, raw in enumerate(raw_blocks):
        block = Block(index=index, start=0, length=0,
                      trigger=raw.get("trigger", True),
                      blocking=raw.get("blocking", True),
                      conditional=raw.get("conditional", ()),
)
        for sub in raw["subschedules"]:
            group = []
            for ch, cmds in sub.items():
                ch_name = str(ch)
                if ch_name not in trace.channels:
                    trace.channels.append(ch_name)
                for c in cmds:
                    # Usually {"length": n, "address": a}. A command whose whole DMA word
                    # is supplied at runtime instead carries {"command": BUS_DATA} and no
                    # length or address at all -- randomized benchmarking picks its
                    # Clifford that way. Nothing about it is knowable off-hardware, so it
                    # is treated as a symbolic length like a register-driven dwell.
                    raw_len = c["length"] if "length" in c else c.get("command")
                    symbolic = length = static_length = None
                    if isinstance(raw_len, (int, np.integer)):
                        length = int(raw_len) + (1 if c.get("length_is_minus_one")
                                                 else 0)
                    else:
                        # A readable label either way (acadia's own barrier-padding
                        # arithmetic -- a channel dwelling `max(other lengths) - its
                        # own`, say -- builds an Operation tree even when every operand
                        # is already a known literal) instead of raw repr(). When it
                        # DOES fold to a plain number, that is kept alongside for
                        # register_summary() to declutter with -- see
                        # Command.static_length for why it stops there.
                        symbolic = describe_operation(raw_len)
                        folded = _operation_value(raw_len)
                        if (isinstance(folded, (int, np.integer, float, np.floating))
                                and not isinstance(folded, bool)):
                            static_length = int(folded)
                    io_name = pulse = None
                    address = c.get("address")
                    if address is not None:
                        io_name, pulse = addr_names.get(
                            (ch.num(), address), (None, None))
                    group.append(Command(
                        channel=ch_name,
                        kind=KIND.get(c["command_type"], str(c["command_type"])),
                        start=0, length=length, symbolic=symbolic,
                        static_length=static_length,
                        direct="length" not in c and "command" in c,
                        length_offset=1 if symbolic and c.get("length_is_minus_one") else 0,
                        is_padding=id(c) not in raw["user_ids"],
                        pulse=pulse, io_name=io_name, address=address))
            block.subschedules.append(group)
            block.commands.extend(group)
        trace.blocks.append(block)

    _compute_config_envelopes(runtime, trace)
    try:
        from .emulator import emulation_input
        trace.emu = emulation_input(acadia, raw_blocks)
    except Exception as exc:
        trace.emu_error = f"{type(exc).__name__}: {exc}"
    return trace


INT16_FULL_SCALE = 2 ** 15 - 1


def _compute_config_envelopes(runtime, trace):
    """Nominal waveform per pulse, from the config.

    The per-point *loaded* waveforms come from the snapshots instead -- read
    straight out of DAC memory, which under ``fake_attach`` is a host buffer
    holding exactly what ``load_pulse`` wrote.
    """
    wanted = {(c.io_name, c.pulse) for c in trace.commands
              if c.io_name is not None and c.pulse is not None}
    for io_name, pulse in wanted:
        try:
            trace.envelopes[(io_name, pulse)] = runtime.io(io_name).compute_pulse(
                pulse, return_raw=False)
        except Exception:
            pass
