# sequence_viz

Visualize the pulse sequence a `QMsmtRuntime` compiles — from a live runtime
object or from an archived data folder. No hardware required.

```python
import sequence_viz as sv

view = sv.explore_folder("/path/to/data_folder")   # interactive, drag to zoom
fig, ax, trace = sv.plot_folder("/path/to/data_folder")   # static figure
```

## Layout

| file | role |
|---|---|
| `tracing.py` | the decompiler: runs the runtime off-hardware, builds a `SequenceTrace` |
| `dryrun.py` | hardware stubs + host-memory `fake_attach` |
| `folder.py` | reconstruct a runtime from a data folder |
| `compiled_log.py` | decode `compiled.log`; cross-check a trace against it |
| `plotting.py` | `draw()` — the zoom-aware renderer; `plot_trace()` for a static figure |
| `interactive.py` | `SequenceView` — drag-box zoom, scroll, pan, reset |
| `notebooks/` | `explore_sequence.ipynb` (interactive), `visualize_sequence.ipynb` (static) |
| `validation/selftest.py` | hardware-free regression: traces archived folders, checks each against its own `compiled.log`, exercises every render option |
| `docs/MAINTENANCE.md` | the workflow to update the visualizer when acadia/acadia_qmsmt change (symptom → coupling point → fix → re-validate) |
| `docs/TIMING_MODEL.md` | how the tracer times DMA commands, and where each number comes from in the gateware |
| `validation/` | the regression net for acadia/acadia_qmsmt drift: loopback test runtime, deploy/measure/compare scripts, measured results — run these when those packages change (`validation/README.md`) |
| `docs/DEVELOPER_NOTES.md` | maintainer notes: known issues, gotchas, open items |

`tracing`/`folder`/`compiled_log` are pure data — no matplotlib. Nothing in this package
imports PyQt5; the Qt wrapper lives in acadia_gui (see *In acadia_gui* below).

## How it works

`Acadia.__init__` touches no hardware — every `/dev/mem` mapping happens in
`attach()`. So the module stubs out `attach`, the RFDC/NCO calls and `run()`,
backs each managed memory pool with a host `bytearray`, and lets `main()` run
normally up to the first `acadia.run()`.

Every timing-relevant operation — `schedule_pulse`, `dwell`, the ADC capture
inside `measure` — funnels through `Acadia.channel_synchronizer`. On block exit,
`DMASynchronizer.merge_schedules` does the barrier reconciliation and returns the
per-channel command list with lengths in cycles. **We hook that function rather
than reimplementing its timing model**, so the picture is what the FPGA plays.
It also extends the subschedule lists in place, so reading them back afterwards
exposes the alignment dwells acadia inserted — that is why barrier padding is
visible and distinguishable from your own dwells.

Pulse envelopes come from `InputOutput.compute_pulse`, which is pure numpy.

## Interactive view

```python
%matplotlib widget          # in a notebook; without this the canvas gets no events
view = sv.explore_folder(folder)
view.ax.figure
```

| gesture | action |
|---|---|
| drag a box | zoom to that time window; a tall box also restricts the lane range |
| double-click | reset |
| `r` | reset |
| scroll | zoom the time axis about the cursor |
| shift + drag | pan |

Zooming **re-renders** rather than rescaling: `draw()` receives the visible window
and picks the label density, the ns/µs unit and whether to draw envelopes from it,
culling marks outside. That is what makes deep zoom useful — at a 200 ns window you
can see that two readout pulses have different ramp lengths.

Scriptable: `view.set_window(t0_ns, t1_ns)`, `view.reset()`, `view.xlim_ns`.
matplotlib's own toolbar still works; this yields to it while its zoom/pan tool is
armed.

## In acadia_gui

`SequenceView` (in `interactive.py`) is pure matplotlib event handling, so the same class
drives an ipympl canvas in a notebook and a `FigureCanvasQTAgg` in Qt — one implementation of
the zoom/pan behaviour to keep correct. The Qt wrapper that embeds it in acadia_gui lives
**in acadia_gui** (`gui/sequence_view.py`), not in this package, which is why nothing here
imports PyQt5.

That wrapper's `load_folder(path)` never raises — a non-data folder or a trace failure is
reported in the widget. Folder loading goes through `acadia_qmsmt.utils.saved_runtime_loader`
(the same path the GUI's plot view uses); `use_saved_qmsmt` defaults to the folder's own
`acadia_qmsmt.py` and falls back to the installed package, ending up on
`trace.used_saved_qmsmt` and in `trace.summary()`.

## Sweep points

The sequence is compiled **once**, so every sweep point shares one schedule —
only the pulse data and the cache differ. So one dry run captures them all: at
each `acadia.run()` the DAC memories and the sequencer cache are snapshotted, and
any point can then be selected with no re-tracing.

```python
trace = sv.trace_folder(folder)      # 96 points in 0.06 s
trace.n_points                       # 96
trace.select_point(42)               # ~0.05 ms
view.set_point(42)                   # same, and redraws
```

Two things make this practical:

- **`iterations` is forced to 1** for the dry run (restored afterwards). Iterations
  just repeat the same points — the DR-tomography runtime is 96 distinct points but
  1.92M runs otherwise. `trace.iterations_forced` records it.
- **Snapshots are deduplicated** by content, so unchanged memories are shared: the
  beam-splitting run's 3362 points hold 40344 memory references but only 212
  distinct arrays, 0.29 MB total.

`max_points` (default 4096) caps the capture; `trace.truncated_points` and
`summary()` say when it was hit. `capture_points=False` reverts to stopping at a
single point, which is quicker for one look at a huge sweep.

### Register-driven lengths resolve themselves

A dwell driven by a `Register` has no length at compile time (`REG0` in T1). But
the register is loaded *from the cache*, and the cache is captured per point — so
the real value is available:

```
T2 echo:  point  0: REG0 = 50.0 ns    -> sequence   3225 ns
          point 25: REG0 = 50050.0 ns -> sequence 103225 ns
          point 50: REG0 = 100050.0 ns-> sequence 203225 ns
```

The mapping is read out of the compiled program, which spells a register load as
an address write followed by the data landing in the register:

```
001D0000 -> BUS_ADDR  |  REG0 -> NONE      <- cache base + word index
BUS_DATA -> REG0      |  REG0 -> NONE
```

So each register is tied to its *own* cache word — no single-register restriction.
`trace.registers` reports what was found, and a register fed by something other
than the cache (a CMACC accumulator, i.e. a measurement result) is named but has
no static value:

```python
trace.registers        # {"REG0": {"source": "cache[0]", "cache_word": 0}}
trace.register_label("REG0")           # "REG0 = cache[0]"
```

A length comes from what the program loads at the selected point. `Command.resolution`
records which applied, and `summary()` reports it per register:

| `override` | a pin, `resolve_registers={"REG0": 400}` or `trace.register_overrides`, in cycles |
| `cache` | the value the program loaded at this sweep point |
| `unknown` | the value comes from a measurement: drawn cross-hatched |

### Arithmetic on a register resolves too

The layout executes the program, so a register computed from the cache
(`flag.load(rounds_reg & (1 << (k - 1)))`) carries its real value at every test, and
stepping `point` follows it: in a runtime that sweeps the round count this way, the drawn
timeline grows round by round.

### Pinning a measurement-fed register

A register fed by live hardware — `qubit_e = measurement & QUADRANT_2` — has no value
off-hardware, so the branch it gates is decided as if the measured bits were 0 and marked
guessed. Pin it and every read of the register returns the pinned value:

```python
trace.register_overrides["REG0"] = 0        # or the bit the runtime masks for
trace.relayout()
```

`trace.register_summary()` lists what is worth pinning, under the runtime's own variable
name; in the GUI these are the Registers panel's spin boxes, where the minimum reads
`auto` (no override) so a deliberate pin to 0 is distinguishable from an unset box. With
two such registers gating a feedforward, pinning both selects each of the four paths
exactly, with nothing left assumed. Note the units differ by kind: a
length override is in cycles, a condition register's is the raw register word.

`register_names={"REG0": "t_echo"}` sets a display alias — though usually there is
nothing to set: every `Register()`/`DSP()` is named after the runtime's own variable
(`t_echo = a.sequencer().Register()` is enough on its own), read straight off that
call site's source line. `register_names` only overrides one, or fills in a name for
a call site that isn't a plain assignment (a tuple-unpack, an attribute target).

A symbolic length that turns out to be pure arithmetic over already-known numbers —
acadia's own barrier-padding `max(a, b) - c`, most commonly — is not a register at
all, and does not appear in `register_summary()` or the GUI's register panel; only
genuine register/DSP-driven quantities do. It stays symbolic on the timeline itself
(cross-hatched, at a placeholder width) rather than being laid out at that resolved
length: the schedule this is read from can carry such a padding entry without acadia
ever emitting a matching DMA instruction for it, so trusting the folded number for
*layout* invents commands `compare_with_compiled_log` then can't find in the archive.

## Inter-block dead time

A **blocking** `channel_synchronizer` does not hand off seamlessly. At block exit
`DMASynchronizer.__exit__` emits the DMA trigger, a `bus_read` of `dma_running`,
and a `repeat_until` that holds the PC until the mask clears. Only once that poll
releases does the sequencer push the next block's commands, pad with the
FIFO-latency NOPs from `calculate_trigger_delay`, and trigger again. All of it is
dead air on every channel, and the visualizer accounts for it.

**Validated against hardware.** The 4-channel DAC→ADC loopback (teak,
`validation/timing_validation.py`) measures pulse intervals directly. The 63 cases in
`validation/loopback_timing_cases.py` are one per distinct program (no two run the same
constructs along the same executed path with the same polls). On 2026-12-03 they agree on all
230 measured intervals to under 1 ns, except `detune_pair` (2.2 ns), a documented edge
*measurement* systematic of its slow-ramp detuned pulses. Some of them:

```
case                       intervals  worst err   what it checks
blocks_n                           8    0.06 ns   blocking boundaries in a row
two_blocks_1ch/2ch/3ch         1/2/3   ≤0.06 ns   1-3 DMA pushes in the next block
register_dwell                     4    0.02 ns   a length from a register
stretch_two_blocks_same            4    0.16 ns   a stretched pulse
loop_n                             4    0.04 ns   loop back-edge (taken branch)
test_true / test_false           8/4   ≤0.10 ns   test arm taken / skipped
test_true_nospec                   8    0.13 ns   speculation=False, taken arm
batch_drain_almost                 2    0.05 ns   block=False batch, almost-empty drain
rb_stream_uniform                  7    0.78 ns   cache-pointer gate stream
measure_dma_wait_cmacc             1    0.00 ns   CMACC result poll after a capture wait
cmacc_feedback_200_40             10    0.04 ns   CMACC poll after 40 cache reads
fifo_capacity                     16    0.11 ns   descriptor FIFO overflow (34 kept)
fifo_almost_full_wait              1    0.00 ns   almost-full flag threshold
random_seq                        29    0.12 ns   a generated composition
```

Run `timing_validation.py --revalidate` for the full table.

A blocking boundary is a poll on `dma_running`, which the sequencer runs as a PC hold.
The dead time after a block follows from the gateware (`docs/TIMING_MODEL.md`):

| term | where it comes from |
|---|---|
| status path | the last sample leaves the DMA, `running` clears, the running dataport and the decoder's read register pass it on, and the hold releases: the next instruction executes 5 cycles after the last output cycle |
| instructions | the instructions the sequencer executes up to the next `Trigger DMAs`, plus 3 per taken branch (fetch refill) |
| trigger path | the first sample leaves 4 cycles after the trigger instruction (bus register, trigger dataport, descriptor load, output register) |

The emulator runs these registers cycle by cycle (`emulator.py`); the table is what they add
up to. A poll that is already satisfied when it first executes falls through in one cycle.

At 200 MHz (5 ns/cycle) that lands at **55–100 ns per blocking boundary** on the
runtimes checked. Real cost varies with the sequence:

```
SimulBus  25 blocks   280 ns dead  ( 0.6%)
DR tomo    5 blocks   340 ns dead  ( 1.0%)
Chevron    5 blocks   340 ns dead  (12.1%)
T2E        5 blocks   285 ns dead  ( 9.1%)
```

**Non-blocking blocks get no gap** — their commands queue in the DMA FIFO and play
back-to-back. That is precisely why batching with `block=False` avoids this cost,
and the plot shows the difference directly.

Nothing in this is fitted. The boundary is good to **a small fraction of a cycle** on
every loopback case; a gateware change that moves any of these numbers shows up as
whole-cycle errors in `--revalidate`.
Per-block numbers are on `block.gap_after` / `block.gap_breakdown`, the
total on `trace.dead_time_ns`, and the band is drawn in the plot (`show_gaps=False`
to hide).

## Checking a trace against what actually ran

`compiled.log` in the folder is the compiled sequencer program. It can be decoded
with no execution at all, and used to verify the re-trace:

```python
sv.compare_with_compiled_log(trace, folder)
# {'match': True, 'blocks': 25, 'triggers': 25,
#  'commands_retrace': 217, 'commands_archive': 217, ...}
```

This doubles as a regression test: edit a runtime, re-trace, and diff against a
known-good archived run.

## Reading the plot

### Color

`color_by="memory"` (default) gives **one hue per waveform memory**, keyed on
`(channel, address)`. Two `schedule_pulse` calls that share a memory necessarily
play the same samples, so they share a hue; duplicates made to hold different
phases or amplitudes get their own; and two pulses that merely share a *name* on
different channels no longer collide — `swap` on `qubit1_bs_stimulus` (80 ns,
scale 0.74) and on `qubit2_bs_stimulus` (170 ns, scale 0.21) are different pulses
and now look it.

A run can hold more memories than the palette has slots (12 in one beam-splitting
run, against 8 hues). Rather than invent a 9th hue the palette wraps and the
second generation is drawn with a dark outline, so identity stays unambiguous.
Legend entries are named by pulse, prefixed with the channel only when that name
is ambiguous (`DAC9/swap`).

`color_by="name"` restores name-keyed color (one hue per name everywhere, merged
across channels); `color_by="channel"` gives one hue per lane.

### Envelope

Shapes are real, not decorative — but read the options, because the default trades
amplitude fidelity for shape legibility.

| option | values | meaning |
|---|---|---|
| `envelope_source` | **`memory`**, `config` | `memory` reads the DAC waveform memory, i.e. the samples actually loaded at this sweep point — swept scale, detune and phase included. `config` recomputes from the yaml, which ignores anything `load_pulse` overrode (the nominal pulse) |
| `envelope_scale` | **`per-pulse`**, `channel`, `shared`, `absolute` | `per-pulse` normalises each pulse to its own peak, so every bar is full height and **amplitude is not readable**. The others divide by the loudest pulse on that DAC over all captured sweep points / anywhere over all captured sweep points / DAC full scale, making heights comparable |
| `envelope_mode` | **`magnitude`**, `iq` | `magnitude` draws `\|s\|`, which hides detune, phase and the DRAG quadrature entirely — a −131 MHz detuned pulse looks flat-topped. `iq` draws I and Q about the lane centre and shows all three |

`trace.envelope(io_name, pulse, source)` gives the samples directly; the memory
source falls back to the config when a pulse was never loaded.

### Marks

| mark | meaning |
|---|---|
| filled bar | a pulse; the line on top is its envelope |
| dark outline on a bar | palette wrapped — a second-generation hue |
| bar labels | pulse name |
| hatched `///` grey | dwell acadia inserted to align channels at a barrier |
| plain grey | a dwell you scheduled |
| white outlined bar | ADC capture window |
| cross-hatched | a length from a measured value: not known off-hardware (pin the register to draw one) |
| dotted vertical | barrier inside a synchronizer block |
| dashed violet box | conditional region; captioned with its condition, plus `— guessed` when the branch could not be decided |
| pink band | inter-block dead time — see above |

Above ~400 bars in view, per-bar labels and envelopes are dropped — they are
unreadable at that density and drawing them makes dragging feel sticky. Zoom in
and they come back.

## Limits

- **Amplitude is hidden by the default `envelope_scale="per-pulse"`.** Switch to
  `channel`/`shared`/`absolute` to read it.
- **A memory reloaded per run shows one point's contents.** A tomography
  placeholder rewritten every run (`swap_copy1` in the DR-tomography runtime) is
  drawn with whatever the selected point loaded; nothing on the plot flags that
  it is 1 of N. Step `point` to see the others.
- **Tracing the same runtime object twice fails** (`Processor data is non-empty`) —
  `main()` recompiles onto a sequencer that already holds a program. `trace_folder`
  builds a fresh runtime each call, so this only bites when reusing a live object.
- **The timing is read off the gateware**, not measured at run time, so a gateware change
  would not raise any error. `docs/TIMING_MODEL.md` lists what the emulator models;
  re-check with `timing_validation.py --revalidate`.
- **A decision on a measured value is a guess.** A `test`, `loop` exit or `repeat_until`
  exit that depends on a measurement is decided as if the measured bits were 0 (one
  consistent value, so complementary tests draw exactly one arm), captioned `— guessed`,
  and listed in `trace.assumed_paths`; everything after the first such decision
  (`trace.assumed_from`) is drawn on that guess. Decide it with a pin, without re-tracing:
  `trace.path_choices[key] = False; trace.relayout()`, or `trace.loop_counts[key] = n`
  (`key` from `control_flow_summary()`).
- **`test(speculation=False)` hangs the board on its skipped arm (KI_004).** The trace shows
  the same: the program restarts at address 0 and the layout stops with "did not halt".
- **Readout kernel `.npy` files are not archived** with the folder. If one has
  moved, window loading fails; this does not affect the timeline.
