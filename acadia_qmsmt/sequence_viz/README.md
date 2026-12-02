# sequence_viz

Visualize the pulse sequence a `QMsmtRuntime` compiles — from a live runtime
object or from an archived data folder. No hardware required.

```python
import sequence_viz as sv

view = sv.explore_folder("/path/to/data_folder")   # interactive, drag to zoom
fig, ax, trace = sv.plot_folder("/path/to/data_folder")   # static figure
```

## Merge with `dev/seq_viz_update` — 2026-12-01

`frozone` (and `frozone_gui`) now start from Chao's `dev/seq_viz_update`: everything outside
`sequence_viz/` (SDK, runtimes, analysis) is his branch unchanged. Inside `sequence_viz/` the
timing engine stays this branch's (the instruction emulator and its validation suite), because on
the same archived board runs it is the one that matches the hardware:

| `--revalidate`, frozone's 97 archived loopback cases | marker intervals | mismatches | worst |
|---|---|---|---|
| this engine (frozone tip, and this merge) | 134 | 0 | 0.45 ns |
| Chao's engine (`dev/seq_viz_update` tip) | 140 | 9 | 105 ns |

Chao's misses are the measurement-completion (CMACC) wait and the `trigger=False` queued-input
chains, the GKP loop pattern. On the 25 generic fixtures of the 2026-11-04 branch review this
engine passes 23 and Chao's 14 (wrong conditionally stored DMA pulse, wrong streamed rows).

Taken from Chao's branch into this engine:
- a data folder is traced from `kwargs.json` without reading its recorded data (`folder.py`), and
  opening one writes no `__pycache__` into it (`utils/saved_runtime_loader.py`);
- `channel` / `shared` amplitude scaling uses the loudest pulse over ALL sweep points
  (`SequenceTrace.peak_over_points`), so bar heights stay comparable while stepping;
- the hover tooltip repaints only the area it covers (faster on high-DPI displays), and a canvas
  resize re-renders so the lane labels are refit (`interactive.py`);
- in the GUI panel: the point slider under the plot with Left/Right arrow stepping, an "A" button
  per control-flow row that drops its pin, and "absolute" as the default amplitude scale.

Not taken: Chao's `docs/TIMING_MODEL.md` (it documents his timing model, which this engine does not
use, e.g. "push to pullable 5 cycles" against the board-measured push + 2 here) and his
control-flow schema / tab drawing, which is built on that model. His three new loopback case
definitions (`counted_pair_train`, `xeb_cycle_cz`, `xeb_cycle_ref`) have no archived board runs on
this machine and are not in `validation/loopback_timing_cases.py` yet.

Checks on the merged pair: `--revalidate` 134 intervals / 97 cases, 0 mismatches, worst 0.45 ns;
`--dryrun all` 83/83; `selftest.py` 11/11 folders; `emulator_vs_trace.py --selftest-folders`
55 point comparisons, 0 disagreements; `render_validation.py` 82 cases, 0 disagreements;
`gui_validation.py` (merged `frozone_gui` panel) 14 folders, 0 with problems; acadia_gui smoke test
238/238. Known and unchanged by the merge: on the XEB `DualRail_XEB_2DR/reference/260807/200632`
folder, after the control fuzz leaves a loop pinned, the tab `@19.2 x0` has no matching panel row
(7 problems on the frozone tip; the merged run is clean only because the fuzz now also clicks the
"A" buttons, which clear the pin -- with those clicks skipped the same 7 problems appear); `conditional_register_dma.py` and `register_minus_one.py` fail
under the emulator (they pass with `SEQVIZ_LAYOUT=machine`), and the 2026-11-04 fixtures
`length-minus-one` pin/pointer cases (2 of 25).

### Sweep of the CSWAP / Z2 round-1 runs — 2026-12-02

`data/claude/20261116/cswap_z2_symmetric/round1`: 7,609 runs of 26 runtime classes in 53 code
versions (class + `runtime.py` size). Checked the newest run of every experiment folder, up to 8 per
code version: 225 runs, all 26 classes. Per run: the re-trace against its `compiled.log` and,
instruction by instruction, its `assembled.log`; the emulator against the drawing at up to 5 points
(952 comparisons, 0 disagreements); every draw option and three zooms; and the run loaded in the
SeeQuence panel with the point box moved to the first, middle and last point (598 point changes,
0 panel faults). Result: 225 / 225 OK.

It found one checker bug: `compiled_log.compare` required as many `Trigger DMAs` in the archive as
traced blocks, but a block queued with `trigger=False` has no trigger of its own (the counting
loop: 53 blocks = 38 triggered + 15 queued, 38 triggers archived). It now compares the triggers
with the triggered blocks and reports `blocks_queued`; the 27 counting runs
(FourCavityNumberMeasurement, Z2HiggsSimulation) it had flagged have identical command lists and
now match.

## Default reset paths and batched shots — 2026-11-01

The GKP report at `msmt_workbench/rfsoc/msmt/loopback_measurements/gkp/`
`CADENCE_SEEQUENCE_AND_DATA_2026-11-01.md` records two display fixes:

- Unknown scalar comparisons now share the default register value zero. An
  equality and its opposite select one possible path, while both stay marked
  assumed. This follows the compiler's complementary comparison predicates;
  no experiment name, classifier outcome or latency constant is inferred.
- The GUI has a default-on **one shot per loaded setting** control. It passes
  `overrides={"shots_per_load": 1}` to the existing folder tracer; this is only
  a visualization override. Disable it and Reload to inspect raw shot points.
  The core tracing API's raw-shot behavior is unchanged. Capture-limit warnings
  are now visible rather than clearing the status line.

The old default took both `REG0 != 0` and `REG0 == 0` bodies, so it queued a pi
and a zero pulse on the qubit line, and showed its CD 30 ns late. It also
underestimated the cycle by 10 ns. The corrected default, explicit g and
explicit e all give the independently measured 3.075 us period for the tested
5/20 ns-gap geometry. No SDK command emission or timing coefficient changed.
Validation checks nine complementary predicate pairs, 27 known-value pairs,
two explicit alternatives, all 320 saved cadence settings and 615,000 recorded
FPGA intervals. The unrelated AllXY GUI interaction gate passes too.

## THE RULE: SeeQuence never hardcodes

**SeeQuence is a decompiler, not a recogniser.** Every number it draws must be *derived* from
the compiled program and the captured cache. A pulse name, channel index, DAC number, runtime
class, address, length or step count written into `sequence_viz` source is a bug **even when the
picture looks right** — it makes the viewer agree with the one run you tested and silently lie
about every other.

```python
# WRONG -- the viewer now only works for this one experiment
if command.pulse == 'Q1C1_swap_count_stretch':
    length = 154
if dac == 10:
    length = cache[637]

# RIGHT -- read it out of the program/cache, keyed on KIND and on what the data says
word = _pointer_length(trace, placement, command, seen)
if command.kind in ('CONST_CONT', 'ARB_CONT', 'DWELL'):
    # Acadia can issue either a true length or an already encoded length - 1.
    length = int(word) + int(command.length_is_minus_one)
else:                                       # a packed waveform_dma_command
    length = (int(word) & 0xFFFF) + 1
    pulse  = (trace.addr_names or {}).get((dac, int(word) >> 16))
```

The **only** literals allowed are protocol facts that come from acadia itself and hold for every
program: the DMA packing `(address << 16) | (length - 1)` (hence `>> 16` and `& 0xFFFF`),
acadia's own command-kind names (`ARB`, `ARB_CONT`, `CONST_CONT`, `DWELL`), and `ns_per_cycle`.
The two genuinely *measured* constants are the documented exception and live in one place with
their provenance: [`docs/EMPIRICAL_CONSTANTS.md`](docs/EMPIRICAL_CONSTANTS.md).

Why it is stated this strongly: a hardcoded value does not fail loudly. It produces a picture
that is right for the run you tested and wrong for the next one — and SeeQuence is the tool
people use to decide whether a sequence is correct. A viewer that can be wrong silently is worse
than no viewer at all.

**How to test for it:** trace at least two runs with *different* configs — different pulse names,
ladder depth, step counts, channels — and check both. If a change only helps one of them, it is
recognition, not decoding, and it does not belong in `sequence_viz`.

## Register length convention (2026-10-30)

Preserve `length_is_minus_one` when capturing a symbolic command. When true,
a resolved register value w plays w+1 clocks, including w=0. Constant lengths
already receive that conversion at capture; packed ARB words receive it when
decoded. Do not add it twice. Dropping the flag shortened a GKP A/B cycle by
two clocks in the viewer; board periods were correct. The independent
`validation/register_minus_one.py` compares constants, fixed-cache and pointer
loads through the existing Acadia API. No change to `qmsmt.py` is required.

This is a command-format rule, not a latency fitted to GKP. Its source chain is:

1. [SDK `command_dma`](../../../acadia/pyacadia/acadia/system.py) writes
   `length` unchanged when `length_is_minus_one=True`, otherwise `length-1`.
2. [FPGA DMA](../../../acadia/logic/src/acadia_dma.vhd) documents the field as
   `length-1` (lines 12–24), loads `descriptor_lm1` (261/271), decrements it
   each running clock (277), and completes at zero (218). A stored zero is
   therefore one clock.
3. The viewer retains the flag, resolves the register/cache value, and adds
   one exactly once. Packed waveform words already contain the same convention.

The separate branch penalty also comes from the
[sequencer FPGA](../../../acadia/logic/src/acadia_sequencer.vhd),
`instruction_proc` (228–295): a taken branch clears the instruction pipeline
and refills it. With the current one-stage fetch setting, one skipped-test
jump instruction plus three refill clocks costs four clocks. Loopback markers
check that prediction. Reset simplification on 2026-10-31 changes runtime
dwells only; it adds no viewer latency correction or experiment-specific rule.

## Queued `test` arms inside loops (2026-10-31)

A `channel_synchronizer(trigger=False)` arm inside a `test` pushes its
commands where its test body sits, copying the registers' values at that
moment; the next triggered block plays them. Such an arm has no trigger
address, so three things used to go wrong inside a `repeat_until` loop (the
GKP FPGA loop queues its qubit input this way):

1. its register-chosen command was read at the previous trigger, not at the
   push (wrong pulse drawn);
2. the loop's pass count anchored on the arm and fell back to one pointer
   advance per pass (x64 instead of x8);
3. "did this arm run" was answered for the whole plan, so with mixed g/e
   histories both arms counted as run and no skipped-test cost was charged.

Now `SequenceTrace.queued_arm_bodies()` pairs such arms with the trigger-less
forward branches in program order (the pairing edge_gap's arm accounting
already relied on). `pointer_register_words` walks into the arm's body before
reading its registers; `pointer_cep_per_pass` and `_loop_head` use the body as
the loop anchor; `machine._stretch_arms` marks an arm as run only on the
stretch where it ran, following the walk across a loop back-edge. If arms and
branches cannot be paired, the old behaviour is kept. Checked: GKP loop
runtimes against loopback (input pi 35 ns before every CD, board within
0.75 ns), `timing_validation.py --dryrun all` and `--revalidate`,
`prep_selector_timing.py`, `conditional_register_dma.py`.

Also 2026-10-31: after a NON-blocking block the layout now charges the instructions to the
next block across a loop back-edge (it charged nothing before), and a CMACC "measurement
complete" poll on that stretch holds the sequencer until capture end +
`MEASURED_CMACC_RESULT_LATENCY` (docs/EMPIRICAL_CONSTANTS.md section 3). CMACC polls compile
like DMA polls; they are now excluded when finding a block's own poll or a drain. A hold
(branch to itself) met mid-walk is passed, not taken. A pointer advanced before a loop
(prefetch) counts toward that loop's pass count (`_straight_advances`).

Known limit: a queued DWELL on a line that a LATER block triggers is drawn as
starting at the push, not at that block's trigger (seen in a trial
photon-counting reset, 130 ns early per click; that runtime change was
reverted, so no current runtime relies on it).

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
| `docs/EMPIRICAL_CONSTANTS.md` | the only two numbers that are measured rather than derived, and the brief for tracking them down in acadia |
| `validation/` | the regression net for acadia/acadia_qmsmt drift: loopback test runtime, deploy/measure/compare scripts, measured results — run these when those packages change (`validation/README.md`) |
| `docs/DEVELOPER_NOTES.md` | maintainer notes: known issues (KI_001–004), gotchas, open items |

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

Scriptable: `view.set_window(t0_ns, t1_ns)`, `view.set_lanes(y0, y1)`,
`view.reset()`, `view.xlim_ns`, `view.ylim`. Lane coordinates count from the
bottom — channel *i* of `trace.channels` sits at lane `len(channels) - 1 - i`, so
the first channel is the top one — and `view.full_ylim` is the whole stack.
matplotlib's own toolbar still works; this yields to it while its zoom/pan tool is
armed.

`on_viewport(xlim_ns)` and `on_lanes(ylim)` are called after every render, which is
how acadia_gui keeps its two scrollbars in step with the view.

### Why a gesture is not one render per event

A frame is expensive — ~53 ms for a gesture frame and ~70 ms for a full one on a
9-lane RB sequence, nearly all of it matplotlib rastering the figure. Gestures emit
events far faster than that (a scrollbar drag, one per pixel of travel), so
`SequenceView` never tries to render one per event:

* **a pan is shown immediately, without rendering.** `_preview_pan` blits the last
  drawn frame back shifted by the pan — a few ms — so the plot stays under the
  handle instead of trailing it. The strip scrolling into view is painted with the
  axes background until a real frame refills it. Measured on a 2-screens-per-second
  drag: 54 fps and 4 px of lag, against 8 fps and 130 px before. Past
  `MAX_PREVIEW_SHIFT` of the plot width the shift is mostly blank strip, so the
  last complete frame is held instead.
* **the time axis only.** A lane pan is not a translation of the picture: the gap
  bands and the barrier and block-start lines span the full height in *axes*
  coordinates, so they stay put while the lanes move past them. Shifting the image
  would drag them along — measured 2 px out and a fifth of the plot wrong, against
  0 px and 2% (half-pixel rounding) for a time pan.
* frames are drawn no more often than one *measured* frame time apart
  (`_on_draw` times request-to-drawn, which is the only honest measure since the
  raster is deferred to the event loop); intermediate windows are dropped, never
  queued;
* frames drawn *during* a gesture pass `fast=True` to `draw()`, which skips the
  per-window labels (53 ms against 70). The legend stays up: it costs 4.6 ms and is
  the most conspicuous thing on the plot to have blinking on and off.
* the full-detail frame follows one interval after the last event, so labels and
  the hover index come back as soon as you let go;
* hovering repaints only the tooltip and the readout, blitted over a snapshot of
  the plot, instead of a full redraw per mouse-move.

`draw()` reuses the axes rather than calling `ax.clear()`, which is what made those
numbers reachable: clearing rebuilds the ticks, their labels and the spines from
rcParams every frame — 75 artists and thousands of deepcopies for a window that
owns nine bars, 44 ms of a 70 ms frame. It now replaces only the marks it drew
(tracked on `ax._sequence_viz`) and rebuilds the chrome when the channels or the
theme change. Anything else you add to those axes — the tooltip, the rubber band —
is now yours to remove.

Coalescing means there are **two windows at once**, and mixing them up is the one
real trap here: `xlim_ns` is where the view is going, `_drawn_xlim` is what the axes
currently show. Everything matplotlib hands back — an event's `xdata`, the hover
index, the rubber band — is in the *drawn* frame's units, so it converts with
`view.divisor` (defined on the drawn window for exactly this reason). Gestures
compose onto the *pending* window instead and therefore work in pixels
(`_x_to_ns`), which is unit-free. Scaling a drawn `xdata` by the pending window's
divisor is out by 1000× whenever a scroll crosses the 5000 ns ns/µs boundary
between frames — that bug sent the view to −2000 µs on a fast wheel.

Zooming out and panning are clamped to the sequence: the window slides rather than
clipping, so it keeps the zoom you asked for, and the scrollbars — which model the
window as a slice of the sequence — stay well defined.

`view.set_window(..., throttle=True)` and `view.set_lanes(..., throttle=True)` opt a
caller into that pacing — what acadia_gui's two scrollbars use. Without it, dragging
a scrollbar queued a full render per emitted value and the plot crawled along behind
the handle.

## In acadia_gui

`SequenceView` (in `interactive.py`) is pure matplotlib event handling, so the same class
drives an ipympl canvas in a notebook and a `FigureCanvasQTAgg` in Qt — one implementation of
the zoom/pan behaviour to keep correct. The Qt wrapper that embeds it in acadia_gui lives
**in acadia_gui** (`gui/sequence_view.py`), not in this package, which is why nothing here
imports PyQt5.

The wrapper adds one scrollbar per axis — time along the bottom, lanes down the right — each
enabled only while that axis is zoomed in. Both show where you are (the handle is the
visible fraction of the sequence, or of the channel stack) and let you walk along at a fixed
zoom, which the mouse gestures alone cannot do. Both pan continuously: `QScrollBar` is
int-only, so the time bar counts in whole nanoseconds and the lane bar in thousandths of a
lane, each far finer than a pixel of canvas. The lane bar's value is measured downwards, as
Qt counts a vertical bar: 0 is the top of the channel stack.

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

A point is an **`acadia.run()` call**, not necessarily a new parameter setting. A runtime
that fires 50 shots after loading each sequence therefore has 50 consecutive points with
the same waveform. For example, an AllXY run starting with I·I shows zero samples for
points 0–49; its next pair starts at point 50. Repeated points are preserved: equal waveform
arrays alone do not prove that two shots had identical experimental settings.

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

Three ways a length gets its value, in precedence order — `Command.resolution`
records which was used, and `summary()` reports it per register:

| `resolve_registers={"REG0": 400}` | explicit override, in cycles — for a register with no static value |
| the cache | automatic, per sweep point |
| `resolve_indeterminate` | blanket fallback for anything left, e.g. a DSP-driven length |

`register_names={"REG0": "t_echo"}` sets a display alias.

### The streamed-gate loop's bound

A streamed gate loop states its end as `Register.load(cache_base + region + cache[count_word])` —
an address *relative* to the cache, not a value in it — and acadia emits that as arithmetic in a
DSP rather than a bus read, so the pattern above does not match it:

```
001D0168 -> BUS_ADDR                                          <- the count word
...bus latency...
001D0000 -> DSP_AB5                                           <- the immediate addend
DSPConfiguration(mode='AB+C') -> DSP_CFG5  |  BUS_DATA -> DSP_C5
DSP_P5 -> REG3                                                <- the sum lands here
```

`describe_cache_sums` reads those, so `REG3` resolves per point as `addend + cache[word]` and
reports as `cache[360] + 0x1D0000`. That makes `repeat_until(pointer == REG3)` arithmetic: the
count is `target - where the pointer is`, and *where the pointer is* accumulates over the guarded
loops before it — which is what lets the two XEB families share one pointer and one shot enter
exactly one of them (`test(pointer != final)` is decided the same way, so the family this run did
not play is drawn as skipped rather than assumed taken). Before this, both families drew one
assumed pass and every XEB run looked like a 2-cycle circuit whatever its depth.

A cache-pointer **stream** (randomized benchmarking) is deliberately excluded: `_expand_stream`
already unrolls that loop from the same count word, one command per gate inside a single pass, so
resolving its pass count as well would draw the whole train once per pass — N² gates.

## Inter-block dead time

A **blocking** `channel_synchronizer` does not hand off seamlessly. At block exit
`DMASynchronizer.__exit__` emits the DMA trigger, a `bus_read` of `dma_running`,
and a `repeat_until` that holds the PC until the mask clears. Only once that poll
releases does the sequencer push the next block's commands, pad with the
FIFO-latency NOPs from `calculate_trigger_delay`, and trigger again. All of it is
dead air on every channel, and the visualizer accounts for it.

**Validated against hardware.** The 4-channel DAC→ADC loopback
(`validation/timing_validation.py`) measures pulse intervals directly. Coverage is in three
layers, all deployed and measured on the board:

* **62 hand-written cases** — straight-line, barrier-padded, stretched, register-driven, looped,
  branched, batched behind either FIFO drain, and read out through `measure()` /
  `measure_trace()` / two resonators at once;
* **every ordered PAIR of the 10 scheduling primitives** (100 deploys) and **125 ordered
  TRIPLES** over the FIFO/branch-stateful subset — exhaustive adjacency coverage, because
  scheduling errors are properties of a JOIN rather than of a construct in isolation;
* **randomly generated sequences** (`random_seq`), for interactions no hand-written case reaches.

The triple sweep runs **0 failures at 0.23 ns worst**, and re-scoring every archived run against
the model gives the same **0.23 ns**, with no residual above 1 ns that is not a classified
systematic. Documented *measurement* systematics (the
mixed-ramp stretch edge, slow-ramp edge jitter) and the two KI_004 variants are excluded and
listed in `validation/README.md`, which also records the model bugs this net has caught. The
`REGn -> BUS_DATA` streaming idiom (the multi-rail XEB runtimes) resolves as of 2026-08-24: the
loop bound is a register loaded as `immediate + cache[word]` through an `AB+C` DSP, which
`describe_cache_sums` now reads, so those trains draw their real per-point length instead of one
assumed pass — see *The streamed-gate loop's bound* below.

A second harness, `validation/render_validation.py`, closes the other half of the chain: it
renders a trace to a real figure, reads the patches back off the axes and checks every rectangle
against the command it stands for. `board <-> trace` and `trace <-> drawing` are both measured.

The older 29-case table below is kept because its per-case gap breakdown is still the clearest
illustration of how the boundary gap is built up:

```
case                   blocks         gaps (ns)   worst err
single                      3            [80.0]     0.00 ns
two_same_block              3            [80.0]     0.00 ns     back-to-back, one block
two_blocks                  4      [75.0, 80.0]     0.09 ns
two_blocks_1ch              4      [60.0, 80.0]     0.04 ns     1 DMA push in block 2
two_blocks_2ch              4      [65.0, 80.0]     0.04 ns     2 pushes
three_blocks                5 [75.0,75.0,80.0]      0.04 ns     gap recurs per boundary
four_blocks                 6 [75,75,75,80.0]       0.14 ns     compounds correctly
batch_nonblocking           3                []     0.00 ns     block=False, seamless
dwell_between               3            [80.0]     0.12 ns
register_dwell              3            [80.0]     0.04 ns     length from a register
barrier_single_channel      3            [80.0]     0.00 ns     padding aligns all 4
loop_2                      3     [100.0, 90.0]     0.03 ns     unrolled, back-edge costed
loop_3                      3 [100.0,100.0,90.0]    0.09 ns     linear in pass number
test_true                   5 [80.0, 75.0, 80.0]    0.04 ns     body taken
test_false                  4      [95.0, 80.0]     0.10 ns     body skipped, gap predicted
```

Run `timing_validation.py --revalidate` for the full table.

The boundary-gap model (`edge_gap()`, applied by the execution-model layout) has four
contributions per blocking boundary:

| term | where it comes from |
|---|---|
| `detect` | `Acadia._bus_latency("dma_running")` — the poll reads a value that stale, so the deassertion is seen that many cycles late. **3 cycles** on CONFIG_200 |
| `issue` | counted **exactly out of the compiled program**: instructions from the poll through the next `Trigger DMAs`. Varies per boundary — 6 for one pulse, 15 when datamover configuration sits in between |
| `propagate` | `dma_trigger_dataport` pipelining + the cycle the DMA takes to latch the FIFO output (see the `calculate_trigger_delay` docstring). **2 cycles**; counted once, as it applies to both blocks |
| `branch_penalty` | **3 cycles, measured not derived**, and only on an edge crossed by a *taken* branch — a loop back-edge or a skipped `test` body. Fitted on `loop_2`/`loop_3`/`loop_2_double` (backward edges), then it predicted the forward `test_false` skip gap at 95 ns with no retuning. See `docs/EMPIRICAL_CONSTANTS.md` |
| `measured_offset` | **1 cycle, measured not derived.** The three terms above come out exactly one cycle short at every boundary, independent of push count, while intra-block layout is exact. Which term owns it is not separable by timing alone — `detect` one low, `propagate` one low, or an unmodelled DAC start latency — so it is kept as its own named term rather than silently folded in |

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

`detect` and `propagate` are read from firmware constants and the documented
hardware behaviour; `issue` is counted, not modelled; the last two are measured. With
all four terms the boundary is good to **a small fraction of a cycle** on every case
tested — but two of the terms are empirical, so a firmware or gateware change can
invalidate them silently. `--revalidate` is the check.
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
| `envelope_scale` | **`per-pulse`**, `channel`, `shared`, `absolute` | `per-pulse` normalises each pulse to its own peak, so every bar is full height and **amplitude is not readable**. The others divide by the loudest pulse on that DAC / anywhere / DAC full scale, making heights comparable |
| `envelope_mode` | **`magnitude`**, `iq` | `magnitude` draws `\|s\|`, which hides detune, phase and the DRAG quadrature entirely — a −131 MHz detuned pulse looks flat-topped. `iq` draws I and Q about the lane centre and shows all three |

`trace.envelope(io_name, pulse, source)` gives the samples directly; the memory
source falls back to the config when a pulse was never loaded.

A memory counts as loaded if the run called `load_pulse` on it **or** it holds nonzero
samples at any captured point (2026-11-05). Runtimes that switch points by `np.copyto` of
precomputed raw samples (no `load_pulse`) therefore show their zero-scale settings, e.g. the
g preparation of CD tomography, as zeros rather than as the nominal config pulse.

A solid background marks the scheduled memory duration, including memories containing
only zeros. Such a memory has no nonzero envelope to draw. If repeated shots keep showing
an identity pair, select a later trace point as explained above.

### Marks

| mark | meaning |
|---|---|
| filled bar | a pulse; the line on top is its envelope |
| dark outline on a bar | palette wrapped — a second-generation hue |
| bar labels | pulse name |
| hatched `///` grey | dwell acadia inserted to align channels at a barrier |
| plain grey | a dwell you scheduled |
| white outlined bar | ADC capture window |
| cross-hatched | register/DSP-driven length, symbolic at compile time (`resolve_indeterminate=` to give it a value in cycles) |
| dotted vertical | barrier inside a synchronizer block |
| dashed violet box | conditional region — one pass shown, real count is data-dependent |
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
- **Register resolution needs an unambiguous cache.** Multiple registers or
  multiple cache words in play fall back to `resolve_indeterminate`.
- **Tracing the same runtime object twice fails** (`Processor data is non-empty`) —
  `main()` recompiles onto a sequencer that already holds a program. `trace_folder`
  builds a fresh runtime each call, so this only bites when reusing a live object.
- **Register-driven lengths are symbolic** at compile time. Pass
  `resolve_indeterminate` (in cycles) to render a concrete instance.
- **Two terms in the inter-block gap are empirical** — the +1 cycle boundary offset
  and the 3-cycle taken-branch penalty. They hold across 29 measured cases, but they
  are not derived from anything, so a gateware change could invalidate them without
  any error being raised. `docs/EMPIRICAL_CONSTANTS.md`; re-check with
  `timing_validation.py --revalidate`.
- **`repeat_until` shows one pass.** Its trip count depends on a live measurement,
  so there is nothing to unroll. The region is drawn once, outlined, and captioned
  `repeat_until(REG0 == 0) — 1 pass shown; real count is data-dependent`. With
  active reset the real duration is longer by (extra passes) × the body.
  `loop(N)` does *not* have this limit — it is unrolled exactly (validated to
  ≤0.09 ns) and each pass is captioned `pass k of N`.
- **`test(speculation=False)` is not modelled — KI_004.** That layout puts the body
  out of line, so address order stops being execution order and the instruction
  count does not apply; measured 25 ns out on the taken arm, and the skipped arm
  *hangs the sequencer*. Such a region lands in `trace.unsupported_paths` and is
  captioned `TIMING NOT MODELLED (see KI_004)` rather than drawn as if trusted.
  The default `speculation=True` is validated on both arms (0.04 / 0.10 ns).
- **An undecidable scalar comparison uses a consistent placeholder.** For a
  simple unknown register-versus-literal comparison, the default drawing uses
  register value zero. Thus `r == 0` and `r != 0` cannot both run automatically.
  Both remain labelled **assumed**, not measured. Previously both bodies were
  assumed taken independently, drawing an impossible pi plus zero-pulse reset
  and shifting the GKP qubit train 30 ns behind its pump. Compound predicates
  retain the previous taken-body fallback. Explicit pins retain priority:
  `trace.path_choices[block_index] = True/False; trace.relayout()` (same for
  `trace.loop_counts[block_index] = n`).
- **Readout kernel `.npy` files are not archived** with the folder. If one has
  moved, window loading fails; this does not affect the timeline.

### Conditional register-selected DMA words (2026-10-24)

A program can select a pulse by loading an immediate packed DMA word, conditionally
storing another immediate word, and issuing one `schedule_direct` instruction.
The viewer now decodes these **compiled register stores**, including their
length/address and loaded I/Q. This fixes the missing zero/active-reset envelope
and timing in fixed-time GKP feedback; no experiment name is recognized.

An unresolved measurement predicate is shown as assumed, following the viewer's
existing path policy. A predicate-register override selects the outcome; an
explicit DMA-word override has priority. Arithmetic predicates and assignments
inside forward PC branches remain with the existing executed-path decoder.
Constant selections do not consume words from streamed RB/XEB cache pointers.

`validation/conditional_register_dma.py` tests different DACs, pulse names,
lengths, complex envelopes, both predicates, overrides and later assignments.
The timing dry-run matrix passed 83 cases. Four local RB/XEB archives retained
the same sampled trains as the baseline. The muxed XEB archive's forced extra
loop-count check reports one invented gate on **both** the baseline and this
version; this change does not claim to fix that older pinning issue. Repeated
trace averages in those loopback archives deliberately have identical circuits.

### Registers reloaded before individual blocks (2026-10-25)

A fixed cache load is local to its use: a register loaded from cache[3] before
one block and cache[6] before the next must display those respective values.
The machine layout now resolves the compiled load in force at each block,
for both packed DMA words and dwell/stretch lengths. It no longer applies the
last load in the entire program to all earlier commands. Immediate conditional
pulse selection inside the same enclosing forward branch is also decoded;
stores from a branch that has ended remain with the executed-path decoder.
An assumed conditional word now has a valid summary label.

`validation/fixed_register_reloads.py` covers different DMA identities/lengths
and dwell lengths with reused registers. `conditional_register_dma.py` covers
conditional stores inside an enclosing case, overrides and later reassignments.
The 83-case timing dry run passes. Local RB and XEB archive samples retain their
baseline trains; the XEB capture intentionally repeats identical circuits and
retains the same baseline identical-train diagnostic. The current GKP loopback
report records actual emitted complex I/Q for the new cache-driven sequences.

### Explicit DMA-running waits after non-blocking triggers (2026-11-05)

`sequencer_control_flow` now decodes DMA-running poll addresses and their
channel masks. The non-blocking layout applies those waits, and any later
CMACC waits, in executed instruction order. Waiting only for the integration
result had drawn the next counting measurement 80 ns early when its readout
tone outlasted its integration window. The decoder uses the configured bus
address, channel mask, channel cursors and existing timing terms; no runtime
or pulse names are recognized. `qmsmt.py` is unchanged.

`validation/explicit_dma_wait.py` checks two channel assignments, two pulse
length differences (200/600 ns), two masks and three loop passes (24 marker
pulses). The timing dry-run matrix passes 83/83 cases. The first two-cavity
loopback recording changes from 160 ns error per two-readout round to at most
0.50 ns across 20 emitted pulses. Further measurements and paths live in
`msmt_workbench/rfsoc/msmt/loopback_measurements/quantum_simulation/README.md`.

### Several streamed channels sharing one cache pointer (2026-11-17)

`describe_cache_stream` used to accept one streamed channel per program. `MultiDualRailRB`
(msmt_workbench `runtimes/randomized_benchmarking/multi_dualrail_rb.py`) streams six pairs, each
on its own sideband channel, inside six `test(case == k)` branches. All six read ONE cache region
through ONE walking pointer (P+1 DSP loaded with an immediate cache address) and one count word.
The detector now accepts several channels when:

* each channel's latched pushes sit in a single innermost loop, and those loops are distinct;
* there is exactly one walking pointer, and each channel's loop steps (cep) that pointer.

Floor and post-span are measured per channel (`stream["channels"][ch]`). `_is_stream_command` and
`_expand_stream` use the command's own channel entry. `stream["channel"]`, `"floor"` and
`"post_span"` remain the first channel's values, so a single-channel program decodes exactly as
before. No runtime, pulse or channel names are matched.

Regression with HEAD in a separate worktree vs the change (logs identical apart from timings):
* local streaming archive check: 314 (experiment, point) combinations over 66 experiments,
  69 pinned, 54 problems in both (all pre-existing);
* `timing_validation.py --dryrun all`: 83/83 OK in both;
* `timing_validation.py --revalidate`: same output in both;
* `selftest.py` over 11 archived runs (single and loopback dual-rail RB, XEB CZ, GKP frame, Z2
  rabi, six chevrons, partner chevrons, six rabis, T1, CSWAP Trotter, CD flat pi): all 11 OK in
  both, with identical points, blocks, dead time and registers.

Board evidence (loopback 10.66.3.229, `msmt/loopback_measurements/rb_dualrail/multi_rb_board_check.py`,
depth 4, one pair per deploy): 18/18 lines (transmon, sideband, readout × 6 pairs) agree in pulse
count; max |Δ interval| 0.02–2.62 ns; worst phase 1.1°. SeeQuence's train on each sideband line
equals the circuit (7 gates × 5 copies + 4 attach = 39 on five pairs, × 1 copy = 11 on Q1C2).

Known limit: a program that loads the stream's start AND end pointers from cache values (the
first MultiDualRailRB form, fridge run `20261116/DualRail_RB/all_six/261117/201606`) is not a
stream to this detector; `repeat_until_count` then reads an absolute address as a pass count and
the trace does not finish. That runtime was rewritten into the single-pointer form instead.

## Instruction-level emulator: drawing what the program executes (2026-11-18)

`emulator.py` runs the board's sequencer program instruction by instruction and lays the trace out
from what it plays. No idioms are recognised (no stream, pointer-pair or cache-sum detectors): the
same few machine rules apply to every program.

**It is the default** (`trace.layout_engine == "emulator"`, since 2026-11-18, second pass). The older
layout is `SEQVIZ_LAYOUT=machine` (or `trace.layout_engine = "machine"; trace.relayout()`), and is
used automatically, with a warning, only when the program cannot be decoded (`trace.program_error`).

### What it executes
* **The assembled bytes.** `compile_program` decodes exactly what `Acadia.assemble` writes
  (`decode_binary` is the inverse of `STP.assemble`), and `load_assembled_log` runs an archived run's
  own `assembled.log`. All 11 selftest folders: re-traced program == archived `assembled.log`, every
  instruction (`validation/emulator_vs_trace.py` prints `archive: N archived, N re-traced, 0 differ`).
  acadia's CEP field writes `0x50|minor`, so bits 4 and 6 (premask/op) are set on CEP pulses; they
  are unconditional, so this has no effect.
* **Values:** registers, MASK, the ALU (`OP` = src2 premask/AND/XOR), conditional writes, branches,
  holds, the return stack, DSP slices from their configuration word (UG579; 6995/6995 acadia modes
  agree with their names), the bus by the firmware decoder (DMA ports base+0..3 commands, +4 reset;
  trigger; `dma_running`; per-DMA status; module registers; cache).
* **Clock**, one cycle per instruction, plus:
  * taken branch +3 (`MEASURED_BRANCH_PENALTY`);
  * a hold sees DMA status `detect + DMA_STATUS_REGISTER` = 4 cycles late;
  * a trigger's first sample is `propagate + 1` = 3 cycles after the trigger instruction;
  * a pushed descriptor reaches the FIFO 2 cycles after its write;
  * a CMACC-done poll releases at capture end + `MEASURED_CMACC_RESULT_LATENCY - propagate` = 9.
* **DMA channels** (`DmaChannel`):
  * a trigger starts only descriptors already in the FIFO;
  * a descriptor arriving STRICTLY before the current one ends follows on without a trigger;
  * the trigger pulls the first descriptor, each later one is pulled when the previous ends (so
    `fifo_empty` / `fifo_almost_empty` drains release at the measured times);
  * the one-cycle join releases 2 early when the dwell starts exactly at its own trigger.
* **PC and stack follow the firmware** (`acadia/logic/src/acadia_sequencer.vhd`): a hold that held
  resumes at its source address (acadia makes that pc + 1, except KI_004's out-of-line body); a
  `push_return` pushes whether or not its branch is taken; a return from an empty stack is reported
  as a problem, not guessed.
* **What it cannot know it says:** a construct decided on a measurement result is listed as
  assumed (`trace.assumed_paths` = first blocks, `assumed_constructs`, `indeterminate`), and
  placements after it carry `assumed=True` so `timing_validation` asks the capture which arm ran.

### Control flow: tabs, panel and pins from the executed branches
* `dryrun.branch_recorder` records which acadia instructions each `test` / `loop` / `repeat_until`
  created; after compile they carry their addresses, so `emulator.construct_map` knows the exact
  branch that decides each construct (a loop's back-branch, a test's skip / jump) and its body
  addresses. Blocks find their trigger the same way (`trigger_blocks`), so out-of-line bodies map
  correctly.
* `emulator.ControlFlow` decides those branches while the program runs: from the data, from a pin
  (`loop_counts` / `path_choices`, same keys and precedence as before, per execution or per
  construct), or by the board-decided default (one pass / value 0, marked assumed). It numbers every
  trigger's pass in every enclosing construct (`placement.path`), and records what EACH execution did
  (`trace.execution_counts`) -- an active-reset loop's tab shows its own execution's count.
* A pinned layout also runs once unpinned, so a pinned tab still says what the data says.
* A pin can send the program somewhere it never ends. The GUI check found one (2026-11-18): XEB's
  stream gate `test @19` pinned "taken" at point 0, where 0 gates are streamed, enters a
  repeat_until whose counter starts at 0. That stalled the panel for hours. Now:
  * the pinned run is limited to max(250 000, 10 × the unpinned run's steps);
  * the loop still passing where the limit stops it (the busiest loop around the stopping pc)
    is drawn `x∞` and its panel row reads "(never exits)";
  * that case now takes 10 s, and clearing the pin restores the run.
* `DmaChannel` status queries scan only descriptors that can still change a flag: the started
  ones past a finished-prefix cursor, plus pending and reset-orphaned ones. Before this, every
  hold rescanned every descriptor ever pushed (~descriptors² per hold).
  * This is a speed change only. 194 emulations (each case, each pin variant, 3 points of each
    selftest folder) give identical events, problems, steps and cycles with the old full scan:
    34 652 events, 0 differences (scratch `cursor_equiv.py`).
  * Open physics question, not changed: descriptors dropped by a DMA reset still count as
    queued, as they always did.
* A construct the run did not reach because an enclosing arm was guessed (a measurement) keeps
  its `?` "decided at runtime" marker, also once pinned. Found by `gui_validation.py` on XEB's
  active-reset loops (`(1, 3)`, `(3, 3)`, ...): 42 failures across 7 folders, now 0.
* The GUI time scrollbar counts in units of ⌈length / 1e9⌉ ns, which is 1 ns for any real
  sequence. A pin can draw a sequence longer than a 32-bit int of ns: CSWAP's Trotter
  `repeat_until (18, 1)` pinned one pass past its 9 wraps a register-driven dwell to 2³² cycles
  (43 s). That is what the board would do, but the bar overflowed (81 guard failures).
* `gui_validation.py` on the 11 selftest folders (default engine), 2026-11-18: 11 folders, 0 with
  problems. Totals: 497 control-flow rows, 698 tab hovers, 405 assumed alternatives, 6 sweep points
  each. (Qubit1_T1 has no control flow, so it checks nothing there.)
  * After these fixes, re-run and identical to before: the engine comparison (76/82 SAME, file
    identical), `--revalidate` (97 per-case lines identical, worst 0.45 ns, 134 intervals),
    `--dryrun all` (83 OK, file identical), and render (82 cases, 0 disagree, 11 folders).
* A loop pinned to 0 skips its body; a `loop` pin is at least 1 pass (as before). A construct the
  point never reaches is "0, resolved", unless an enclosing arm was guessed (then assumed).
* Checked against the older layout's tabs (`placement (block, path)` order and every
  `control_flow_summary` entry; scratch `cf_compare.py`):
  * dry-run cases: 76/82 identical. The 6 that differ are all the emulator being right:
    * `rb_stream`, `rb_stream_uniform`, `stream_then_batch`: the stream loop is executed pass by
      pass with its cache count (5, "resolved") instead of one unrolled block "1, assumed";
    * `loop_measure_feedback`, `loop_stream_feedback`: the outer `test(DSP0 != REG2)` compares two
      values computed from the cache -- resolved, not assumed;
    * `test_true_nospec` (KI_004): runs the bytes into the stack underflow and is reported (the
      older layout drew straight-line code; the board hangs on the other arm).
  * pins (each loop +1 pass, each loop -> 0, each test flipped) on 20 control-flow cases: identical
    except the KI_004 cases above.
  * selftest folders, 3 points each: 24/33 identical; the rest are the RB / XEB gate streams counted
    per pass from the cache (up to 1791 passes), and XEB CZ's per-gate `test(REG6 != 0)`, which the
    emulator reads from each streamed word -- a CZ every 8th gate (folder `P8_8_o8_8`); the older
    layout assumed none. That closes the XEB command difference listed below.
  * pins on the XEB CZ folder (point 3519): a pinned count draws that many passes, a flipped arm
    shows "pinned", 44 ms per relayout; 0 of 114 tabs show `?`.
* `render_validation.py` (default engine): 82 dry-run cases and all 11 selftest folders draw exactly
  their trace. It had been failing 5 stream/batch cases under BOTH engines since zero-padded pulses
  are drawn only where they play (2026-10-13): the checker now expects those live spans, and the
  renderer no longer shifts a padded pulse's start by the separator inset (it was ~0.7 ns early when
  two such pulses abut).

### Evidence
* `timing_validation.py --revalidate`, 99 archived loopback cases:
  * `SEQVIZ_LAYOUT=emulator`: worst 0.45 ns;
  * `machine`: worst 25.09 ns;
  * the emulator is better on 8 cases (7 `test_chain` trigger=False cases, 25 ns -> <=0.09 ns, and
    `measure_dma_wait_cmacc`, 9.97 -> 0.03 ns) and worse on none.
* Each rule above came from a board disagreement, and each has a board case:
  * trigger only what is in the FIFO: `test_chain__trigger_false_n1_b1`, 0.07 ns;
  * strict follow-on: `batch_uneven`, 0.04 ns;
  * first descriptor pulled by the trigger: `join_markerempty_*`, 0.08 / 0.05 ns;
  * CMACC = 9: `gkp/cmacc_feedback_board_check.py --saved 261101_005015`, 20 marker intervals, worst
    0.935 ns, the same as the older layout;
  * CMACC after an explicit DMA wait: NEW case `measure_dma_wait_cmacc`, board 420.03 ns, emulator
    420.0, older layout 430.0;
  * one-cycle join after a short block=False pulse: NEW `validation/join_after_short_batch.py`,
    board agrees with the early release (0.04 ns).
* Command for command against the older layout (`validation/emulator_timing.py`):
  * dry-run cases: 76/82 identical, 1529 commands. The 6 that differ:
    * barrier padding the older layout draws at length 0 (`barrier_uneven*` ×3; pulse times
      identical);
    * `stretch_zero` (2^32 vs 2^32-1 cycles);
    * the KI_004 hang `test_true_nospec` (the emulator reports the PC running off the program);
    * `measure_dma_wait_cmacc`, where the board sides with the emulator.
  * selftest folders: 45/55 sampled points identical, 12723 commands. The rest:
    * CSWAP Trotter: −2 cycles after the post-readout CMACC poll, the shape the board settled for
      the emulator;
    * XEB CZ: the barrier-padding dwells (138/30/17 cycles) are real DMA writes in the archived
      instruction memory, and the older layout drew them at 0; points ≥ 2640 also take more
      measurement-dependent branches.
    XEB itself is not board-checked: `xeb_cz_mced_board_check.py` no longer builds the current
    runtime ("three distinct qubits and capture channels"), under either engine.
* The first MultiDualRailRB form (`20261116/DualRail_RB/all_six/261117/201606`), which the older
  layout never finished, lays out in 1.9 s total and milliseconds per point. Each point plays its
  pair's train on that pair's sideband DAC.

* `--revalidate` now prints how many marker intervals each case compared: 134 over 97 cases, the
  SAME under both engines. 27 cases compare none (single-marker cases such as `single`, `smoke`, and
  the `stretch_dwell_align` / `direct_dwell_align` families, which have their own scripts), so the
  0.45 ns worst case rests on the other 70.

### Not done yet
* Retiring the idiom code in `machine.py` / `tracing.py` (`describe_cache_stream`, `_expand_stream`,
  `repeat_until_count`, `_pointer_*`, `execution_plan`, ...). It is now only the `SEQVIZ_LAYOUT=machine`
  comparison and the fallback for an undecodable program; remove it once a few weeks of notebook use
  show the fallback never fires.
* `three_deep_nest` dry-run tracing never finishes, with either engine (the board hangs on it too);
  `render_validation.py` skips it by name.
* `xeb_cz_mced_board_check.py` is stale (does not build the current runtime), so XEB has no new board
  run; its sequence is now explained from the cache (above).
