# validation — the regression net for acadia / acadia_qmsmt drift

`sequence_viz` works by decompiling acadia's *own* compiled program, so it leans on acadia
internals that carry no stability promise: the text of `instruction.pprint()`, the shape of
`DMASynchronizer.merge_schedules`, `acadia._firmware` keys, private memory pools, and the
`compiled.log` line format. When acadia or acadia_qmsmt change, those assumptions can break —
sometimes silently. This module exists to catch that. For the full update recipe (symptom →
coupling point → fix → re-validate) see `../docs/MAINTENANCE.md`.

## Run these when acadia or acadia_qmsmt changes

Paths below are relative to the `sequence_viz/` package root.

| command | needs | catches |
|---|---|---|
| `python validation/timing_validation.py --dryrun all` | packages only | compile-time / trace breakage on every case |
| `python validation/selftest.py` | archived data (see below) | a trace that fails or no longer matches its own `compiled.log` — i.e. any decode/hook/format change |
| `python validation/timing_validation.py --revalidate` | archived measured runs | changes to the *timing model* (the emulator's registers, the firmware settings it reads) that a trace alone wouldn't reveal, re-derived against measured intervals |
| the scripts below, each `python validation/<script>.py` | packages only | engine and drawing behaviour on small purpose-built runtimes |
| `python validation/degenerate_sweep.py` | packages only | every case with its shape parameters at their edge values (0, 1): no trace or drawing fault, a box for every construct that ran; runs that never end and acadia's refusals reported |
| `python validation/archive_checks.py` | the data archive (`archive_root`) | the newest run of every runtime class: compiled.log match, the figure at 8 canvas sizes in both themes, zooms and hovers in the notebook view |
| `python validation/timing_validation.py --all` | the loopback board | full re-measure — only needed if the gateware itself changed |

Green `--dryrun` + `--revalidate` + `selftest.py` means the model still holds against the
installed acadia/acadia_qmsmt. `timing_validation.py` ends with PASSED or FAILED and the reason for
each failure, and exits 0 or 1. A measured run fails when its trace draws no pulse, when it drops
pulses, when an interval is off by 1 ns or more (except the known systematics), or when it compares
nothing on a channel that does not follow a guessed decision.

Board-free checks, each printing PASS:

| script | checks |
|---|---|
| `conditional_register_dma.py` | a conditional store into a register selects the right DMA word and envelope |
| `streamed_row_conditions.py` | cache rows of words, lengths and selectors, two row counts, point switching |
| `register_minus_one.py` | a stored length − 1 of 0 is one cycle (fixed cache and pointer read), and a pin of it |
| `fixed_register_reloads.py` | one register reloaded from the cache per block |
| `cache_only_tracing.py` | a cached wait in all 8 combinations of envelopes, point capture and point |
| `complementary_tests.py` | complementary tests on a measured value draw one arm, both marked assumed |
| `explicit_dma_wait.py` | a wait on one channel's `dma_running` bit honours its mask |
| `unloaded_memory.py` | a played but never loaded pulse memory is flagged (red box, warning) |
| `hover_samples.py` | the hover reads the played sample, from the plot's envelope source |
| `masked_conditions.py` | `(reg & 3) == 1` / `!= 1` on cache 0, 1, 2, 5 plays exactly one arm, decided from data |
| `loading_cases.py` | opening a run: a runtime's own load() is used without reading records, a broken saved qmsmt falls back and says why, an older acadia gets a clear error, an edited run is never drawn from stale code |
| `one_pass_pins.py` | a pin on one execution of a nested loop or test changes that execution only; the construct pin covers the rest |
| `dry_run_isolation.py` | tracing leaves the runtime's pulse settings as they were and never reaches its data manager |

## Setup

`--all`/`--revalidate`/`selftest.py`/`archive_checks.py` need station-specific paths (board IP, data roots), read
from a gitignored `paths.local.yaml`:

    cp validation/paths.local.example.yaml validation/paths.local.yaml   # then edit

`--dryrun` needs none of it. `loopback_timing_cases.py` holds the 63 test sequences.

## What it's guarding (the coupling surface)

- **Text formats** (most fragile): `pprint()` markers/regexes in `tracing.py`; the `compiled.log`
  format and DMA word encoding in `compiled_log.py`.
- **Internal hooks**: the `DMASynchronizer.{create,merge}_schedules`/`__exit__` monkeypatch, the
  `Sequencer.{test,loop,repeat_until}` wraps, `Instruction.instances`, `_compiled_program`, `_firmware`,
  `_bus_latency`, the `fake_attach` memory pools, and runtime privates (`_ios`, `_config`,
  `_pulse_cache`, `io.channel`).
- **Gateware model**: the instruction encoding, the sequencer, bus and DMA registers in
  `emulator.py`, read against acadia's VHDL and firmware configuration (see
  `../docs/TIMING_MODEL.md`).

Only a thin public-API layer (`Acadia.compile`, `io.compute_pulse`, `saved_runtime_loader`, …)
is stable. Everything else above is what these checks defend.

---

# How the timing model is validated

The results the checks above defend, and the method that makes them trustworthy — against the
4-channel loopback station (each DAC cabled to its own ADC, so a capture is a direct recording
of that DAC), an oracle for the *derived* parts of the model, above all the inter-block dead
time.

## Method

**The rule that makes it work: compare intervals between edges on one channel, never absolute
arrival times.** The DAC→cable→ADC latency (~283 ns) is unknown and unmeasurable but cancels in
a within-channel interval, as does capture-trigger skew. Edges are taken at 50% of the pulse
plateau with linear interpolation; averaging 5000 iterations resolves an edge to ~0.05 ns
despite 5 ns samples.

Two corollaries used throughout:
- **Only compare edges between pulses of identical ramp shape** — a 50%-of-power crossing sits
  at a different point on a 50 ns ramp than a 10 ns one, which shows up as tens of ns of
  *apparent* error that is a measurement systematic, not a model error.
- **Discriminate a constant offset from a miscount by varying the thing a miscount depends on**
  (DMA push count, loop-body size). If the residual stays put while the count-driven term moves
  as predicted, the counting is right and the residual is a real constant.

**Edge detection vs. amplitude-varying back-to-back trains (measurement systematic).** The rising
edge is taken at 50% of the *merged region's* peak — deliberate, because it is robust to ramp shape
and pulse length (a low fixed threshold re-introduces the ramp bias above). But when back-to-back
pulses of *different amplitude* merge into one region (e.g. an RB stream's "8 basic gates" =
lo/mid/hi), the low/mid gates never cross the high gate's half-max, so the detected edge latches
onto the first *high* gate — the region reads late by (leading low gates) × (gate period). This is
a **measurement** artifact, not a model error: the region *start* (first above-threshold sample)
still matches the tracer to a few ns. Amplitude variation exists for gate-**identity** readability,
which is orthogonal to timing — so for **timing** of a back-to-back train, use one amplitude
(`rb_final_gate` makes the 8 final gates uniform; `rb_final_gate="rb_gate_hi"` validates to ~0–5 ns
where the varying pattern reads ~70 ns late). Fixing the detector itself would need per-sub-pulse
segmentation and would trade a well-understood artifact for a subtler one; not worth it.

## Timing (straight-line + barriers)

Varying the DMA push count in the next block (`two_blocks_1ch/2ch/3ch`) checks the instruction
counting: each push moves the boundary by exactly one cycle. `blocks_n` compounds boundaries, and
intra-block layout (back-to-back pulses, `dwell`, `block=False` batching) is exact. A
register-driven dwell (`register_dwell`) and a `use_stretch` pulse (`stretch_two_blocks_same`,
identical pulses so the ramp systematic cancels) agree to ≤0.16 ns. `--dryrun` calls the real
`acadia.compile()`, so it reproduces board compile errors off-hardware -- that is how KI_002 (the
barrier `max()` bug, since fixed in acadia) was found with zero hardware runs.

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

## Frequency, phase, shape

From `InputOutputWaveforms.scale_detune_pulse`: `phase` is radians (`exp(1j·phase)`), `detune`
is Hz (`exp(2πi·detune·t)`, `t` from each pulse's own start). Because the DAC and ADC NCOs share
a frequency, the residual carrier in the capture *is* the SSB detune.

| quantity | method | result |
|---|---|---|
| frequency | slope of unwrapped IQ phase, samples >50% peak | 10/25 MHz to ≤6/≤12 kHz |
| phase | *difference* between two pulses in one trace (absolutes carry unknown NCO/propagation phase) | π/2 to within 1.2° on all 4 ch |
| shape | RMS of peak-normalised `\|IQ\|` vs `trace.envelope(...,"memory")`, xcorr-aligned | 0.02–0.11 RMS |

Shape RMS rises with detune (0.02→0.05→0.10 at 0/10/25 MHz): an ideal SSB envelope is flat, so
this is analog SSB/mixer imbalance, a property of the chain, not the visualizer. These slow-ramp
cases show 1–2.5 ns *timing* error in `--revalidate` — **mixed sign and sub-cycle**, i.e.
edge-estimation noise (50 ns ramps buy ~5× the jitter of the 10 ns timing cases), not a model
error (a real one is one sign and one magnitude on all four channels, as the +1 offset was).
Hence the split: **timing conclusions rest on fast-ramp cases, shape/phase/frequency on
slow-ramp ones.** All are in `KNOWN_SYSTEMATIC`.

## Branch-aware layout

A compiled `Block` exists once but a loop body runs N times, so the trace carries two lists:
`trace.blocks` (compiled structure) and `trace.placements` (what executed). The emulator runs
the program, so loops, skipped `test` bodies, cache-driven counts and streamed gates come out of
the execution itself; changing a pin is a re-layout, not a re-trace.

| claim | result |
|---|---|
| loop unrolled to executed timeline | ✅ (`loop_n`) |
| taken-branch cost | ✅ 3 cycles, the fetch refill (`../docs/TIMING_MODEL.md`) |
| `test` taken / skipped, both `speculation` settings | ✅ |
| `test(speculation=False)` skipped arm | ❌ hangs the board (KI_004); the trace reports that the program does not halt |
| `repeat_until` | ✅ when its condition is known; guessed (and labelled) on a measured value |

See `../docs/DEVELOPER_NOTES.md` for the KI_004 root cause and open items, and
`../docs/TIMING_MODEL.md` for the timing model.
