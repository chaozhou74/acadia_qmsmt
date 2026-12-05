"""The newest archived run of every runtime class, traced and drawn the ways a user can see it.

For each runtime class under the archive root (its newest run that has a compiled.log):

1. the trace matches the run's own compiled.log;
2. the static figure, after fit_layout, at 8 canvas sizes in both themes: no rectangle with a
   non-finite or negative size, lane labels that do not overlap, title and legend inside the
   canvas, and the theme changes colours only (same rectangles, boxes and texts);
3. the notebook view (SequenceView) at four windows, scrolled and reset: the window never
   collapses, there are no more '@' tab labels than boxes in view, reset shows everything; a
   sampled pulse's hover reads the same zoomed out and zoomed in, never blank at the middle of
   its own bar;
4. the control-flow boxes: boxes of one construct do not overlap, and a nested box lies inside a
   box one level up;
5. up to 6 sweep points: each selects and lays out something, and shows the same placements and
   commands whether reached going forward, going backward, or traced fresh at that point.

A runtime whose main() opens an instrument-server client is not traced (tracing would send real
commands), and a missing archive root is reported: both are NOT TESTED, not passed. Exits 1 on any
failure or anything not tested. No board needed.

    python archive_checks.py [--root DIR] [--only SUBSTRING]
"""
import argparse
import logging
import math
import re
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths_local                                                       # noqa: E402
from acadia_qmsmt.sequence_viz import (SequenceView, compare_with_compiled_log,  # noqa: E402
                                       plotting, trace_folder)

CLASS_RE = re.compile(r"from runtime import (\w+)")
SIZES = ((4, 2.2), (6, 3), (12, 6), (20, 5), (5, 14), (30, 8), (3, 12), (40, 3))


def newest_per_class(root):
    """{runtime class: newest run folder with a compiled.log} under ``root``."""
    runs = [p.parent for p in Path(root).rglob("compiled.log")]
    per_experiment = defaultdict(list)
    for run in runs:
        per_experiment[run.parent.parent].append(run)
    candidates = [sorted(v)[-1] for v in per_experiment.values()]

    def runtime_class(folder):
        try:
            match = CLASS_RE.search((folder / "run.py").read_text(errors="replace"))
            written = (folder / "compiled.log").stat().st_mtime
        except OSError:
            return None, 0.0
        return (match.group(1) if match and (folder / "kwargs.json").exists() else None), written

    newest = {}
    with ThreadPoolExecutor(32) as pool:
        for folder, (name, written) in zip(candidates, pool.map(runtime_class, candidates)):
            if name and (name not in newest or written > newest[name][1]):
                newest[name] = (folder, written)
    return {name: folder for name, (folder, _written) in newest.items()}


def drawn(axes):
    rectangles = sum(isinstance(a, Rectangle) for a in axes.get_children())
    return rectangles, tuple(sorted(t.get_text() for t in axes.texts))


def figure_problems(trace, name):
    problems = []
    for size in SIZES:
        seen = {}
        for theme_name, theme in (("light", plotting.LIGHT_THEME), ("dark", plotting.DARK_THEME)):
            where = f"{size[0]}x{size[1]}in {theme_name}"
            figure, axes = plt.subplots(figsize=size)
            try:
                plotting.draw(axes, trace, theme=theme)
                plotting.fit_layout(figure, axes)
                figure.canvas.draw()
                renderer = figure.canvas.get_renderer()
                canvas = figure.get_window_extent()
                for artist in axes.get_children():
                    if isinstance(artist, Rectangle):
                        w, h = artist.get_width(), artist.get_height()
                        if not (math.isfinite(w) and math.isfinite(h)) or w < -1e-9 or h < -1e-9:
                            problems.append(f"{where}: a rectangle of size ({w:.4g}, {h:.4g})")
                            break
                labels = [(t.get_text().splitlines()[0], t.get_window_extent(renderer))
                          for t in axes.get_yticklabels() if t.get_text()]
                for (a, box), (b, other) in zip(labels, labels[1:]):
                    overlap = min(box.y1, other.y1) - max(box.y0, other.y0)
                    if overlap > 0.5 and min(box.x1, other.x1) - max(box.x0, other.x0) > 0.5:
                        problems.append(f"{where}: lane labels {a!r} and {b!r} overlap by "
                                        f"{overlap:.1f} px")
                        break
                for what, artist in (("title", axes.title), ("legend", axes.get_legend())):
                    if artist is None or (hasattr(artist, "get_text") and not artist.get_text()):
                        continue
                    box = artist.get_window_extent(renderer)
                    if (box.x0 < canvas.x0 - 1 or box.x1 > canvas.x1 + 1
                            or box.y0 < canvas.y0 - 1 or box.y1 > canvas.y1 + 1):
                        problems.append(f"{where}: the {what} runs off the canvas "
                                        f"({box.x0:.0f}..{box.x1:.0f} x {box.y0:.0f}..{box.y1:.0f} "
                                        f"of {canvas.x1:.0f}x{canvas.y1:.0f} px)")
                seen[theme_name] = drawn(axes)
            except Exception as exc:                                     # noqa: BLE001
                problems.append(f"{where}: {type(exc).__name__}: {exc}")
            finally:
                plt.close(figure)
        if len(seen) == 2 and seen["light"] != seen["dark"]:
            problems.append(f"{size[0]}x{size[1]}in: the theme changed what is drawn")
    return [f"{name} {p}" for p in problems]


def view_problems(trace, name, samples=12):
    problems = []
    figure, axes = plt.subplots(figsize=(12, 6))
    try:
        view = SequenceView(trace, axes)
        length = max(trace.length_ns, 1.0)
        ns = trace.ns_per_cycle
        regions = plotting.branch_regions(trace)
        for low, high in ((0.0, length), (length * 0.2, length * 0.4),
                          (length * 0.45, length * 0.46), (length * 0.9, length)):
            view.set_window(low, high)
            figure.canvas.draw()
            seen_low, seen_high = view.xlim_ns
            if seen_high <= seen_low:
                problems.append(f"window {low:.0f}..{high:.0f} ns collapsed to "
                                f"{seen_low}..{seen_high}")
            labels = [t for t in axes.texts if t.get_text().startswith("@") and t.get_visible()]
            boxes = [r for r in regions if r[0] * ns < seen_high and r[1] * ns > seen_low]
            if len(labels) > len(boxes):
                problems.append(f"{len(labels)} tab labels for {len(boxes)} boxes in view at "
                                f"{low:.0f}..{high:.0f} ns")
        for step in (1, -1, 1, -1):
            view._on_scroll(SimpleNamespace(inaxes=axes, xdata=length * 0.3 / view.divisor,
                                            ydata=1.0, step=step, button=None, key=None, x=0, y=0))
        view.reset()
        low, high = view.xlim_ns
        if low > view.full_xlim[0] + 1e-6 or high < view.full_xlim[1] - 1e-6:
            problems.append(f"reset left {low:.0f}..{high:.0f} of {view.full_xlim}")

        def tooltip(x, y):
            view._compute_tooltip(SimpleNamespace(inaxes=axes, xdata=x, ydata=y, x=0, y=0,
                                                  button=None, key=None))
            return view._hover.get_text() if view._hover.get_visible() else None

        index = [e for e in view._hover_index if e[0] is not None and e[5] == "toggle"]
        for lane_y, x0, x1, pulse, _length, _kind in index[::max(len(index) // samples, 1)][:samples]:
            view.reset()
            figure.canvas.draw()
            middle_ns = (x0 + x1) / 2 * view.divisor
            far = tooltip(middle_ns / view.divisor, lane_y)
            width = max((x1 - x0) * view.divisor * 6, length * 1e-4)
            view.set_window(middle_ns - width / 2, middle_ns + width / 2)
            figure.canvas.draw()
            near = tooltip(middle_ns / view.divisor, lane_y)
            if far is None or near is None:
                problems.append(f"{pulse!r}: blank hover at the middle of its own bar "
                                f"({'zoomed out' if far is None else 'zoomed in'})")
            elif far != near:
                problems.append(f"{pulse!r}: hover reads {far!r} zoomed out, {near!r} zoomed in")
    except Exception as exc:                                             # noqa: BLE001
        problems.append(f"{type(exc).__name__}: {exc}")
    finally:
        plt.close(figure)
    return [f"{name} view: {p}" for p in problems]


def shown(trace):
    return (tuple((p.index, p.start, p.stop) for p in trace.placements),
            tuple((c.channel, c.start, c.length, c.pulse) for c in trace.commands))


def structure_problems(trace, folder, name, cap=6):
    problems = []
    regions = plotting.branch_regions(trace)
    by_key = defaultdict(list)
    for start, stop, _context, info in regions:
        by_key[info.get("key")].append((start, stop, info.get("level", 1)))
    for key, spans in by_key.items():
        spans.sort()
        if any(b[0] < a[1] for a, b in zip(spans, spans[1:])):
            problems.append(f"boxes of construct {key} overlap")
    for start, stop, _context, info in regions:
        level = info.get("level", 1)
        if level > 1 and not any(s0 <= start and stop <= s1 and lv == level - 1
                                 for spans in by_key.values() for s0, s1, lv in spans):
            problems.append(f"the level-{level} box {start}..{stop} lies in no level-{level - 1} box")
            break
    n = trace.n_points
    points = sorted({0, n - 1, n // 2, 1, n // 4, 3 * n // 4} & set(range(n)))[:cap]
    seen = {}
    for order in (points, points[::-1]):
        for point in order:
            try:
                trace.select_point(point)
            except Exception as exc:                                     # noqa: BLE001
                problems.append(f"point {point}: select_point raised {type(exc).__name__}: {exc}")
                return [f"{name} structure: {p}" for p in problems]
            if not trace.placements or trace.length_ns <= 0:
                problems.append(f"point {point}: nothing laid out")
            state = shown(trace)
            if seen.setdefault(point, state) != state:
                problems.append(f"point {point} differs going forward and going backward")
    for point in points[1:3]:
        if shown(trace_folder(folder, point=point, envelopes=False)) != seen[point]:
            problems.append(f"point {point} differs from a fresh trace at that point")
    trace.select_point(0)
    return [f"{name} structure: {p}" for p in problems]


def main():
    logging.disable(logging.WARNING)
    warnings.filterwarnings("ignore", category=UserWarning)   # tight_layout notices
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=paths_local.load().get("archive_root"))
    parser.add_argument("--only", default=None, help="substring of the runtime class name")
    args = parser.parse_args()
    if not args.root or not Path(args.root).is_dir():
        print(f"NOT TESTED: no archive root ({args.root!r}); set archive_root in "
              f"paths.local.yaml or pass --root")
        return 1
    newest = newest_per_class(args.root)
    names = sorted(n for n in newest if not args.only or args.only in n)
    failures, untested = [], []
    print(f"{len(names)} runtime classes under {args.root}, the newest run of each")
    for name in names:
        folder = newest[name]
        try:
            trace = trace_folder(folder, point=0)
        except Exception as exc:                                         # noqa: BLE001
            if type(exc).__name__ == "InstrumentAccessBlocked":
                untested.append(f"{name}: its main() opens an instrument-server client")
                print(f"  {name:44s} NOT TESTED (opens instruments)")
            else:
                failures.append(f"{name} trace: {type(exc).__name__}: {exc}")
                print(f"  {name:44s} TRACE FAILED {type(exc).__name__}")
            continue
        found = []
        compared = compare_with_compiled_log(trace, folder)
        if not compared["match"]:
            found.append(f"{name}: does not match compiled.log ({folder})")
        found += (figure_problems(trace, name) + view_problems(trace, name)
                  + structure_problems(trace, folder, name))
        failures += found
        print(f"  {name:44s} {'ok' if not found else f'{len(found)} problem(s)'}  {folder}")
    for line in failures:
        print(f"FAIL {line}")
    for line in untested:
        print(f"NOT TESTED {line}")
    tested = len(names) - len(untested)
    print(f"{'PASSED' if not failures else 'FAILED'}: {tested} classes tested, "
          f"{len(failures)} problem(s), {len(untested)} not tested")
    return 1 if failures or untested else 0


if __name__ == "__main__":
    raise SystemExit(main())
