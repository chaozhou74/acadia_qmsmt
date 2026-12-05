"""
Interactive viewport for a traced sequence: drag a box to zoom.

The interaction lives here rather than in a GUI because it is pure matplotlib
event handling -- it works identically on an ipympl canvas in a notebook and on a
``FigureCanvasQTAgg`` inside acadia_gui. The GUI supplies the window, the file
picker and the toolbar; this class supplies the behaviour, so there is one
implementation to keep correct.

Controls
    drag             box-zoom to that time window and lane range
    double-click     reset to the full sequence
    r                reset
    scroll           zoom the time axis about the cursor
    shift+drag       pan

Re-rendering on every viewport change is what makes zooming useful: label
density, the ns/µs unit and the envelope overlay are all chosen for the window
currently in view, and marks outside it are culled.
"""
import math
import time

import numpy as np

from matplotlib.backend_bases import TimerBase
from matplotlib.transforms import Bbox

from .plotting import draw, fit_layout


class SequenceView:
    """Own an axes and keep it showing ``trace`` at the current viewport."""

    MIN_SPAN_NS = 2.0

    # Half a lane height (LANE_HEIGHT / 2), for deciding whether the cursor is on
    # a pulse bar when hovering.
    HOVER_HALF_HEIGHT = 0.31

    # Some backends (ipympl among them) never set MouseEvent.dblclick, so the
    # double click is also detected by timing. Compared in pixels, not data
    # coordinates -- a reset changes the data scale underfoot.
    DOUBLE_CLICK_SECONDS = 0.4
    DOUBLE_CLICK_PIXELS = 8

    # Cap high-frequency zoom/pan re-renders (~30 fps); events arriving faster
    # coalesce, so a fast scroll does one render at the end instead of dozens.
    RENDER_INTERVAL_S = 0.03

    def __init__(self, trace, ax, on_viewport=None, on_lanes=None, on_tab=None, **draw_kwargs):
        self.trace = trace
        self.ax = ax
        self.canvas = ax.figure.canvas
        self.draw_kwargs = draw_kwargs
        self.on_viewport = on_viewport      # called with the time window after each render
        self.on_lanes = on_lanes            # ... and with the lane range (a scrollbar each)
        # called with (construct key, event, outer) on a tab click; outer = the passes of the
        # constructs around the clicked box, which with the key names that one execution
        self.on_tab = on_tab

        self.full_xlim = (0.0, max(trace.length_ns, 1.0))
        self.xlim_ns = self.full_xlim
        self.ylim = None

        self._press = None
        self._last_xy = None
        self._last_click = None
        self._rubber = None
        self._bg = None             # cached plot background for blitting the rubber band
        self._rubber_box = None     # pixel box the rubber band was last blitted over
        self._clean = None          # the last finished frame, without tooltip / readout
        self._overlay_box = None    # pixel box the tooltip / readout cover on screen
        self._cids = []
        self._hover = None          # tooltip annotation, rebuilt on every render
        self._readout = None        # bottom-left time/IQ readout, rebuilt on every render
        self._readout_text = None   # its current text, to skip redundant redraws
        self._pulse_iq = []         # (lane y, x0, x1, io_name, pulse) per pulse, for IQ
        self._hover_index = []      # (lane y, x0, x1, name, length_ns) per pulse
        self._branch_regions = []   # (x0, x1, y_bottom, y_top, caption), hovered near edge
        self._hover_key = None      # the bar the tooltip is currently on
        self._layout_key = None     # canvas size the cached margins were fit for
        self._layout_pars = None    # cached subplot margins (tight_layout is slow)
        self._timer = None          # coalesces throttled renders
        self._timer_running = False
        self._pending = False
        self._last_render = 0.0     # when the last frame reached the screen
        self._frame_start = None    # set while a frame is in flight (render -> draw_event)
        self._frame_s = self.RENDER_INTERVAL_S   # measured frame time, paces the throttle
        self._drawn_xlim = self.xlim_ns          # the window the axes currently show
        self._press_px = None
        self.render()
        self._connect()

    # ---------------- rendering ----------------

    @property
    def divisor(self):
        """Plotted-unit divisor of the DRAWN window (1 for ns, 1000 for µs) -- event xdata is
        in its units, even while a newer window waits for its frame."""
        from .plotting import _time_scale
        return _time_scale(self._drawn_xlim[1] - self._drawn_xlim[0])[0]

    def _x_to_ns(self, x_px):
        """A canvas pixel column as a time in the pending window."""
        box, (lo, hi) = self.ax.bbox, self.xlim_ns
        return lo + (x_px - box.x0) / max(box.width, 1.0) * (hi - lo)

    def render(self):
        self._frame_start = time.monotonic()
        self._clean = None          # the snapshot is of the old frame until this one is drawn
        draw(self.ax, self.trace, xlim_ns=self.xlim_ns, **self.draw_kwargs)
        self._drawn_xlim = self.xlim_ns
        self._install_hover()       # draw() cleared the axes, so rebuild the tooltip
        if self.ylim is not None:
            self.ax.set_ylim(*self.ylim)
        self._fit_layout()
        self.canvas.draw_idle()
        if self.on_viewport:
            self.on_viewport(self.xlim_ns)
        if self.on_lanes:
            self.on_lanes(self.ylim or self.full_ylim)

    @property
    def full_ylim(self):
        """The whole lane stack, as draw() lays it out."""
        return (-0.7, len(self.trace.channels) - 0.3)

    @staticmethod
    def _slide(lo, hi, full):
        """``(lo, hi)`` moved back inside ``full`` keeping its width (all of ``full`` if wider)."""
        if hi - lo >= full[1] - full[0]:
            return full
        shift = max(full[0] - lo, 0.0) - max(hi - full[1], 0.0)
        return lo + shift, hi + shift

    def _fit_layout(self):
        """Reserve room for the outside legend and lane labels.

        ``fit_layout`` runs ``tight_layout``, which is far too slow to call on
        every zoom frame -- but the margins only change when the canvas is
        resized. So compute them once per size and just re-apply the cached
        margins on subsequent renders.
        """
        fig = self.ax.figure
        key = ((self.canvas.get_width_height()
                if hasattr(self.canvas, "get_width_height") else None),
               getattr(self.ax, "_seqviz_tab_levels", 0))       # the tab rows take height
        if self._layout_pars is None or key != self._layout_key:
            fit_layout(fig, self.ax)
            sp = fig.subplotpars
            self._layout_pars = dict(left=sp.left, right=sp.right,
                                     top=sp.top, bottom=sp.bottom)
            self._layout_key = key
        else:
            fig.subplots_adjust(**self._layout_pars)

    def set_window(self, t0_ns, t1_ns, ylim=None, throttle=False):
        """Show ``[t0_ns, t1_ns]``, clamped to the sequence and a sane minimum. ``throttle``
        paces renders to the measured frame time, for a caller that sends many (a scrollbar)."""
        self._apply_window(t0_ns, t1_ns, ylim, throttle=throttle)

    def _apply_window(self, t0_ns, t1_ns, ylim=None, throttle=False):
        lo, hi = sorted((float(t0_ns), float(t1_ns)))
        if hi - lo < self.MIN_SPAN_NS:
            mid = 0.5 * (lo + hi)
            lo, hi = mid - self.MIN_SPAN_NS / 2, mid + self.MIN_SPAN_NS / 2
        self.xlim_ns = self._slide(lo, hi, self.full_xlim)
        if ylim is not None:
            self.ylim = self._slide(*sorted(ylim), self.full_ylim)
        if throttle:
            self._request_render()
        else:
            self.render()

    def set_lanes(self, y0, y1, throttle=False):
        """Show lanes ``[y0, y1]`` (lane coordinates: channel i of trace.channels sits at
        len(channels) - 1 - i), kept inside the stack."""
        self.ylim = self._slide(*sorted((float(y0), float(y1))), self.full_ylim)
        if throttle:
            self._request_render()
        else:
            self.render()

    def _request_render(self):
        """Render now if no frame is in flight and the last one is a frame time old, else
        coalesce into one trailing render: a burst of scroll/pan events then costs one
        frame per frame time, and the view lands on the latest window."""
        interval = min(max(self._frame_s, self.RENDER_INTERVAL_S), 0.5)
        idle = self._frame_start is None and not self._timer_running
        if idle and time.monotonic() - self._last_render >= interval:
            self.render()
            return
        self._pending = True
        if not self._timer_running:
            if self._timer is None:
                self._timer = self.canvas.new_timer()
                self._timer.single_shot = True
                self._timer.add_callback(self._flush_render)
            if type(self._timer) is TimerBase:     # no event loop (Agg): it never fires
                self._pending = False
                self.render()
                return
            self._timer.interval = max(int(interval * 1000), 1)
            self._timer_running = True
            self._timer.start()

    def _on_draw(self, _event):
        """A frame reached the screen: time it (render() to here, where the raster is), and
        keep it as the clean background the tooltip and readout are blitted onto."""
        if self._frame_start is not None:
            self._frame_s = 0.5 * self._frame_s + 0.5 * (time.monotonic() - self._frame_start)
            self._frame_start = None
        self._last_render = time.monotonic()
        if getattr(self.canvas, "supports_blit", False):
            try:
                self._clean = self.canvas.copy_from_bbox(self.ax.figure.bbox)
                self._draw_overlays()       # animated artists are left out of the frame
                self._overlay_box = self._extent(self._overlays())
            except Exception:
                self._clean = None

    def _overlays(self):
        return [a for a in (self._hover, self._readout) if a is not None and a.get_visible()]

    def _draw_overlays(self):
        for artist in self._overlays():
            self.ax.draw_artist(artist)

    def _extent(self, artists):
        """Pixel box around drawn artists, a text's rounded frame included; None if none."""
        renderer = self.canvas.get_renderer()
        boxes = []
        for artist in artists:
            boxes.append(artist.get_window_extent(renderer))
            patch = getattr(artist, "get_bbox_patch", lambda: None)()
            if patch is not None:
                boxes.append(patch.get_window_extent(renderer))
        return Bbox.union(boxes).padded(3) if boxes else None

    def _blit_changed(self, before, after):
        """Repaint only where an overlay was and now is. Each blit is a synchronous
        repaint of that area, and a whole-figure one per mouse move is slow on a
        high-DPI display."""
        boxes = [box for box in (before, after) if box is not None]
        if boxes:
            self.canvas.blit(Bbox.union(boxes))

    def _refresh_overlays(self):
        """Show a tooltip / readout change: paste the clean frame back where the overlays
        were, draw them again and repaint only that area (about a millisecond), rather than
        re-rasterising the whole plot."""
        if self._clean is None:
            self.canvas.draw_idle()         # no current frame to blit onto yet
            return
        try:
            before = self._overlay_box
            if before is not None:          # outside it the buffer already is the clean frame
                height = self.ax.figure.bbox.height
                self.canvas.restore_region(
                    self._clean, xy=(0, 0),
                    bbox=(math.floor(before.x0), math.floor(height - before.y1),
                          math.ceil(before.x1), math.ceil(height - before.y0)))
            self._draw_overlays()
            self._overlay_box = self._extent(self._overlays())
            self._blit_changed(before, self._overlay_box)
        except Exception:
            self._clean = None
            self.canvas.draw_idle()

    def _flush_render(self):
        self._timer_running = False
        if self._pending:
            self._pending = False
            self.render()

    def reset(self):
        self.xlim_ns = self.full_xlim
        self.ylim = None
        self.render()

    def set_point(self, index):
        """Show another captured sweep point. No re-tracing -- the schedule is
        shared and only the pulse data and register lengths change."""
        zoomed = self.xlim_ns != self.full_xlim
        self.trace.select_point(index)
        self.full_xlim = (0.0, max(self.trace.length_ns, 1.0))
        if not zoomed:              # the whole sequence stays in view as its length changes
            self.xlim_ns = self.full_xlim
        self.render()

    def relayout(self):
        """Re-run the layout after changing ``loop_counts`` or ``path_choices``.

        Both change how many placements there are and therefore the total length, so
        the full-view limits are recomputed. Still no re-trace: the compiled schedule
        is unaffected by which path you choose to draw.
        """
        self.trace.relayout()
        self.full_xlim = (0.0, max(self.trace.length_ns, 1.0))
        self.reset()

    # ---------------- events ----------------

    def _connect(self):
        for event, handler in [
            ("button_press_event", self._on_press),
            ("motion_notify_event", self._on_motion),
            ("button_release_event", self._on_release),
            ("scroll_event", self._on_scroll),
            ("key_press_event", self._on_key),
            ("draw_event", self._on_draw),
            ("resize_event", self._on_resize),
        ]:
            self._cids.append(self.canvas.mpl_connect(event, handler))

    def disconnect(self):
        for cid in self._cids:
            self.canvas.mpl_disconnect(cid)
        self._cids = []
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:
                pass
        self._timer_running = False

    def _toolbar_busy(self):
        """True while matplotlib's own zoom/pan tool is armed -- yield to it."""
        toolbar = getattr(self.canvas, "toolbar", None)
        return bool(getattr(toolbar, "mode", "") or "")

    def _on_press(self, event):
        if self._toolbar_busy():
            return
        tab = self._hit_tab(event)
        if tab is not None:                 # above the axes, so never a zoom drag
            if event.button == 1 and self.on_tab is not None:
                self.on_tab(tab["key"], event, tab.get("outer", ()))
            return
        if event.inaxes is not self.ax:
            return
        if event.button != 1 and not event.dblclick:
            return

        if self._is_double_click(event):
            self._last_click = None      # a third click starts over
            self._press = None
            self.reset()
            return
        if event.button != 1:
            return

        self._last_xy = None        # never fall back to a previous drag's end
        self._press = (event.xdata, event.ydata,
                       bool(event.key and "shift" in event.key))
        self._press_px = event.x
        self._hide_hover()          # get the tooltip out of the way while dragging

    def _is_double_click(self, event):
        now = time.monotonic()
        previous, self._last_click = self._last_click, (now, event.x, event.y)
        if event.dblclick:
            return True
        if previous is None:
            return False
        was, x, y = previous
        return (now - was < self.DOUBLE_CLICK_SECONDS
                and abs(event.x - x) <= self.DOUBLE_CLICK_PIXELS
                and abs(event.y - y) <= self.DOUBLE_CLICK_PIXELS)

    def _on_resize(self, _event):
        """The figure keeps its margin fractions through a resize, which clips the lane
        labels on a narrower canvas; re-render, which refits them for the new size."""
        self._request_render()

    def _on_motion(self, event):
        if event.xdata is not None:
            # remembered so a drag released outside the axes still zooms --
            # matplotlib reports xdata=None there, and dragging off the edge
            # of the plot is a normal gesture
            self._last_xy = (event.xdata, event.ydata)
        if self._press is None:
            self._update_hover(event)       # not dragging: show the pulse tooltip
            self._tab_cursor(self.on_tab is not None and self._hit_tab(event) is not None)
            return
        if event.xdata is None:
            return
        x0, y0, panning = self._press
        if panning:
            # in pixels: event.xdata is in the drawn frame, which lags the pending window
            lo, hi = self.xlim_ns
            shift = -(event.x - self._press_px) / max(self.ax.bbox.width, 1.0) * (hi - lo)
            self._press_px = event.x
            self.xlim_ns = self._slide(lo + shift, hi + shift, self.full_xlim)
            self._request_render()          # throttled -- pan fires per pixel
            self._press = (event.xdata, event.ydata, True)
            return
        self._show_rubber(x0, y0, event.xdata, event.ydata)

    def _on_release(self, event):
        if self._press is None:
            return
        x0, y0, panning = self._press
        self._press = None
        self._clear_rubber()
        if panning:
            return

        x1, y1 = ((event.xdata, event.ydata) if event.xdata is not None
                  else (self._last_xy or (None, None)))
        if x1 is None:
            self.canvas.draw_idle()
            return

        # a click rather than a drag: ignore, so stray clicks don't zoom
        lo_x, hi_x = self.ax.get_xlim()
        if abs(x1 - x0) < 0.005 * (hi_x - lo_x):
            self.canvas.draw_idle()
            return

        div = self.divisor
        ylim = None
        if y1 is not None and abs(y1 - y0) > 0.75:
            # snap to whole lanes so channels are never half-clipped
            lo, hi = sorted((y0, y1))
            ylim = (round(lo) - 0.5, round(hi) + 0.5)
        self.set_window(x0 * div, x1 * div, ylim=ylim)

    def _on_scroll(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        factor = 0.8 if event.button == "up" else 1.25
        centre = self._x_to_ns(event.x)
        lo, hi = self.xlim_ns
        self._apply_window(centre - (centre - lo) * factor,
                           centre + (hi - centre) * factor, throttle=True)

    def _on_key(self, event):
        if event.key in ("r", "R", "escape"):
            self.reset()

    # ---------------- rubber band ----------------

    def _show_rubber(self, x0, y0, x1, y1):
        from matplotlib.patches import Rectangle

        if self._rubber is None:
            self._rubber = Rectangle((0, 0), 0, 0, facecolor="#2a78d6",
                                     alpha=0.15, edgecolor="#2a78d6",
                                     linewidth=1.0, zorder=10)
            self.ax.add_patch(self._rubber)
        # snapshot the clean plot once at the start of a drag, then just repaint the
        # box on top of it -- a full draw_idle per mouse-move can't keep up (the box
        # flickers / rarely shows) and redraws the whole timeline each move
        if self._bg is None:
            self._rubber.set_visible(False)
            try:
                self.canvas.draw()
                self._bg = self.canvas.copy_from_bbox(self.ax.bbox)
            except Exception:
                self._bg = None
        # the box follows the actual drag height (no jump to full-height); a
        # short/flat drag is interpreted as time-only on release (see _on_release)
        if y0 is None or y1 is None:        # drag left the axes -- span full height
            y0, y1 = self.ax.get_ylim()[0], self.ax.get_ylim()[1]
        self._rubber.set_bounds(min(x0, x1), min(y0, y1),
                                abs(x1 - x0), abs(y1 - y0))
        self._rubber.set_visible(True)
        if self._bg is not None:
            try:
                self.canvas.restore_region(self._bg)
                self.ax.draw_artist(self._rubber)
                before, self._rubber_box = self._rubber_box, self._extent([self._rubber])
                self._blit_changed(before, self._rubber_box)
                return
            except Exception:
                self._bg = None
        self.canvas.draw_idle()

    def _clear_rubber(self):
        if self._rubber is not None:
            self._rubber.set_visible(False)
        self._bg = None
        self._rubber_box = None

    # ---------------- hover tooltip ----------------

    def _install_hover(self):
        """Rebuild the pulse index and the tooltip artist after a render.

        ``draw()`` clears the axes, so both are recreated every time. The index
        holds each pulse's lane and extent in the *plotted* unit (ns or µs, per
        the current zoom) plus its real length in ns.
        """
        channels = list(self.trace.channels)
        lane = {ch: len(channels) - 1 - i for i, ch in enumerate(channels)}
        ns = self.trace.ns_per_cycle / self.divisor
        # entry: (lane_y | None for full-height, x0, x1, name, length_ns, kind)
        # kind: "toggle" (pulse/capture: length<->name), "time" (dwell/gap: its
        # duration), "text" (control-flow: the caption)
        from .plotting import _stretch_groups, branch_box, branch_regions, branch_caption
        cyc_ns = self.trace.ns_per_cycle
        by_channel = {}
        for c in self.trace.commands:
            if c.channel in lane:
                by_channel.setdefault(c.channel, []).append(c)
        index = []
        # pulses only, for the bottom-left time/IQ readout: (lane y, x0, x1 in the plotted
        # unit, head command, stretch group or None) -- sampled lazily at the hovered time
        self._pulse_iq = []
        for ch, cmds in by_channel.items():
            cmds = sorted(cmds, key=lambda c: c.start)
            # a use_stretch pulse is three commands; hover the whole span, not just
            # the ARB head (else only the rising edge is hoverable) -- mirror draw()
            groups = _stretch_groups(cmds)
            skip = set()
            for i, c in enumerate(cmds):
                if i in skip:
                    continue
                group = groups.get(i)
                if group:
                    skip.update({i + 1, i + 2})
                    head, x0, x1 = group[0], group[0].start, group[2].stop
                else:
                    head, x0, x1 = c, c.start, c.stop
                length_ns = (x1 - x0) * cyc_ns
                if head.pulse:                    # pulse: hovers to length/name (toggle)
                    index.append((lane[ch], x0 * ns, x1 * ns, head.pulse,
                                  length_ns, "toggle"))
                    if head.io_name:
                        self._pulse_iq.append((lane[ch], x0 * ns, x1 * ns, head, group))
                elif head.kind == "CONST_CONT" and ch.startswith("ADC"):
                    index.append((lane[ch], x0 * ns, x1 * ns, "capture",
                                  length_ns, "toggle"))
                elif head.kind == "DWELL" and not head.is_padding:   # dwell: its time
                    index.append((lane[ch], x0 * ns, x1 * ns, "dwell",
                                  length_ns, "time"))
        # inter-block dead time spans the full height -- always its time
        for p in self.trace.drawn_blocks:
            if getattr(p, "gap_after", 0):
                index.append((None, p.stop * ns, (p.stop + p.gap_after) * ns,
                              "dead time", p.gap_after * cyc_ns, "time"))
        self._hover_index = index
        # control-flow regions are hovered near their dashed stroke (not the blank
        # interior) -- kept separate so the box's box geometry is available; each
        # nesting level is inset from its parent (see plotting.branch_box). Innermost
        # first, so where strokes meet the hover names the nested construct.
        self._branch_regions = []
        if self.draw_kwargs.get("show_branches", True):
            regions = branch_regions(self.trace)
            levels = max((info["level"] for *_, info in regions), default=1)
            for start, stop, context, info in sorted(regions, key=lambda r: -r[3]["level"]):
                yb, height = branch_box(info["level"], len(channels), levels)
                self._branch_regions.append(
                    (start * ns, stop * ns, yb, yb + height,
                     branch_caption(self.trace, context, info)))
        self._hover_key = None
        self._hover = self.ax.annotate(
            "", xy=(0, 0), xytext=(10, 12), textcoords="offset points",
            ha="left", va="bottom", fontsize=8, color="#1a1a19", zorder=20,
            bbox=dict(boxstyle="round,pad=0.35", fc="#fbfbe6", ec="#8c8b83",
                      lw=0.6), animated=True)
        self._hover.set_visible(False)

        # Readout below the time axis: the cursor time, plus the pulse amplitude / IQ when
        # the cursor is over a pulse. A blended transform pins x to the plot's left edge
        # (axes fraction) and y to the figure's bottom margin (figure fraction), so it sits
        # under the x-axis rather than on a lane, and left-aligns with the plot. Colours come
        # from the active theme so it reads in dark mode too.
        from matplotlib.transforms import blended_transform_factory
        from .plotting import LIGHT_THEME
        th = self.draw_kwargs.get("theme") or LIGHT_THEME
        below_axis = blended_transform_factory(
            self.ax.transAxes, self.ax.figure.transFigure)
        self._readout_text = None
        self._readout = self.ax.text(
            0.0, 0.018, "", transform=below_axis, ha="left", va="bottom", clip_on=False,
            fontsize=8, family="monospace", zorder=21,
            color=th.get("ink_primary", "#1a1a19"),
            bbox=dict(boxstyle="round,pad=0.3", fc=th.get("surface", "#ffffff"),
                      ec=th.get("ink_muted", "#8c8b83"), lw=0.6, alpha=0.95),
            animated=True)
        self._readout.set_visible(False)

    def _hit_pulse(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return None
        x, y = event.xdata, event.ydata
        gap_hit = None
        for entry in self._hover_index:
            lane_y, x0, x1 = entry[0], entry[1], entry[2]
            if not (x0 <= x <= x1):
                continue
            if lane_y is None:                 # full-height dead-time band
                gap_hit = gap_hit or entry
            elif abs(y - lane_y) <= self.HOVER_HALF_HEIGHT:
                return entry                   # a lane bar wins over the band
        return gap_hit

    def _tab_cursor(self, on_tab):
        """A pointing hand over a clickable tab, the normal arrow elsewhere."""
        if on_tab == getattr(self, "_on_tab_cursor", False):
            return
        self._on_tab_cursor = on_tab
        try:
            from matplotlib.backend_tools import Cursors
            self.canvas.set_cursor(Cursors.HAND if on_tab else Cursors.POINTER)
        except Exception:
            pass                            # a backend without cursors

    def _hit_tab(self, event):
        """The control-flow tab under the cursor (see plotting.draw), or None."""
        from .plotting import tab_row, tab_transform
        tabs = getattr(self.ax, "_seqviz_tabs", None)
        if not tabs or event.x is None:
            return None
        to_px = tab_transform(self.ax).transform
        levels = self.ax._seqviz_tab_levels
        for tab in tabs:
            bottom, height = tab_row(tab["level"], levels)
            (x0, y0), (x1, y1) = to_px([(tab["x0"], bottom), (tab["x1"], bottom + height)])
            if min(x0, x1) - 1 <= event.x <= max(x0, x1, x0 + 2) + 1 and y0 <= event.y <= y1:
                return tab
        return None

    def _hit_branch(self, event):
        """A control-flow region, but only when the cursor is near its dashed
        stroke (any of the four edges) -- not the blank interior."""
        if not self._branch_regions or event.xdata is None:
            return None
        x, y = event.xdata, event.ydata
        ext = self.ax.get_window_extent()
        xlo, xhi = self.ax.get_xlim()
        ylo, yhi = self.ax.get_ylim()
        tol_x = 6.0 * (xhi - xlo) / max(ext.width, 1.0)     # ~6 px, in data units
        tol_y = 6.0 * (yhi - ylo) / max(ext.height, 1.0)
        for region in self._branch_regions:
            x0, x1, yb, yt, _caption = region
            if not (x0 - tol_x <= x <= x1 + tol_x and yb - tol_y <= y <= yt + tol_y):
                continue
            if (abs(x - x0) <= tol_x or abs(x - x1) <= tol_x       # left/right stroke
                    or abs(y - yb) <= tol_y or abs(y - yt) <= tol_y):  # bottom/top
                return region
        return None

    def _update_hover(self, event):
        """The near-cursor tooltip and the bottom-left time/IQ readout, in one redraw."""
        if self._hover is None:
            return
        tip_changed = self._compute_tooltip(event)
        readout_changed = self._compute_readout(event)
        if tip_changed or readout_changed:
            self._refresh_overlays()

    def _compute_tooltip(self, event):
        """Point the near-cursor tooltip at whatever is under the cursor (no redraw).

        A pulse/capture shows the *other* attribute (length when labels are names, name
        when lengths); a dwell or dead-time band shows its duration; a control-flow box
        shows its caption when hovered near the stroke. Returns True if anything changed.
        """
        tab = self._hit_tab(event)
        hit = None if tab is not None else self._hit_pulse(event)
        if tab is not None:
            key = ("tab", tab["x0"], tab["level"])
            # inside the axes, a little below the tab rows, so the tip does not cover them
            top = self.ax.transData.inverted().transform((0, self.ax.bbox.y1 - 40))[1]
            anchor = (max(tab["x0"], self.ax.get_xlim()[0]), top)
            text = tab["tip"] + ("\nclick to change" if self.on_tab is not None else "")
        elif hit is not None:
            lane_y, x0, x1, name, length_ns, kind = hit
            key = (name, x0, x1, lane_y)
            lo, hi = self.ax.get_ylim()
            anchor = ((x0 + x1) / 2, lane_y if lane_y is not None else (lo + hi) / 2)
            if kind == "time":
                text = f"{length_ns:.0f} ns"
            else:                       # toggle: the attribute not shown as a label
                mode = self.draw_kwargs.get("pulse_label", "name")
                text = f"{length_ns:.0f} ns" if mode == "name" else name
        else:
            region = self._hit_branch(event)
            if region is None:
                if self._hover_key is None:
                    return False
                self._hover.set_visible(False)
                self._hover_key = None
                return True
            x0, x1, _yb, yt, text = region
            key = ("branch", x0)
            xlo, xhi = self.ax.get_xlim()
            anchor = (max(x0, xlo) + 0.01 * (xhi - xlo), yt)   # visible top-left
        if key == self._hover_key:      # already showing this
            return False
        self._hover.xy = anchor
        self._hover.set_text(text)
        self._hover.set_visible(True)
        self._hover_key = key
        return True

    def _compute_readout(self, event):
        """Update the bottom-left readout: the cursor time, plus the pulse amplitude and
        IQ when the cursor is on a pulse (just the time otherwise). Returns True if the
        text changed (so a redraw is worthwhile)."""
        if self._readout is None:
            return False
        if event.inaxes is not self.ax or event.xdata is None:
            if self._readout_text is None:
                return False
            self._readout.set_visible(False)
            self._readout_text = None
            return True
        t_ns = event.xdata * self.divisor
        time_str = (f"t = {t_ns / 1000:.4f} µs" if self.divisor >= 1000
                    else f"t = {t_ns:.1f} ns")
        iq = self._iq_at(event)
        text = (time_str if iq is None else
                f"{time_str}   |A| = {abs(iq):.3f}   "
                f"IQ = {iq.real:+.3f}{iq.imag:+.3f}j   "
                f"phase = {np.degrees(np.angle(iq)):+.1f}°")
        if text == self._readout_text:
            return False
        self._readout.set_text(text)
        self._readout.set_visible(True)
        self._readout_text = text
        return True

    def _iq_at(self, event):
        """Complex envelope value (DAC full scale) the DMA plays at the hovered pulse and
        time, from the envelope source the plot is drawn with, or None when the cursor is
        not on a pulse (see plotting.played_samples: a command plays the start of its memory,
        a stretched pulse holds a sample in between)."""
        from .plotting import played_samples, value_at
        x, y = event.xdata, event.ydata
        if y is None:
            return None
        source = self.draw_kwargs.get("envelope_source", "memory")
        cycles = x * self.divisor / self.trace.ns_per_cycle
        for lane_y, x0, x1, head, group in self._pulse_iq:
            if x0 <= x <= x1 and abs(y - lane_y) <= self.HOVER_HALF_HEIGHT:
                return value_at(played_samples(self.trace, head, group, source), cycles)
        return None

    def _hide_hover(self):
        dirty = False
        if self._hover is not None and self._hover.get_visible():
            self._hover.set_visible(False)
            dirty = True
        self._hover_key = None
        if self._readout is not None and self._readout.get_visible():
            self._readout.set_visible(False)
            self._readout_text = None
            dirty = True
        if dirty:
            self._refresh_overlays()


def interactive_view(trace, figsize=None, **draw_kwargs):
    """Open an interactive figure for ``trace``. Returns the :class:`SequenceView`.

    In a notebook select a widget backend first, otherwise the canvas receives no
    events::

        %matplotlib widget

    Keep a reference to the returned object -- dropping it drops the callbacks.
    """
    import matplotlib.pyplot as plt

    if figsize is None:
        figsize = (13, 1.2 + 0.62 * len(trace.channels))
    fig, ax = plt.subplots(figsize=figsize)
    view = SequenceView(trace, ax, **draw_kwargs)   # renders, and fits the layout
    fig._sequence_view = view          # keep alive for the figure's lifetime
    return view
