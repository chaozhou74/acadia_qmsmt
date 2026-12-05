"""
Rebuild a runtime from a saved data folder.

A folder produced by ``Runtime.deploy`` is self-describing:

===================== ====================================================
``kwargs.json``       every field; IOConfig fields are stored as *resolved*
                      config dicts (see ``QMsmtRuntime._dump_fields``), so
                      no yaml lookup and no path fixups are needed
``runtime.py``        the runtime source exactly as it was that day
``acadia_qmsmt.py``   the qmsmt library exactly as it was that day
``compiled.log``      the sequencer program that actually ran
===================== ====================================================

The class comes from ``acadia_qmsmt.utils.saved_runtime_loader``, the same path
acadia_gui's ``LivePlotWidget`` uses -- so a folder that opens in the GUI traces
here, and vice versa. The instance is built from ``kwargs.json`` alone, as on the
board, without loading the recorded data.
"""
import contextlib
import json
import logging
from pathlib import Path

logger = logging.getLogger("sequence_viz")


def is_data_folder(folder):
    """True if ``folder`` looks like a deployed data folder."""
    try:
        folder = Path(folder)
    except TypeError:
        return False
    return (folder / "kwargs.json").is_file() and (folder / "runtime.py").is_file()


def _has_own_load(runtime_cls):
    """True if a class between ``runtime_cls`` and acadia's Runtime defines its own ``load``."""
    from acadia.runtime import Runtime
    for klass in runtime_cls.__mro__:
        if klass is Runtime:
            return False
        if "load" in vars(klass):
            return True
    return False


class _NoRecords:
    """Stands in for acadia's DataManager while a runtime's own load() runs: reads nothing."""

    def __init__(self, *args, **kwargs):
        pass

    def load(self, *args, **kwargs):
        return None

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@contextlib.contextmanager
def _records_not_read(runtime_cls):
    """Every name a load() can reach DataManager by, swapped for _NoRecords, then restored."""
    import sys
    import acadia
    import acadia.runtime
    targets = [acadia, acadia.runtime, sys.modules.get(runtime_cls.__module__)]
    saved = [(module, module.DataManager) for module in targets
             if module is not None and hasattr(module, "DataManager")]
    try:
        for module, _real in saved:
            module.DataManager = _NoRecords
        yield
    finally:
        for module, real in saved:
            module.DataManager = real


def load_runtime(folder, use_saved_qmsmt=True, overrides=None):
    """Reconstruct the runtime object a data folder was produced by.

    :param use_saved_qmsmt: import against the ``acadia_qmsmt.py`` saved in the
        folder rather than the installed package — the faithful choice for an
        archived run. If that import fails the installed package is used instead,
        matching how acadia_gui's ``LivePlotWidget`` handles it.
    :param overrides: field values to replace after construction, e.g. shrinking
        a sweep so the dry run is quick.
    :return: ``(runtime, class_name, used_saved_qmsmt)``
    """
    return _load_runtime(folder, use_saved_qmsmt, overrides)[:3]


def _load_runtime(folder, use_saved_qmsmt, overrides):
    """:func:`load_runtime`, plus why a requested saved copy could not be used (or None)."""
    from acadia_qmsmt.utils.saved_runtime_loader import get_saved_runtime_class

    folder = Path(folder)
    if not is_data_folder(folder):
        raise FileNotFoundError(
            f"{folder} is not a deployed data folder "
            f"(needs kwargs.json and runtime.py)")

    def load(use_saved):
        # Runtime.load without reading the recorded data, which the tracer never uses and which
        # took seconds on a large folder. A runtime with its own load() (e.g. one that sets fields
        # an older run's kwargs.json lacks to the values that run used) is built by that load(),
        # with record reading switched off.
        from acadia import DataManager
        runtime_cls = get_saved_runtime_class(str(folder), use_saved)
        if _has_own_load(runtime_cls):
            with _records_not_read(runtime_cls):
                runtime = runtime_cls.load(str(folder))
        else:
            with open(folder / "kwargs.json") as fh:
                runtime = runtime_cls(**runtime_cls._untransform_arg(json.load(fh)))
        runtime.data_manager = DataManager()
        runtime.local_directory = str(folder)
        return runtime

    used_saved, fallback_reason = bool(use_saved_qmsmt), None
    if used_saved:
        try:
            runtime = load(True)
        except Exception as exc:
            fallback_reason = f"{type(exc).__name__}: {exc}"
            logger.warning("Failed to load the acadia_qmsmt.py saved in %s (%s); "
                           "falling back to the installed package", folder, exc,
                           exc_info=True)
            used_saved = False
    if not used_saved:
        runtime = load(False)

    for name, value in (overrides or {}).items():
        setattr(runtime, name, value)

    return runtime, type(runtime).__name__, used_saved, fallback_reason


def trace_folder(folder, point=0, envelopes=True,
                 use_saved_qmsmt=True, overrides=None, **trace_kwargs):
    """Load a data folder and trace the sequence it ran. Returns a SequenceTrace."""
    from .tracing import trace_runtime

    runtime, class_name, used_saved, fallback_reason = _load_runtime(
        folder, use_saved_qmsmt, overrides)
    trace = trace_runtime(runtime, point=point,
                          envelopes=envelopes, **trace_kwargs)
    trace.runtime_class = class_name
    trace.source = str(folder)
    trace.used_saved_qmsmt = used_saved
    trace.saved_qmsmt_error = fallback_reason
    return trace
