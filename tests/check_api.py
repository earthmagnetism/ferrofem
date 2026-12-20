"""Run pytest and report public callable execution on a non-editable install (Python >= 3.12).

Only a successful suite with every public Python callable exercised passes.
Coverage counts entries into implementations. It cannot show that all inputs,
physical models, branches or hardware have been validated.
"""
from __future__ import annotations

from collections import defaultdict
import importlib
import inspect
import pkgutil
from pathlib import Path
import sys
import sysconfig

import pytest
import ferrofem


def inventory():
    entries = defaultdict(list)
    for spec in pkgutil.walk_packages(ferrofem.__path__, "ferrofem."):
        module = importlib.import_module(spec.name)
        for name, obj in vars(module).items():
            if name.startswith("_") or getattr(obj, "__module__", None) != spec.name:
                continue
            label = spec.name + "." + name
            if inspect.isfunction(obj):
                entries[obj.__code__].append(label)
            elif inspect.isclass(obj):
                for attr, fn in vars(obj).items():
                    if attr.startswith("_") and attr not in ("__init__", "__call__"):
                        continue
                    if isinstance(fn, property):
                        fn = fn.fget
                    if inspect.isfunction(fn):
                        entries[fn.__code__].append(label + "." + attr)
    return entries


def main():
    if not hasattr(sys, "monitoring"):
        raise SystemExit("The optional execution audit needs CPython 3.12 or newer.")
    package = Path(ferrofem.__file__).resolve()
    if Path(sysconfig.get_path("purelib")).resolve() not in package.parents:
        raise SystemExit(f"Use an installed wheel or sdist, found {package}")
    print("Installed package:", package)
    for name in ferrofem.__all__:
        getattr(ferrofem, name)
    print("Top-level exports resolved:", len(ferrofem.__all__))
    entries = inventory()
    hits = defaultdict(set)
    class Recorder:
        current = None

        def pytest_runtest_logstart(self, nodeid, location):
            self.current = nodeid

        def pytest_runtest_logfinish(self, nodeid, location):
            self.current = None

        def record(self, code, offset):
            if self.current:
                hits[code].add(self.current)

    rec = Recorder()
    mon = sys.monitoring
    slot = next(i for i in range(6) if mon.get_tool(i) is None)
    mon.use_tool_id(slot, "ferrofem.api")
    event = mon.events.PY_START
    mon.register_callback(slot, event, rec.record)
    try:
        for code in entries:
            mon.set_local_events(slot, code, event)
        status = pytest.main(["-q", "-rs", "-W", "error::RuntimeWarning",
                              str(Path(__file__).resolve().parent)], plugins=[rec])
    finally:
        for code in entries:
            mon.set_local_events(slot, code, 0)
        mon.register_callback(slot, event, None)
        mon.free_tool_id(slot)
    for code, names in sorted(entries.items(), key=lambda pair: pair[1][0]):
        print(" | ".join(names), "=>", ", ".join(sorted(hits.get(code, []))) or "UNTESTED")
    print(f"Public Python implementations exercised: {len(hits)}/{len(entries)} (aliases grouped)")
    return int(status) or int(set(entries) != set(hits))


if __name__ == "__main__":
    raise SystemExit(main())
