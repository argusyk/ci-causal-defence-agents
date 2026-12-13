"""Read-only bridge to the published D1 twin (../D1_digital_twin/src).

D1 is imported as the package ``d1src`` (its modules use relative imports and D3's own package is also
called ``src``). Byte-code writing is disabled while D1 is imported, so nothing is written into the D1
folder. ``d1_hashes()`` returns the sha256 of every D1 source file (checked in E1: D1 stays byte-identical).
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

D3_ROOT = Path(__file__).resolve().parents[1]
RESEARCH = D3_ROOT.parent
D1_ROOT = RESEARCH / "D1_digital_twin"
D1_SRC = D1_ROOT / "src"
D2_RES = RESEARCH / "D2_ot_detector" / "results"


def _load_d1():
    if "d1src" in sys.modules:
        return sys.modules["d1src"]
    old = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec = importlib.util.spec_from_file_location("d1src", D1_SRC / "__init__.py",
                                                      submodule_search_locations=[str(D1_SRC)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["d1src"] = mod
        spec.loader.exec_module(mod)
        import d1src.grid  # noqa: F401
        import d1src.model  # noqa: F401
        import d1src.solvers  # noqa: F401
        import d1src.scenarios  # noqa: F401
    finally:
        sys.dont_write_bytecode = old
    return mod


_load_d1()
from d1src import grid as d1grid  # noqa: E402
from d1src import model as d1model  # noqa: E402
from d1src import solvers as d1solvers  # noqa: E402
from d1src import scenarios as d1scen  # noqa: E402


def d1_hashes() -> dict:
    out = {}
    for p in sorted(D1_SRC.glob("*.py")) + sorted((D1_ROOT / "experiments").glob("*.py")):
        out[str(p.relative_to(D1_ROOT)).replace("\\", "/")] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


__all__ = ["d1grid", "d1model", "d1solvers", "d1scen", "d1_hashes", "D1_ROOT", "D2_RES", "D3_ROOT"]
