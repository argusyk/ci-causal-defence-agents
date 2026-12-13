"""Same Python packages inside and outside the Claude desktop app (orchestration only).

The project's venv uses the system and user site-packages, and some packages (pytz, python-dateutil, ...) were
installed to the user site from a shell of the Claude desktop app. That app is an MSIX package: Windows redirects
its writes under %APPDATA% to a private folder (%LOCALAPPDATA%/Packages/Claude_*/LocalCache/Roaming), which only
processes of the app see. A process started outside the app (start_final_detached.ps1 through WMI, a double-click,
a reboot) would then miss these packages. fix_user_site() adds that folder at the place the user site normally
takes in sys.path (before the base interpreter's site-packages, .pth files processed), so every job sees exactly
the package files all earlier jobs used. It does nothing when the user site is visible (inside the app).
Child processes started by joblib / loky receive the parent's sys.path.
"""
from __future__ import annotations

import glob
import os
import site
import sys


def fix_user_site() -> str | None:
    us = site.getusersitepackages()
    if os.path.isdir(us) or us in sys.path:
        return None
    ver = f"Python{sys.version_info.major}{sys.version_info.minor}"
    cands = sorted(glob.glob(os.path.join(os.environ.get("LOCALAPPDATA", ""), "Packages", "Claude_*", "LocalCache",
                                          "Roaming", "Python", ver, "site-packages")))
    if not cands:
        return None
    path = cands[0]
    before = list(sys.path)
    site.addsitedir(path)
    new = [p for p in sys.path if p not in before]
    rest = [p for p in sys.path if p not in new]
    base = [i for i, p in enumerate(rest) if os.path.normcase(p).endswith(os.path.normcase(os.path.join("Lib", "site-packages")))
            and os.path.normcase(sys.base_prefix) in os.path.normcase(p)]
    at = base[0] if base else len(rest)
    sys.path[:] = rest[:at] + new + rest[at:]
    return path


if __name__ == "__main__":
    print(fix_user_site())
    import dateutil  # noqa: F401
    import pandas  # noqa: F401
    import pytz  # noqa: F401
    print("ok", sys.path)
