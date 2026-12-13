"""Verify the hash commitments of the evaluation protocol.

Checks, against the values recorded before (or, for the outputs, when) the corresponding runs were made:
  1. the frozen code: every file listed in results/FROZEN_CONFIG.json sha256.code (39 files) and the CPU guard listed
     in sha256.infrastructure (recorded as ../common/cpu_guard.py, distributed as infrastructure/cpu_guard.py);
     the sha256 of FROZEN_CONFIG.json itself as recorded in results/final_manifest.json;
  2. the orchestration and aggregation scripts of the final run (final_manifest.json orchestration_scripts_sha256);
  3. every final output listed in final_manifest.json outputs_sha256, and the development E3 outputs listed in
     FROZEN_CONFIG.json sha256.e3_dev_outputs;
  4. the sealed held-out specification protocol/D3_heldout_spec.md against its committed sha256 (the hash must also
     appear verbatim in the hash-registered held-out script and in the held-out result file), and the R12 block of
     results/ROUNDS.md against the sha256 recorded in FROZEN_CONFIG.json integrity.r12_prereg_sha256 (the hash must
     also appear in results/PROGRESS.md, where it was logged before any R12 run);
  5. the sibling repositories, only if present next to this one: ../D1_digital_twin (the D1 twin, 20 files,
     FROZEN_CONFIG.json sha256.d1) and ../D2_ot_detector/results (the two D2 calibration files, sha256.d2).
     A D1 file whose bytes differ only in line endings (CRLF vs LF, e.g. after a git checkout with line-ending
     conversion) is reported as "ok~" and does not count as a failure; the LF-normalised reference hashes below were
     computed from the exact files recorded in FROZEN_CONFIG.json.

Run (from any folder):  python tools/verify_hashes.py
Exit code 0 = every distributed file matches (and every sibling file present matches, at least up to line endings).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
HELDOUT_SPEC = "protocol/D3_heldout_spec.md"
HELDOUT_SHA = "dad8802f951cd41b77da0a77ab07e4a4368cd1c2d41e6a4d55122ec072f976de"   # committed before any D3 code (README)
INFRA_MAP = {"../common/cpu_guard.py": "infrastructure/cpu_guard.py"}
R12_BEGIN, R12_END = "<!-- R12-PREREG-BEGIN -->", "<!-- R12-PREREG-END -->"

# sha256 of the D1 files of FROZEN_CONFIG.json sha256.d1 after converting CRLF to LF (computed from the recorded bytes)
D1_LF_SHA = {
    "src/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "src/common.py": "252aaab3a73215443a11c03fdafe2a39660ffbfced6131f5d33847ff21feb7d5",
    "src/grid.py": "521f41b24ca0dd6774042a8731e03e812d324a7c42445ab2ebcdbd5e4033c505",
    "src/model.py": "ba7b007c5b8714827d55e850737ab16411246dd677f62c06ac8ff98bc17722b8",
    "src/plotting.py": "c3bf0e44dafd6e68214e0137faafb2f0d7d17b9a5a2c83d0fb0134be0675d5b7",
    "src/scenarios.py": "0adfe0ee460a5832cb7f5ac9c11f1c6f7a4d078c83c353e8f9a298e2c2f8b1c9",
    "src/solvers.py": "8c1a889e46e880b9e340b5b889306983cb594b9e4a2455791bd88bb7d010af07",
    "experiments/e1_figures.py": "7df58ef147b2dec09b905c04c967ccc9e82e5d8cb06e4e68776189f690343e39",
    "experiments/e1_verification.py": "76a22ee577f727f476f4e67691d3237298c5b1359b74ceb1ed4935e3be9f65f5",
    "experiments/e2_figures.py": "fd7c9c60f5e95b3aee13540aae22761f5fea987c5a1eba441836a9a74f741a14",
    "experiments/e2_monotonicity.py": "5b41f87e3a9ed84e6a26db20d24e20f8e25d5c5feb8b9470a6a2352dbc118613",
    "experiments/e3_case_study.py": "2e3156e078a9ef739a8d8a1d4aa76de6a75ae0b530fce5efd21e15f3056a1e39",
    "experiments/e3_figures.py": "6d17937450aad1c5ce72750cdfc4a868cd4c1e30f910c32287d3dbc809e5b13a",
    "experiments/e4_figures.py": "b6135cd5749a86dde416abef14d683b24d8fb91a3fb87c688be8e814ae32e229",
    "experiments/e4_solver_efficiency.py": "826e0e2fdec7c6a50832f062d85a0b04bb94143c26fba31cabbdebd2bc7e307d",
    "experiments/e5_scalability.py": "078a77e5e1907789a577e1987e746694bfe2d3151e40dda63724e773f683ad05",
    "experiments/e5b_switching_rule.py": "af006084669a8a79491d5baff2148790df405a2965e84d782a85d04eb2910558",
    "experiments/e6_ensembles.py": "e305e3b7a7cde5ca5d0ce70bbee3d1e2cc7ca3a3ef53a2d5abaf211faa394348",
    "experiments/e6_figures.py": "283d05b9f28dd74ae3c2644d1be3fd36325503dcb079c8be768482dd0489b68c",
    "experiments/write_parameters.py": "09a04f62659d277348e308817ab1db5b1817e6d86acb5c6623780d98f53b2e8a",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Report:
    def __init__(self):
        self.n_ok = self.n_bad = self.n_eol = 0

    def check(self, label: str, path: Path, shown: str, expected: str, lf_expected: str | None = None):
        if not path.exists():
            self.n_bad += 1
            print(f"  MISSING   {shown}  [{label}]")
            return
        got = sha256_file(path)
        if got == expected:
            self.n_ok += 1
            print(f"  ok        {shown}  [{label}]")
        elif lf_expected is not None and sha256_bytes(path.read_bytes().replace(b"\r\n", b"\n")) == lf_expected:
            self.n_eol += 1
            print(f"  ok~       {shown}  [{label}; identical up to line endings]")
        else:
            self.n_bad += 1
            print(f"  MISMATCH  {shown}  [{label}]\n            expected {expected}\n            got      {got}")

    def flag(self, ok: bool, msg: str):
        if ok:
            self.n_ok += 1
            print(f"  ok        {msg}")
        else:
            self.n_bad += 1
            print(f"  FAILED    {msg}")


def main():
    cfg = json.loads((RES / "FROZEN_CONFIG.json").read_text(encoding="utf-8"))
    man = json.loads((RES / "final_manifest.json").read_text(encoding="utf-8"))
    rep = Report()

    print("1. Frozen code (results/FROZEN_CONFIG.json sha256.code, sha256.infrastructure)")
    for rel, h in cfg["sha256"]["code"].items():
        rep.check("frozen code", ROOT / rel, rel, h)
    for rel, h in cfg["sha256"]["infrastructure"].items():
        rep.check(f"infrastructure, recorded as {rel}", ROOT / INFRA_MAP.get(rel, rel), INFRA_MAP.get(rel, rel), h)
    rep.check("frozen configuration, final_manifest.json frozen_config_sha256", RES / "FROZEN_CONFIG.json",
              "results/FROZEN_CONFIG.json", man["frozen_config_sha256"])
    rep.flag(man.get("frozen_code_files_changed_since_freeze") == [],
             "final_manifest.json: frozen_code_files_changed_since_freeze = []")

    print("2. Orchestration of the final run (results/final_manifest.json orchestration_scripts_sha256)")
    for rel, h in man["orchestration_scripts_sha256"].items():
        rep.check("orchestration", ROOT / rel, rel, h)

    print("3. Outputs (final_manifest.json outputs_sha256; FROZEN_CONFIG.json sha256.e3_dev_outputs)")
    for rel, h in man["outputs_sha256"].items():
        rep.check("final output", RES / rel, "results/" + rel, h)
    for rel, h in cfg["sha256"].get("e3_dev_outputs", {}).items():
        rep.check("development E3 output", RES / rel, "results/" + rel, h)

    print("4. Sealed held-out specification and the R12 block")
    rep.check("sealed held-out spec, committed sha256", ROOT / HELDOUT_SPEC, HELDOUT_SPEC, HELDOUT_SHA)
    for rel in ("experiments/final_heldout.py", "experiments/final_aggregate.py"):
        rep.flag(HELDOUT_SHA in (ROOT / rel).read_text(encoding="utf-8"), f"   spec sha256 appears verbatim in {rel}")
    ho = json.loads((RES / "final_heldout.json").read_text(encoding="utf-8"))
    rep.flag(ho.get("spec_sha256") == HELDOUT_SHA, "   results/final_heldout.json spec_sha256 = committed sha256")
    txt = (RES / "ROUNDS.md").read_text(encoding="utf-8")
    i, j = txt.index(R12_BEGIN), txt.index(R12_END) + len(R12_END)
    r12 = sha256_bytes(txt[i:j].encode("utf-8"))
    rec = cfg["integrity"]["r12_prereg_sha256"]
    rep.flag(r12 == rec, f"R12 block of results/ROUNDS.md = FROZEN_CONFIG.json integrity.r12_prereg_sha256 ({rec[:16]}...)")
    rep.flag(rec in (RES / "PROGRESS.md").read_text(encoding="utf-8"), "   R12 sha256 appears verbatim in results/PROGRESS.md")
    base = json.loads((RES / "d1_hashes_baseline.json").read_text(encoding="utf-8"))
    rep.flag(base.get("sha256") == cfg["sha256"]["d1"],
             "results/d1_hashes_baseline.json (D1 at the start of D3) = FROZEN_CONFIG.json sha256.d1")

    print("5. Sibling repositories (checked only if present)")
    d1 = ROOT.parent / "D1_digital_twin"
    if d1.is_dir():
        for rel, h in cfg["sha256"]["d1"].items():
            rep.check("D1 twin", d1 / rel, "../D1_digital_twin/" + rel, h, D1_LF_SHA.get(rel))
        extra = sorted(str(p.relative_to(d1)).replace("\\", "/") for sub in ("src", "experiments")
                       for p in (d1 / sub).glob("*.py"))
        extra = [e for e in extra if e not in cfg["sha256"]["d1"]]
        rep.flag(not extra, f"../D1_digital_twin: no .py file in src/ or experiments/ beyond the 20 recorded {extra or ''}")
    else:
        print("  absent    ../D1_digital_twin (clone ci-dynamic-tensor-twin there to check it)")
    d2 = ROOT.parent / "D2_ot_detector" / "results"
    if d2.is_dir():
        for rel, h in cfg["sha256"]["d2"].items():
            rep.check("D2 calibration", d2 / rel, "../D2_ot_detector/results/" + rel, h)
    else:
        print("  absent    ../D2_ot_detector/results (clone ot-topological-tensor-detector there to check it)")

    extra = f", {rep.n_eol} identical up to line endings" if rep.n_eol else ""
    print(f"\nResult: {rep.n_ok} checks passed{extra}, {rep.n_bad} failed.")
    if rep.n_eol:
        print("Note: line-ending differences do not change the code; D3's own integrity checks (e1_verification.py, "
              "final_aggregate.py) compare exact bytes and would report D1 as changed.")
    sys.exit(0 if rep.n_bad == 0 else 1)


if __name__ == "__main__":
    main()
