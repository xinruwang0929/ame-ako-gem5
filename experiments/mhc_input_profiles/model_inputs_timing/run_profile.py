"""Run a manifest of kernels, retaining trace and raw statistics per input."""
import argparse
import json
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("gem5", type=Path)
parser.add_argument("manifest", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--simulator", choices=("timing", "atomic"), default="timing")
# Opt-in slim mode: run without the per-instruction Exec trace. Default unchanged for other callers.
parser.add_argument("--no-trace", action="store_true",
                    help="omit the Exec debug trace; ROI ticks, stats and correctness checks are unchanged")
args = parser.parse_args()
config = Path(__file__).with_name(f"ame_{args.simulator}.py").resolve()
manifest = args.manifest.resolve()
args.output.mkdir(parents=True, exist_ok=True)
failed = False
for case in json.loads(manifest.read_text(encoding="utf-8")):
    name = case["name"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError(f"Invalid case name: {name}")
    out = (args.output / name).resolve()
    out.mkdir()
    elf = (manifest.parent / case["elf"]).resolve(strict=True)
    roi = case.get("roi", False)
    flags = ["Exec", *case.get("debug_flags", [])]
    trace = not args.no_trace or bool(case.get("debug_flags", []))
    # The trace only records execution; it is not part of the ROI, the inputs or the checks.
    command = [str(args.gem5.resolve(strict=True)), "-d", str(out),
               *(["--debug-flags=" + ",".join(flags), "--debug-file=exec.log"] if trace else []),
               str(config), *(["--roi"] if roi else []), str(elf),
               *case.get("guest_args", [])]
    with (out / "run.log").open("wb") as log:
        status = subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT)
    result = {"simulator_mode": args.simulator, "scope": "kernel" if roi else "whole_program", "command": command,
              "simulator_exit": status.returncode, "correct": None, "trace": trace}
    if status.returncode == 0 and case.get("check"):
        check = case["check"]
        with (out / "check.log").open("wb") as log:
            checked = subprocess.run(check, cwd=out, stdout=log, stderr=subprocess.STDOUT)
        result["correct"] = checked.returncode == 0
    elif status.returncode == 0 and case.get("self_check", False):
        result["correct"] = True
    stats_file = out / "stats.txt"
    trace_file = out / "exec.log"
    run_text = (out / "run.log").read_text(errors="replace")
    match = re.search(r"^PROFILE_TICKS=(\d+)$", run_text, re.MULTILINE)
    if match:
        result["ticks"] = int(match[1])
    if stats_file.exists():
        first_dump = stats_file.read_text().split("End Simulation Statistics", 1)[0]
        (out / "profile_stats.txt").write_text(first_dump.rstrip() + "\n", encoding="utf-8")
    # A trace is required only when this run was asked to produce one.
    trace_ok = (not trace) or (trace_file.is_file() and trace_file.stat().st_size)
    result["complete"] = bool(match and (out / "config.ini").is_file()
                              and stats_file.is_file() and trace_ok)
    (out / "profile.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(name, result["ticks"] if match else "missing ticks", result["correct"])
    failed |= status.returncode != 0 or result["correct"] is False or not result["complete"]
raise SystemExit(int(failed))

