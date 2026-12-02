"""Run the Python scripts headless and fail on any error.

Pick what to run:

    python tests/run_scripts.py --topic mpc            one topic folder
    python tests/run_scripts.py --script rrt_star_live
    python tests/run_scripts.py                        every script

Each script runs in its own process, from its folder, with no window: no figure, diagram,
Meshcat page or pygame window opens. Long scripts (``"long": true`` in tests/scripts.json)
are left out unless ``--long`` is given; ``"ci": false`` ones (a live game, which never ends
on its own) are left out when the ``CI`` environment variable is set.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = json.loads((ROOT / "tests" / "scripts.json").read_text())
# Folders that hold no teaching script
SKIPPED_FOLDERS = ("tests", "courses")
DEFAULT_TIMEOUT = 180


def all_scripts():
    """Every script of the topic folders, by path."""
    return sorted(
        p.relative_to(ROOT).as_posix()
        for p in ROOT.glob("*/*.py")
        if p.parent.name not in SKIPPED_FOLDERS and not p.parent.name.startswith(".")
    )


def run_one(path, timeout):
    """Run one script in a fresh process; return (status, seconds, message)."""
    env = {
        **os.environ,
        "MINILINK_HEADLESS": "1",
        "MPLBACKEND": "Agg",
        "SDL_VIDEODRIVER": "dummy",
    }
    start = time.perf_counter()
    try:
        result = subprocess.run(
            [sys.executable, Path(path).name],
            cwd=(ROOT / path).parent,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return "fail", time.perf_counter() - start, f"took more than {timeout} s"
    if result.returncode != 0:
        return "fail", time.perf_counter() - start, result.stderr.strip()[-600:]
    return "pass", time.perf_counter() - start, ""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--topic", help="a topic folder, e.g. mpc")
    pick.add_argument("--script", help="a script's name, without .py")
    parser.add_argument("--long", action="store_true", help="also run the long scripts")
    parser.add_argument("--jobs", type=int, default=1, help="scripts run at once")
    args = parser.parse_args(argv)

    # The selection
    if args.topic:
        paths = [p for p in all_scripts() if p.startswith(args.topic + "/")]
        if not paths:
            parser.error(f"no script in {args.topic}/")
    elif args.script:
        paths = [p for p in all_scripts() if Path(p).stem == args.script]
        if not paths:
            parser.error(f"no script named {args.script}")
    else:
        paths = all_scripts()

    # Drop the long ones and, on CI, the interactive ones (a single named script always runs)
    in_ci = bool(os.environ.get("CI"))
    selected, skipped = [], []
    for path in paths:
        entry = SETTINGS.get(path, {})
        if not args.script and in_ci and entry.get("ci") is False:
            skipped.append((path, "not run on CI"))
        elif not args.script and entry.get("long") and not args.long:
            skipped.append((path, "long (use --long)"))
        else:
            selected.append((path, entry.get("timeout", DEFAULT_TIMEOUT)))

    # The runs
    with ThreadPoolExecutor(max_workers=max(args.jobs, 1)) as pool:
        futures = [
            (path, pool.submit(run_one, path, timeout)) for path, timeout in selected
        ]
        results = [(path, *future.result()) for path, future in futures]

    # The report
    for path, reason in skipped:
        print(f"skip  {path}  ({reason})")
    for path, status, seconds, message in results:
        print(f"{status}  {path}  {seconds:.0f} s")
        if message:
            print("      " + message.replace("\n", "\n      "))
    failed = [r for r in results if r[1] == "fail"]
    print(
        f"\n{len(results) - len(failed)} passed, {len(failed)} failed, {len(skipped)} skipped"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
