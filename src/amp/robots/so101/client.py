"""The SO-101 link client: one MuJoCo scene serving the robot server's jobs until it says quit.

    python -m amp.robots.so101 --server http://127.0.0.1:PORT --benchmark --output-dir DIR

It declares the SO-101 (hello, then the robot description), posts its task catalog, and then runs
whatever episodes the server hands out, through the same worker loop CaP-Gym's client uses.
"""

from __future__ import annotations

import argparse
import sys

from amp.link.client import DEFAULT_URL, LinkClient, LinkError
from amp.robots import jobs
from amp.robots.capgym import sandbox
from amp.robots.capgym.client import DEFAULT_POLICY_LABEL, features, run_benchmark, wire_idle

CLIENT = "so101"
ADAPTER_NAME = "so101"
EXIT_NO_MODEL = 2


def _log(message: str, *, err: bool = False) -> None:
    print(f"[amp.robots.so101] {message}", file=sys.stderr if err else sys.stdout, flush=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m amp.robots.so101", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default=DEFAULT_URL)
    p.add_argument("--benchmark", action="store_true",
                   help="benchmark mode (the only one): serve /sim/next jobs until quit")
    p.add_argument("--output-dir", help="benchmark results folder (RoboLab layout)")
    p.add_argument("--episodes-per-task", type=int, default=1)
    p.add_argument("--policy-label", default=DEFAULT_POLICY_LABEL)
    p.add_argument("--max-steps", type=int, default=0,
                   help="steps per episode; 0 = the task's own horizon, else only a shorter one")
    p.add_argument("--seed", type=int, default=0, help="the scene seed episodes are drawn from")
    p.add_argument("--no-render", action="store_true",
                   help="send blank images (for link tests on a machine that cannot render)")
    return p


def main(argv=None) -> int:
    p = parser()
    args = p.parse_args(argv)
    if not args.benchmark or not args.output_dir:
        p.error("give --benchmark and --output-dir")
    sandbox.install()
    from amp.robots.so101.adapter import So101Adapter

    try:
        adapter = So101Adapter(seed=args.seed, render=not args.no_render)
    except FileNotFoundError as exc:
        _log(str(exc), err=True)
        return EXIT_NO_MODEL
    try:
        link = LinkClient(args.server, client=CLIENT, embodiment=adapter.embodiment(),
                          robot=adapter.robot_description(), features=features(adapter))
        wire_idle(link, adapter)
        link.hello()
        stats = run_benchmark(link, adapter, args.output_dir,
                              episodes_per_task=args.episodes_per_task,
                              policy_label=args.policy_label, adapter_name=ADAPTER_NAME,
                              max_steps=args.max_steps or None)
        _log(f"benchmark: {stats.saved} saved, {stats.aborted} aborted, {stats.failed} failed")
    except jobs.WorkerStopped as exc:
        _log(f"stopped: {exc}", err=True)
        return 3
    except KeyboardInterrupt:
        _log("interrupted, episode closed", err=True)
        return 130
    except LinkError as exc:
        _log(str(exc), err=True)
        return 1
    finally:
        adapter.close()
    return 0
