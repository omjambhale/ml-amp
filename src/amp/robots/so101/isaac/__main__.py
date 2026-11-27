"""The SO-101 Isaac link client: RoboLab's BananaInBowl with the SO-101, serving the robot server.

    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=src external/robolab/.venv/bin/python \
        -m amp.robots.so101.isaac --server http://127.0.0.1:PORT --benchmark --output-dir DIR

Like `python -m amp.robots.so101` (the MuJoCo client), with Kit started headless first.
"""

from __future__ import annotations

import argparse
import sys
import traceback

CLIENT = "so101_isaac"
ADAPTER_NAME = "so101_isaac"


def _log(message: str) -> None:
    print(f"[amp.robots.so101.isaac] {message}", flush=True)


def main(argv=None) -> int:
    import cv2  # noqa: F401  before isaaclab, as RoboLab's examples do
    from isaaclab.app import AppLauncher

    from amp.link.client import DEFAULT_URL

    p = argparse.ArgumentParser(prog="python -m amp.robots.so101.isaac", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default=DEFAULT_URL)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--output-dir")
    p.add_argument("--policy-label", default="amp")
    AppLauncher.add_app_launcher_args(p)
    args, _ = p.parse_known_args(argv)
    if not args.benchmark or not args.output_dir:
        p.error("give --benchmark and --output-dir")
    args.headless, args.enable_cameras = True, True
    app = AppLauncher(args).app
    code = 1
    adapter = None
    try:
        from amp.link.client import LinkClient, LinkError
        from amp.robots.capgym.client import features, run_benchmark, wire_idle
        from amp.robots.so101.isaac.adapter import IsaacSo101Adapter

        adapter = IsaacSo101Adapter(device=args.device)
        link = LinkClient(args.server, client=CLIENT, embodiment=adapter.embodiment(),
                          robot=adapter.robot_description(), features=features(adapter))
        wire_idle(link, adapter)
        link.hello()
        _log("ready")
        try:
            stats = run_benchmark(link, adapter, args.output_dir, policy_label=args.policy_label,
                                  adapter_name=ADAPTER_NAME)
            _log(f"benchmark: {stats.saved} saved, {stats.aborted} aborted, {stats.failed} failed")
            code = 0
        except LinkError as exc:
            _log(str(exc))
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    finally:
        if adapter is not None:
            try:
                adapter.close()
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        sys.stdout.flush()
    # Kit 5.0 often hangs or segfaults in app.close() on this headless setup, after the work is
    # done; everything is saved by now, so leave without it.
    import os
    os._exit(code)


if __name__ == "__main__":
    raise SystemExit(main())
