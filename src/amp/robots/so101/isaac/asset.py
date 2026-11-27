"""Convert the pinned Menagerie SO-101 MJCF (Apache-2.0) to USD with Isaac Lab's MjcfConverter.

Run in RoboLab's Python (Kit starts headless):
    OMNI_KIT_ACCEPT_EULA=YES PYTHONPATH=src external/robolab/.venv/bin/python \
        -m amp.robots.so101.isaac.asset [--out ~/so101/isaac]

The USD is made on demand and kept out of git, like `make menagerie`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

USD_NAME = "so101.usd"
DEFAULT_OUT = Path.home() / "so101" / "isaac"


def mjcf_path() -> Path:
    from amp.robots.so101 import model as M
    return M.model_path()


def usd_path(out: Path = DEFAULT_OUT) -> Path:
    return Path(out).expanduser() / USD_NAME


def convert(out: Path = DEFAULT_OUT, force: bool = False) -> Path:
    """MJCF -> USD; call with Kit already running. Returns the USD path."""
    from isaacsim.core.utils.extensions import enable_extension
    enable_extension("isaacsim.asset.importer.mjcf")   # Isaac Lab's converter needs it loaded
    from isaaclab.sim.converters import MjcfConverter, MjcfConverterCfg
    out = Path(out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    cfg = MjcfConverterCfg(asset_path=str(mjcf_path()), usd_dir=str(out), usd_file_name=USD_NAME,
                           fix_base=True, import_sites=True, self_collision=False,
                           make_instanceable=False, force_usd_conversion=force)
    usd = Path(MjcfConverter(cfg).usd_path)
    if not usd.is_file():
        raise RuntimeError(f"MjcfConverter wrote no {usd} (see Kit's log above)")
    return usd


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True).app
    code = 0
    try:
        print(f"usd: {convert(args.out, args.force)}", flush=True)
    except Exception as exc:  # report, then close Kit, which would otherwise hang
        print(f"conversion failed: {exc}", flush=True)
        code = 1
    app.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
