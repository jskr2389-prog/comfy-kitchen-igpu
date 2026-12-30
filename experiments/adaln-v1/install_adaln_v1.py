"""Copy an opt-in startup node; never edit the core model."""
import argparse
from pathlib import Path
import shutil
import sys
p=argparse.ArgumentParser()
p.add_argument("--install",action="store_true")
p.add_argument("--uninstall",action="store_true")
a=p.parse_args()
root=Path.cwd()
package=Path(__file__).resolve().parent
expected=root/"test_packages/gfx1030_adaln_v1"
if package != expected.resolve():
    sys.exit(f"Extract package to {expected} and run from portable root.")
if not (root/"ComfyUI/comfy/ldm/cosmos/predict2.py").is_file():
    sys.exit("Run from ComfyUI portable root.")
src=package/"rdna2_adaln_experiment.py"
dst=root/"ComfyUI/custom_nodes/rdna2_adaln_experiment.py"
if a.install and a.uninstall:
    p.error("choose one action")
if a.install:
    for name in ("gfx1030_adaln_v1.dll","adaln_bridge.py","rdna2_adaln_experiment.py"):
        if not (package/name).is_file():
            sys.exit(f"Missing {name}")
    if dst.exists() and dst.read_bytes()!=src.read_bytes():
        sys.exit(f"Refusing to overwrite different file: {dst}")
    shutil.copy2(src,dst)
    print(f"INSTALLED (disabled by default): {dst}")
elif a.uninstall:
    if dst.exists():
        if dst.read_bytes()!=src.read_bytes():
            sys.exit(f"Refusing to remove different file: {dst}")
        dst.unlink()
    print("UNINSTALLED")
else:
    print("No changes. Use --install or --uninstall.")
