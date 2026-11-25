# -*- coding: utf-8 -*-
"""Build the optional C backend:  python -m hansu.build_c"""
import os, subprocess, sys, shutil

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.path.join(here, "_hs_ac.c")
    out = os.path.join(here, "_hs_ac_c.so" if os.name != "nt" else "_hs_ac_c.dll")
    cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not cc:
        print("no C compiler found; the package stays on the pure-Python backend")
        return 1
    cmd = [cc, "-O3", "-shared", "-fPIC", "-o", out, src, "-lm"]
    print(" ".join(cmd)); subprocess.check_call(cmd)
    from . import _fast
    print("C backend built:", _fast.available())
    return 0

if __name__ == "__main__":
    sys.exit(main())
