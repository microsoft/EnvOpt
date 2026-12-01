#!/usr/local/bin/python
"""Expose the pinned Codex binary's patch implementation inside the image."""
import os
import sys

if len(sys.argv) > 2:
    raise SystemExit("usage: apply_patch [patch]; otherwise read the patch from stdin")
patch = sys.argv[1] if len(sys.argv) == 2 else sys.stdin.read()
os.execv('/usr/local/bin/codex', ['codex', '--codex-run-as-apply-patch', patch])
