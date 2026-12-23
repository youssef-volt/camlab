"""Runnable without pytest: python3 tests/test_camlab.py"""
import ast
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from camlab import bench, calibrate as cb, detect as dt, pinhole, render as rd

fails = []


def check(name, cond, detail=""):
    if cond:
        print("ok   " + name)
    else:
        print("FAIL " + name + ("" if not detail else "  -> %r" % (detail,)))
        fails.append(name)


K_TRUE = pinhole.camera_matrix(700.0, 700.0, 320.0, 240.0)
D_TRUE = (0.12, -0.04, 0.0008, -0.0006)
BOARD = (9, 6, 0.025)


def one_view(k=3, noise=0.0, supersample=4):
    views = rd.default_views()
    v = views[k]
    nx, ny, square = BOARD
    img = rd.render(K_TRUE, D_TRUE, v["R"], v["t"], nx, ny, square, (640, 480),
                    supersample=supersample)
    if noise:
        img = rd.add_noise(img, noise, seed=k)
    return img, v


# --- the camera model -------------------------------------------------------------------

uv = np.array([[0.1, 0.2], [-0.3, 0.05], [0.0, 0.0], [0.45, -0.4]])
round_trip = pinhole.undistort(pinhole.distort(uv, D_TRUE), D_TRUE)
# every part of this file is run on its own by tests/parts.py, so anything a later block needs has
# to be defined above the first check rather than in the block that happens to come first
import json as _json
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(os.path.join(_root, "results", "calibration.json")) as _fh:
    _rep = _json.load(_fh)
_text = open(os.path.join(_root, "README.md")).read()

import ast
import json
import os
import re
import sys
import numpy as np
from camlab import bench, calibrate as cb, detect as dt, pinhole, render as rd
import json as _json
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
from camlab.__main__ import cmd_calibrate
import warnings
from camlab.__main__ import ONLY_CHOICES as _only_choices
from tools.make_page import SECTIONS as _page_sections
from camlab import __main__ as camlab_main  # noqa: E402  (only the registry is wanted here)
PART = 10
# the rate estimated from the images, instead of handed to the correction
_row_time = 30e-6
_views = rd.default_views(n=8, seed=7)
_pxs, _masks, _, _vidx = bench.observe(bench.TRUE_K, bench.TRUE_DIST, _views, noise=0.005, seed=0,
                                       board=bench.BOARD, include_view_indices=True,
                                       rs_row_time_s=_row_time, rs_omega_rad_s=1.0)
_board_xy = rd.board_corners(bench.BOARD[0], bench.BOARD[1], bench.BOARD[2])[:, :2]
_vc = bench.SIZE[1] / 2.0
_slopes = []
for _k, _px, _m, _v in zip(_vidx, _pxs, _masks, _views):
    _pred, _ = pinhole.project(np.column_stack([_board_xy, np.zeros(len(_board_xy))]),
                               bench.TRUE_K, bench.TRUE_DIST, _v["R"], _v["t"])
    _m = np.asarray(_m, dtype=bool)
    _dx = np.asarray(_px, float)[_m, 0] - _pred[_m, 0]
    _vv = np.asarray(_px, float)[_m, 1]
    _slopes.append((1.0 if _k % 2 == 0 else -1.0) * np.polyfit(_vv - _vc, _dx, 1)[0])
_f = 0.5 * (bench.TRUE_K[0, 0] + bench.TRUE_K[1, 1])
_omega_oracle = float(np.median(_slopes)) / (_f * _row_time)
check("the rate estimator returns 1 rad/s when the residual is taken against the true poses",
      abs(_omega_oracle - 1.0) < 0.1, _omega_oracle)

_est = bench.rs_estimate_sweep(row_times=(30e-6,), seeds=(0,))[0]
check("a free-pose fit absorbs most of the shear, so the estimate is far below the truth",
      _est["omega_estimated"] < 0.5 * _est["omega_true"], _est)
check("and the correction built on it still takes most of the focal error out",
      _est["focal_estimated"] < 0.25 * _est["focal_raw"]
      and _est["focal_true_rate"] <= _est["focal_estimated"], _est)
# the tilt table was quoted from the failure count rather than from the pipeline, and was stale by
# a factor of two at 45 degrees until 20 December. It is held to the code now, row by row.
# the two ends of the table, at the sweep's own settings, so the guard sees the same numbers the
# README does: a guard run at fewer views measures a different quantity and cannot catch a stale row.
for _r in bench.tilt_sweep(tilts_deg=(20, 50)):
    check("the tilt table row at %d deg is what the code produces" % _r["tilt_deg"],
          ("| %d deg | %d of %d | %d of %d | %d | %.3f px |" % (
              _r["tilt_deg"], _r["views_labelled"], _r["views"], _r["corners_detected_median"],
              _r["corners_wanted"], _r["corners_used_median"], _r["corner_median_px"])) in _text,
          _r)

check("the README quotes the estimated-rate table",
      all(line in _text for line in
          bench.rs_estimate_markdown(bench.rs_estimate_sweep()).splitlines() if line.startswith("|")))

print()
if fails:
    print("%d failure(s) in part 10: " % len(fails) + ", ".join(fails))
    sys.exit(1)
print("part 10: all checks passed")
