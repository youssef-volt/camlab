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
PART = 3
# the board the fit is given has to be the board that was rendered
_big = bench.one(noise=0.005, n_views=8, seed=0, board=(12, 9, 0.025))
check("a board with more corners reaches the calibration instead of crashing",
      "ok" in _big, sorted(_big))
_own = bench.one(noise=0.0, n_views=6, seed=0, board=(6, 5, 0.025))
check("a smaller board fits cleanly when its own coordinates are used",
      _own.get("ok") is True and _own["focal_err_px"] < 5.0, _own.get("focal_err_px"))

# the labelling says which gate stopped it, and the README quotes that table
_stages = []
_views = rd.tilt_views(tilt_deg=20, n=2, seed=7)
for _k, _v in enumerate(_views):
    _img = rd.render(bench.TRUE_K, bench.TRUE_DIST, _v["R"], _v["t"], bench.BOARD[0], bench.BOARD[1],
                     bench.BOARD[2], bench.SIZE, supersample=2)
    _g, _m, _info = dt.lattice(dt.find_corners(_img), bench.BOARD[0], bench.BOARD[1], diag=True)
    _stages.append(_info)
check("the labelling reports the stage it reached",
      all(i["stage"] in ("ok", "transposed") for i in _stages)
      and all(i["detected"] >= 54 and i["cells"] == 54 for i in _stages), _stages)

_fail = bench.tilt_failures(tilts_deg=(50,))[0]
check("the 50 degree views are lost inside the growth step, not at the seed",
      _fail["views"] == 16 and _fail["labelled"] == 4 and _fail["growth_short"] == 6
      and _fail["too_few_detections"] == 1 and _fail["no_affine_seed"] == 0
      and _fail["assign_rejected"] == 5, _fail)
check("the assignment's two refusals are counted apart",
      _fail["assign_short"] + _fail["assign_residual"] == _fail["assign_rejected"]
      and _fail["assign_residual"] == 4 and _fail["assign_short"] == 1, _fail)
_fail45 = bench.tilt_failures(tilts_deg=(45,))[0]
check("at 45 degrees the assignment is refused on its residual, not on missing corners",
      _fail45["assign_rejected"] == 9 and _fail45["assign_residual"] == 7
      and _fail45["assign_short"] == 2, _fail45)
check("the tilt failure table adds up",
      _fail["growth_short"] + _fail["too_few_detections"] + _fail["no_affine_seed"]
      + _fail["assign_rejected"] == _fail["views"] - _fail["labelled"], _fail)
_quoted = "| 50 deg | %d | %d | %d | %d | %d | %d | %d | %d |" % (
    _fail["views"], _fail["labelled"], _fail["transposed"], _fail["growth_short"],
    _fail["too_few_detections"], _fail["no_affine_seed"], _fail["assign_short"],
    _fail["assign_residual"])
check("the README quotes the tilt failure table",
      _quoted in " ".join(open(os.path.join(os.path.dirname(os.path.dirname(
          os.path.abspath(__file__))), "README.md")).read().split()), _quoted)


print()
if fails:
    print("%d failure(s) in part 3: " % len(fails) + ", ".join(fails))
    sys.exit(1)
print("part 3: all checks passed")
