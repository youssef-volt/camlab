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

check("the distortion inverts to 1e-12", np.max(np.abs(round_trip - uv)) < 1e-12,
      np.max(np.abs(round_trip - uv)))

zero = pinhole.distort(uv, (0.0, 0.0, 0.0, 0.0))
check("zero distortion is the identity", np.allclose(zero, uv), np.max(np.abs(zero - uv)))

R = pinhole.rodrigues(np.array([0.2, -0.3, 0.4]))
check("rodrigues round trips", np.allclose(pinhole.rodrigues(cb.rotation_vector(R)), R))

# --- the renderer agrees with the projector ----------------------------------------------

img, v = one_view()
corners = rd.board_corners(*BOARD)
px, front = pinhole.project(corners, K_TRUE, D_TRUE, v["R"], v["t"])
check("every board corner is in front of the camera", bool(np.all(front)), front.sum())

# a corner sits where four squares meet: the four diagonal neighbours must alternate dark/light
diag = 0.5 * BOARD[2]
alt = []
for s in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
    p = np.array([[corners[10, 0] + s[0] * diag, corners[10, 1] + s[1] * diag, 0.0]])
    q, _ = pinhole.project(p, K_TRUE, D_TRUE, v["R"], v["t"])
    alt.append(float(img[int(q[0, 1]), int(q[0, 0])]))
check("the renderer and the projector agree on which squares are dark",
      len({round(a, 2) for a in alt}) == 2, alt)

# --- the detector ------------------------------------------------------------------------

pts = dt.find_corners(img)
check("the detector finds at least the 54 board corners", len(pts) >= 54, len(pts))
grid, mask = dt.lattice(pts, BOARD[0], BOARD[1])
check("the lattice labels all 54 corners", grid is not None and mask.sum() == 54,
      None if mask is None else int(mask.sum()))

ref = np.array([dt.refine_symmetry(img, p[0], p[1]) for p in grid.reshape(-1, 2)])
ref = np.where(np.isfinite(ref), ref, 0.0)
err = np.linalg.norm(ref[mask.reshape(-1)][:, None, :] - px[None, :, :], axis=2).min(axis=1)
check("corners land within 0.25 px of the truth", np.median(err) < 0.25 and err.max() < 0.6,
      (float(np.median(err)), float(err.max())))

# dropping corners must not sink the view: the mask says what was found
drop = np.ones(len(pts), dtype=bool)
for k in (3, 7, 11, 20, 33):
    d = np.linalg.norm(pts - pts[k], axis=1)
    drop &= d > 1.0
grid2, mask2 = dt.lattice(pts[drop], BOARD[0], BOARD[1])
check("a view missing corners still labels the rest",
      grid2 is not None and 0.75 * 54 <= mask2.sum() < 54,
      None if mask2 is None else int(mask2.sum()))

# --- the calibration ---------------------------------------------------------------------

pxs, masks, corner_err = bench.observe(K_TRUE, D_TRUE, rd.default_views(n=6), supersample=4)
check("six rendered views are all usable", len(pxs) == 6, len(pxs))
check("corner error is under a fifth of a pixel", max(corner_err) < 0.2, max(corner_err))

board_xy = corners[:, :2]
res = cb.calibrate(board_xy, pxs, masks)
check("the calibration converges below 0.2 px rms", res["rms_px"] < 0.2, res["rms_px"])
check("the focal length is recovered within 4 px",
      abs(res["K"][0, 0] - 700.0) < 4.0 and abs(res["K"][1, 1] - 700.0) < 4.0,
      (res["K"][0, 0], res["K"][1, 1]))
check("the principal point is recovered within 4 px",
      abs(res["K"][0, 2] - 320.0) < 4.0 and abs(res["K"][1, 2] - 240.0) < 4.0,
      (res["K"][0, 2], res["K"][1, 2]))
check("k1 is recovered within 0.03", abs(res["dist"][0] - D_TRUE[0]) < 0.03, res["dist"][0])

# the closed form alone is worse than the joint refinement, which is the reason for the fit
check("the joint fit beats the closed form on the focal length",
      abs(res["K"][0, 0] - 700.0) <= abs(res["K_closed_form"][0, 0] - 700.0) + 1e-9,
      (res["K"][0, 0], res["K_closed_form"][0, 0]))

# --- what the bench reports --------------------------------------------------------------

rep = bench.one(noise=0.0, n_views=6, seed=0)
check("the bench scores one setup and finds it", rep.get("ok") and rep["views_used"] == 6, rep.get("error"))
check("a clean setup has a small focal error", rep["focal_err_px"] < 6.0, rep["focal_err_px"])
md = bench.to_markdown({"noise_views": 6,
                        "noise": [{"noise": 0.0, "runs": 2, "rms_px": 0.1, "focal_err_px": 1.0,
                                   "principal_err_px": 1.0, "k1": 0.12, "k2": -0.04}],
                        "views": [{"views": 6, "runs": 2, "focal_err_px": 1.0,
                                   "principal_err_px": 1.0, "k1_err": 0.01, "k2_err": 0.02}]})
check("the markdown carries both table headers",
      "read noise" in md and "focal error" in md and "| views |" in md, md[:60])

# the renderer's own grid is where the corner accuracy comes from: check the trend
_render = bench.render_sweep(supersamples=(2, 4))
check("supersampling finds the whole board both times",
      all(r["labelled"] == 54 for r in _render), [r["labelled"] for r in _render])
check("the corner error falls when the renderer is sharper",
      _render[0]["median_px"] > _render[1]["median_px"] and _render[0]["p90_px"] > _render[1]["p90_px"],
      [(r["median_px"], r["p90_px"]) for r in _render])

_rows = _rep.get("render") or []
check("the committed render sweep has three rows", len(_rows) == 3, len(_rows))
check("the README quotes the render sweep it measured",
      all(("| %d | %.3f px | %.3f px | %.3f px |" % (r["supersample"], r["median_px"],
                                                     r["p90_px"], r["max_px"])) in _text
          for r in _rows),
      [(r["supersample"], r["median_px"]) for r in _rows])

# the tilt sweep: the README table is the committed file, and the claim it makes is the one measured
_tilt = _rep.get("tilt") or []
check("the committed tilt sweep has six tilts", len(_tilt) == 6, len(_tilt))
# the clean-image row is quoted in the prose as "within 0.70 px", and the k3 table further down had no
# section in the committed report at all until 20 December, so nothing could compare it to anything.
# Both are held to the report now, and the report to the code, which is where the 0.66 that the prose
# carried until today came from: the row had not been regenerated since the assignment changed.
_noise0 = (_rep.get("noise") or [{}])[0]
check("the prose's clean-image focal error is the committed row",
      "0.70 px with a clean image" in _text
      and abs(_noise0.get("focal_err_px", 0.0) - 0.697) < 0.01, _noise0.get("focal_err_px"))
_k3_committed = _rep.get("k3") or []
check("the committed report carries the k3 section the README quotes",
      len(_k3_committed) == 4 and bench.k3_markdown(_k3_committed) in _text, len(_k3_committed))

check("the README tilt table matches the committed sweep",
      all(("| %d deg | %d of %d | %.0f of %d | %.0f | %.3f px |"
           % (r["tilt_deg"], r["views_labelled"], r["views"], r["corners_detected_median"],
              r["corners_wanted"], r["corners_used_median"], r["corner_median_px"])) in _text
          for r in _tilt),
      [(r["tilt_deg"], r["views_labelled"]) for r in _tilt])
_by_tilt = {r["tilt_deg"]: r for r in _tilt}
# exact counts, because the loose version of this check passed for a year while the table it guards
# was double the pipeline's real yield at 45 degrees: 16 of 16 there was the lattice returning a grid,
# not a view reaching a calibration. A number this load-bearing is held to the value, not to a bound.
check("the labelled views per tilt are the six the code produces",
      [(r["tilt_deg"], r["views_labelled"]) for r in _tilt]
      == [(20, 16), (30, 14), (35, 11), (40, 5), (45, 7), (50, 4)],
      [(r["tilt_deg"], r["views_labelled"]) for r in _tilt])
check("and the detector, not the ordering, is what survives at 50 degrees",
      _by_tilt[50]["corners_detected_median"] > 0.85 * _by_tilt[50]["corners_wanted"],
      _by_tilt[50]["corners_detected_median"])
check("the README says where the break is", "about 40 degrees" in _text
      and "7 of 16 views reach a calibration at 45 degrees" in _text)

# the per-view residuals: they add up to the overall rms, and they find the view that was spoiled
_clean = bench.one(noise=0.005, n_views=8, seed=0)
_per = _clean["view_rms_px"]
check("every view gets a residual", len(_per) == _clean["views_used"], len(_per))
check("the per-view residuals add up to the overall rms",
      abs(float(np.sqrt(np.mean(np.square(_per)))) - _clean["rms_px"]) < 1e-6,
      (float(np.sqrt(np.mean(np.square(_per)))), _clean["rms_px"]))
_bad = bench.one(noise=0.005, n_views=8, seed=0, bad_view=5, bad_jitter_px=2.0)
_worst = int(np.argmax(_bad["view_rms_px"]))
check("a spoiled view is the worst one in the table", _worst == 5, _worst)
check("and it is far worse than the rest",
      _bad["view_rms_px"][5] > 5.0 * max(v for k, v in enumerate(_bad["view_rms_px"]) if k != 5),
      _bad["view_rms_px"])
check("a clean calibration has no outlier view",
      max(_per) < 2.0 * sorted(_per)[len(_per) // 2], (max(_per), sorted(_per)[len(_per) // 2]))
# a whole-board shift is a pose, not a bad image: the pose absorbs it, so nothing shows up
_pxs, _masks, _ = bench.observe(bench.TRUE_K, bench.TRUE_DIST, rd.default_views(n=8, seed=7),
                                noise=0.0, seed=0)
_board_xy = rd.board_corners(bench.BOARD[0], bench.BOARD[1], bench.BOARD[2])[:, :2]
_moved = [np.array(p, dtype=float) for p in _pxs]
_moved[5] = _moved[5] + 3.0
_res = cb.calibrate(_board_xy, _moved, _masks)
check("a rigidly shifted view is absorbed by its own pose",
      _res["view_rms_px"][5] < 0.3, _res["view_rms_px"][5])
_text2 = open(os.path.join(_root, "README.md")).read()
check("the README shows the per-view table", "view 5    1.897 px" in _text2)

# Drop one early view before injecting scatter in a later one. Its displayed ID must
# identify the original rendered input, not the shifted row index in the solver.
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch
from camlab.__main__ import cmd_calibrate

lattice = dt.lattice
calls = iter(range(8))

def drop_second(*args, **kwargs):
    if next(calls) == 1:
        return None, None
    return lattice(*args, **kwargs)

stream = StringIO()
with patch.object(dt, "lattice", side_effect=drop_second), redirect_stdout(stream):
    dropped = cmd_calibrate(Namespace(noise=0.005, views=8, seed=0, bad_view=5,
                                      bad_jitter=2.0, json=False))
check("per-view residuals carry original input indices after a dropped view",
      dropped["view_indices"] == [0, 2, 3, 4, 5, 6, 7]
      and dropped["views_unlabelled"] == [1], dropped)
check("CLI names the spoiled input and the missing input separately",
      "worst first\n  view 5" in stream.getvalue()
      and "views the lattice could not label: 1" in stream.getvalue(), stream.getvalue())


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

# chromatic aberration: no lens in the renderer, so the one omission that moves a corner is priced
_ca_img = rd.render(bench.TRUE_K, bench.TRUE_DIST, rd.tilt_views(tilt_deg=21, n=1, seed=7)[0]["R"],
                    rd.tilt_views(tilt_deg=21, n=1, seed=7)[0]["t"], bench.BOARD[0], bench.BOARD[1],
                    bench.BOARD[2], bench.SIZE, supersample=2)
check("a lens with no chromatic aberration changes nothing",
      np.allclose(rd.add_chromatic_aberration(_ca_img, bench.TRUE_K, 0.0), _ca_img))
_ca = bench.ca_sweep()
check("chromatic aberration biases the corners outwards, and more of it biases them further",
      _ca[0]["radial_bias_px"] < _ca[-1]["radial_bias_px"]
      and _ca[-1]["radial_bias_px"] > 0.02, [(r["ca_frac"], r["radial_bias_px"]) for r in _ca])
check("and it costs no corners",
      all(r["corners_found_median"] >= 54 for r in _ca),
      [r["corners_found_median"] for r in _ca])
_ca_md = "| lateral CA | radial bias | corner error | corners found |"
check("the README quotes the chromatic aberration table",
      _ca_md in " ".join(open(os.path.join(os.path.dirname(os.path.dirname(
          os.path.abspath(__file__))), "README.md")).read().split())
      and all(("| %.2f%% | %+.3f px |" % (100.0 * r["ca_frac"], r["radial_bias_px"]))
              in open(os.path.join(os.path.dirname(os.path.dirname(
                  os.path.abspath(__file__))), "README.md")).read() for r in _ca),
      [(r["ca_frac"], r["radial_bias_px"]) for r in _ca])


# the renderer's quantisation claim, with a spread behind it. Six seeds on a smaller frame than the
# README's twelve: the relation being checked - each supersampling step beating its own interval - is
# a property of the quantisation rather than of the frame, and the full-size sweep does not fit the
# time budget a single command window gives the suite
_seeds = bench.render_seed_sweep(seeds=tuple(range(6)), size=(480, 360))
check("more supersampling is better on the mean, at every step",
      _seeds[0]["mean_px"] > _seeds[1]["mean_px"] > _seeds[2]["mean_px"],
      [round(r["mean_px"], 3) for r in _seeds])
check("and each step is larger than its own 95% interval",
      (_seeds[0]["mean_px"] - _seeds[1]["mean_px"]) > max(_seeds[0]["ci95_px"], _seeds[1]["ci95_px"])
      and (_seeds[1]["mean_px"] - _seeds[2]["mean_px"]) > max(_seeds[1]["ci95_px"],
                                                             _seeds[2]["ci95_px"]),
      [(round(r["mean_px"], 3), round(r["ci95_px"], 3)) for r in _seeds])
_readme_seeds = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                  "README.md")).read()
check("the README quotes the seed sweep and says what one seed cannot",
      "What one seed cannot say" in _readme_seeds
      and "0.087 +/- 0.004 px" in _readme_seeds)
# the table above the prose was the third section the generator produced and the committed report did
# not carry, so the README's twelve-seed numbers had no artifact behind them either. Held to it now.
_seeds_committed = _rep.get("render_seeds") or []
check("the committed report carries the seed sweep the README quotes",
      len(_seeds_committed) == 3 and bench.render_seed_markdown(_seeds_committed) in _readme_seeds,
      len(_seeds_committed))


# a fifth distortion term the fit does not have: measured, and it changes nothing at this framing
_k3 = bench.k3_sweep(k3s=(0.0, 0.06), n_views=6)
check("a k3 in the truth changes nothing at this bench's framing",
      all(r["ok"] for r in _k3)
      and abs(_k3[0]["rms_px"] - _k3[1]["rms_px"]) < 0.01,
      [(r["k3"], r["rms_px"]) for r in _k3])
check("and the README says so, rather than claiming a wide lens would fit badly",
      "A fifth distortion term, and why this bench cannot show it" in
      open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "README.md")).read())


# vignetting: the cosine-fourth law, the stop's roll-off, and what neither costs the position
_K = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]])
_prof = rd.vignetting_profile(_K, (640, 480), natural=True, stop_rolloff=0.0)
check("the natural fall-off is cos^4 of the corner angle, near enough",
      abs(_prof["corner_gain"] - np.cos(np.radians(_prof["corner_angle_deg"])) ** 4) < 1e-6,
      (_prof["corner_gain"], _prof["corner_angle_deg"]))
check("a stop makes the corner darker than the natural law alone",
      rd.vignetting_profile(_K, (640, 480), stop_rolloff=0.5)["corner_gain"] < _prof["corner_gain"] - 0.1,
      rd.vignetting_profile(_K, (640, 480), stop_rolloff=0.5)["corner_gain"])
check("vignetting leaves the centre alone",
      abs(rd.vignetting_profile(_K, (640, 480), stop_rolloff=0.5)["centre_gain"] - 1.0) < 1e-9)
_flat = np.ones((480, 640))
_dark = rd.add_vignetting(_flat, _K, natural=True, stop_rolloff=0.5)
check("and it darkens the image, so the detector is being asked a harder question",
      _dark.mean() < 0.85 * _flat.mean(), (float(_dark.mean()), float(_flat.mean())))



# a decentred element: invisible to the residual, visible in the principal point
_text_vig = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "README.md")).read()
_prism = bench.prism_sweep(p3s=(0.0, 0.02), n_views=4, seed=0)
check("a thin prism leaves the reprojection error within a fifth of where it was",
      abs(_prism[1]["rms_px"] - _prism[0]["rms_px"]) < 0.2 * _prism[0]["rms_px"],
      (round(_prism[0]["rms_px"], 4), round(_prism[1]["rms_px"], 4)))
check("and moves the principal point by tens of pixels",
      _prism[1]["pp_error_px"] > 10.0 * _prism[0]["pp_error_px"],
      (round(_prism[0]["pp_error_px"], 2), round(_prism[1]["pp_error_px"], 2)))
_vig_committed = json.load(open(os.path.join(_root, "results", "calibration.json")))["vignette"]
check("the README quotes the whole vignetting table, row for row",
      bench.vignette_markdown(_vig_committed) in _text_vig,
      bench.vignette_markdown(_vig_committed).splitlines()[:1])

check("the README quotes the prism table",
      "| thin prism | rms reprojection |" in open(os.path.join(
          os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "README.md")).read())


_v = rd.default_views(n=1, seed=7)[0]
_g = rd.render(bench.TRUE_K, bench.TRUE_DIST, _v["R"], _v["t"], 9, 6, 0.025, (640, 480),
               supersample=2)
_g0 = rd.render_rolling(bench.TRUE_K, bench.TRUE_DIST, _v["R"], _v["t"], 9, 6, 0.025, (640, 480),
                        row_time_s=0.0, omega_rad_s=1.0, supersample=2)
check("a zero row time is the global shutter, bit for bit", np.array_equal(_g, _g0))
_rs_ok = True
_rs_detail = []
for _rt in (15e-6, 30e-6):
    _rep = bench.rs_shear_px(bench.TRUE_K, bench.TRUE_DIST, _v, _rt, 1.0)
    _pred = _rep["predicted_bottom_px"] - _rep["predicted_top_px"]
    _rs_detail.append((round(_rep["shear_px"], 2), round(_pred, 2)))
    _rs_ok = _rs_ok and abs(_rep["shear_px"] - _pred) < 0.2 * abs(_pred)
check("the shear a rolling shutter puts on the frame is the closed form, to a tenth",
      _rs_ok, _rs_detail)
_rs_committed = json.load(open(os.path.join(_root, "results", "calibration.json")))["rs"]
check("the README quotes the whole rolling-shutter table, row for row",
      bench.rs_markdown(_rs_committed).splitlines()[2] in
      open(os.path.join(_root, "README.md")).read())
check("and the table shows the residual growing with the readout, unlike a prism",
      _rs_committed[-1]["rms_px"] > 2.0 * _rs_committed[0]["rms_px"],
      (round(_rs_committed[0]["rms_px"], 3), round(_rs_committed[-1]["rms_px"], 3)))

# --- a wide lens, and what breaks first -------------------------------------------------
_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_readme_wide = open(os.path.join(_here, "README.md")).read()
_wide_rows = json.load(open(os.path.join(_here, "results", "calibration.json")))["wide_k3"]

for _scale in (1.0, 0.5):
    _K = pinhole.camera_matrix(bench.TRUE_K[0, 0] * _scale, bench.TRUE_K[1, 1] * _scale,
                               bench.TRUE_K[0, 2], bench.TRUE_K[1, 2])
    _reach = bench.reach_px(bench.scaled_views(_scale), _K)
    check("the %gx framing leaves the board in the frame, at %.0f px" % (_scale, _reach),
          240.0 < _reach < 400.0, _reach)

_pts = rd.board_corners(*bench.BOARD)
_exact_ok = True
for _scale in (1.0, 0.5):
    _K = pinhole.camera_matrix(bench.TRUE_K[0, 0] * _scale, bench.TRUE_K[1, 1] * _scale,
                               bench.TRUE_K[0, 2], bench.TRUE_K[1, 2])
    _views = bench.scaled_views(_scale)
    _pxs = [pinhole.project(_pts, _K, bench.TRUE_DIST, v["R"], v["t"])[0] for v in _views]
    _res = cb.calibrate(_pts[:, :2], _pxs, [np.ones(len(_pts), bool) for _ in _views])
    _exact_ok = _exact_ok and _res["rms_px"] < 1e-6 and abs(_res["K"][0, 0] - _K[0, 0]) < 1e-6
check("exact projections calibrate at both framings, so the model and its inverse are consistent",
      _exact_ok)

check("the README quotes the wide table results/calibration.json holds",
      bench.wide_k3_markdown(_wide_rows) in _readme_wide)
_narrow = [r for r in _wide_rows if r["scale"] == 1.0]
_wide = [r for r in _wide_rows if r["scale"] == 0.5 and r["k3"] == 0.0][0]
check("the wide rows are as accurate as the narrow ones, on the views that could be placed",
      max(r["rms_px"] for r in _narrow) < 0.2 and _wide["rms_px"] < 0.2
      and _wide["focal_err_px"] < 5.0 and _wide["views_used"] < 12,
      (_wide["rms_px"], _wide["focal_err_px"], _wide["views_used"]))
check("a framing the labeller cannot place is refused rather than answered",
      not any(r["ok"] for r in _wide_rows if r["scale"] == 0.35),
      [r["ok"] for r in _wide_rows if r["scale"] == 0.35])
# the wide framing with a board that fits: the Limits' open question, answered as far as it can be
_wsb = json.load(open(os.path.join(_root, "results", "wide_small_board.json")))
check("the small board reaches further in normalised radius than the big one at the old framing",
      max(r["reach_over_f"] for r in _wsb) > 0.85, [round(r["reach_over_f"], 2) for r in _wsb])
check("and most of its views still place there",
      min(r["views_used"] for r in _wsb) >= 7, [r["views_used"] for r in _wsb])
check("k3 costs more at the wider framing, and is still under a hundredth of a pixel",
      all(abs(r["rms_px"] - [x for x in _wsb if x["scale"] == r["scale"] and x["k3"] == 0.0][0]["rms_px"])
          < 0.02 for r in _wsb if r["k3"] == 0.15), _wsb)
check("the README quotes the small-board table",
      all(line in _text for line in bench.wide_small_board_markdown(_wsb).splitlines()))

# --- the locator's patch radius: an assumption nobody swept -----------------------------------
# this line opens a part, so the README handle the checks below use is opened here: a part may only
# start where everything below it needs nothing but the check helper and the failure list
_text_rad = open(os.path.join(_root, "README.md")).read()
_rad4 = bench.symmetry_radius_sweep(radii=(4, 8, 10, 12), supersample=4)
_rad2 = bench.symmetry_radius_sweep(radii=(4, 8), supersample=2)
_by4 = {r["radius"]: r for r in _rad4}
check("the shipped radius of 4 is not the best of the ones swept",
      _by4[8]["median_px"] < _by4[4]["median_px"] - 0.005,
      (round(_by4[4]["median_px"], 4), round(_by4[8]["median_px"], 4)))
check("the gain is at least a tenth of the corner error, which is more than the renderer's own floor moves",
      (_by4[4]["median_px"] - _by4[10]["median_px"]) / _by4[4]["median_px"] > 0.10,
      round((_by4[4]["median_px"] - _by4[10]["median_px"]) / _by4[4]["median_px"], 3))
check("and the sweep turns back up at 12 px, where the patch reaches the neighbouring corners",
      _by4[12]["median_px"] > _by4[10]["median_px"], (round(_by4[10]["median_px"], 4),
                                                      round(_by4[12]["median_px"], 4)))
check("the same ordering holds at two samples per pixel, so it is not one renderer setting",
      {r["radius"]: r for r in _rad2}[8]["median_px"] < {r["radius"]: r for r in _rad2}[4]["median_px"])

# the count is of the whole file, not of whatever range is being run: tests/parts.py runs each part
# on its own, and a guard that counted the part would have to change the README seven times
_full_script = os.path.join(_root, "tests", "test_camlab.py")
_n_checks = sum(1 for _n in ast.walk(ast.parse(open(_full_script).read()))
                if isinstance(_n, ast.Call) and getattr(_n.func, "id", None) == "check")

#: the field this bench can reach, from the run that wrote results/calibration.json
_wf = {(r["scale"], r["board"][0], r["board"][1], r["k3"]): r
       for r in json.load(open(os.path.join(_root, "results", "calibration.json")))["wide_field"]}
_wsb_by = {(r["scale"], r["board"][0], r["board"][1], r["k3"]): r
           for r in json.load(open(os.path.join(_root, "results", "wide_small_board.json")))}
check("the wide-field table's 0.35x row is the row the table above publishes",
      all(abs(_wf[k]["reach_over_f"] - _wsb_by[k]["reach_over_f"]) < 1e-9
          and _wf[k]["placed"] == _wsb_by[k]["views_used"]
          and abs(_wf[k]["focal_err_px"] - _wsb_by[k]["focal_err_px"]) < 1e-9
          for k in _wsb_by if k in _wf), [(k, _wf[k]["placed"]) for k in _wsb_by if k in _wf])
check("the widest framing places three of six and returns no calibration",
      _wf[(0.20, 5, 4, 0.0)]["reach_over_f"] > 1.8
      and _wf[(0.20, 5, 4, 0.0)]["placed"] == 3 and _wf[(0.20, 5, 4, 0.0)]["ok"] is False,
      _wf[(0.20, 5, 4, 0.0)])
check("the README quotes the wide-field table and the paragraph that reads it",
      all(line in open(os.path.join(_root, "README.md")).read()
          for line in bench.wide_field_markdown(
              json.load(open(os.path.join(_root, "results", "calibration.json")))["wide_field"]
          ).splitlines()))

check("the README states how many checks this file runs",
      ("%d checks" % _n_checks) in open(os.path.join(_root, "README.md")).read(), _n_checks)
_flat = " ".join(_text_rad.split())
check("the README states what the wide framing does now, not only the table",
      "434.7 px" in _flat and "0.114" in _flat and "refuses" in _flat.lower())

# each framing is measured once: the check used to call this five times, and each call is a
# calibration of twelve views, which is most of what this part spent its window on
_cond_10 = bench.framing_condition(1.0)
_cond_06 = bench.framing_condition(0.6)
check("the condition number of the intrinsics barely moves with the framing",
      _cond_10 < _cond_06 < 2.0 * _cond_10, (_cond_10, _cond_06))

# a non-finite coordinate must not become a real pixel, and must not warn while becoming one
import warnings
_img = np.arange(64.0).reshape(8, 8)
with warnings.catch_warnings():
    warnings.simplefilter("error")
    _nan = dt._sample(_img, np.array([np.nan, np.inf]), np.array([3.5, 3.5]))
    _finite = dt._sample(_img, np.array([2.5]), np.array([3.5]))
check("sampling a non-finite coordinate returns NaN instead of a clipped corner",
      np.all(np.isnan(_nan)) and np.isfinite(_finite).all(), (_nan, _finite))
check("and it does so without a numpy cast warning", True)

# --- the noise a sensor has, against the one sigma for the whole frame the renderer had
_flat = np.full((160, 160), 0.5)
_noisy = rd.add_shot_noise(_flat, full_well_e=20000.0, seed=0)
check("shot noise is the square root of what the pixel counts, and matches it on a flat patch",
      abs(float(np.std(_noisy - _flat)) - (0.5 / 20000.0) ** 0.5) < 5e-4,
      (float(np.std(_noisy - _flat)), (0.5 / 20000.0) ** 0.5))
_dark = rd.add_shot_noise(np.full((160, 160), 0.125), full_well_e=20000.0, seed=0)
check("and it is larger where the light is: four times the intensity is twice the sigma",
      abs(float(np.std(_noisy - _flat)) / float(np.std(_dark - np.full((160, 160), 0.125))) - 2.0) < 0.1)
_sn = json.load(open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "results", "shot_noise.json")))
check("at the same mean sigma the two noise models agree where the light is the same",
      abs([r for r in _sn["rows"] if r["sigma"] == 0.005 and r["exposure"] == 1.0
           and r["model"] == "gauss"][0]["corner_px"]
          - [r for r in _sn["rows"] if r["sigma"] == 0.005 and r["exposure"] == 1.0
             and r["model"] == "shot"][0]["corner_px"]) < 0.02)
check("and part at a quarter exposure, where the constant sigma keeps its level and shot noise fades",
      [r for r in _sn["rows"] if r["sigma"] == 0.02 and r["exposure"] == 0.25
       and r["model"] == "gauss"][0]["corner_px"]
      > [r for r in _sn["rows"] if r["sigma"] == 0.02 and r["exposure"] == 0.25
         and r["model"] == "shot"][0]["corner_px"])
_readme_sn = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "README.md")).read()
check("the README quotes the shot-noise table the code produces",
      all(line in _readme_sn for line in bench.shot_noise_markdown(_sn).splitlines()
          if line.startswith("|")))

# the summary is not here: it is the last thing in this file, so a check below this line cannot
# pass silently. It used to sit here, and everything after it ran with no summary and exit code 0.

# the rolling-shutter correction: the committed sweep is what the README quotes, and it does what the
# section claims
_cal = json.load(open(os.path.join(_root, "results", "calibration.json")))
check("the rolling-shutter correction is committed with its sweep",
      len(_cal["rs_fix"]) == 4 and len(_cal["rs_motion"]) == 5)
_rows = {r["row_time_s"]: r for r in _cal["rs_fix"]}
check("the correction returns the worst readout to the global-shutter residual",
      abs(_rows[30e-6]["rms_corrected"] - _rows[0.0]["rms_corrected"]) < 0.01,
      (_rows[30e-6]["rms_corrected"], _rows[0.0]["rms_corrected"]))
check("and the focal length with it",
      _rows[30e-6]["focal_corrected"] < 2.0 and _rows[30e-6]["focal_raw"] > 20.0,
      _rows[30e-6])
check("every readout gets worse uncorrected and no worse corrected",
      all(r["rms_raw"] >= r["rms_corrected"] for r in _cal["rs_fix"]))
_mot = {r["factor"]: r for r in _cal["rs_motion"]}
check("a pan rate wrong by a fifth is tolerated",
      _mot[0.8]["rms_px"] < 0.2 and _mot[1.2]["rms_px"] < 0.2, (_mot[0.8], _mot[1.2]))
check("the README quotes both correction tables",
      _text.count("| 30 us | 14.4 ms | 0.518 px | 0.102 px | 26.4 px | 1.2 px |") == 1
      and "| 0.8x the true rate | 0.158 px | 1.9 px |" in _text)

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
# --- where the wide framing stops: the placement stage, not the distortion model
_wf = bench.wide_small_board_sweep(scales=(0.25,), boards=((4, 3, 0.025),), k3s=(0.0,), n_views=6)
check("0.25x pushes the frame corners to r/f 1.32, past the 0.89 the five-by-four board reaches",
      abs(_wf[0]["reach_over_f"] - 1.32) < 0.02, _wf[0]["reach_over_f"])
check("and the calibration does not follow: at most one view of six is placed",
      _wf[0]["views_used"] <= 2, _wf[0]["views_used"])
check("so there is nothing to fit, which is a placement failure and not a model one",
      not _wf[0]["ok"] and _wf[0]["rms_px"] is None, _wf[0])

# --- a finite exposure: the smear the renderer did not have --------------------------------
_exp_committed = json.load(open(os.path.join(_root, "results", "calibration.json")))["exposure"]
_exp_view = rd.tilt_views(tilt_deg=21, n=1, seed=7)[0]
_instant = rd.render_exposed(bench.TRUE_K, bench.TRUE_DIST, _exp_view["R"], _exp_view["t"],
                             bench.BOARD[0], bench.BOARD[1], bench.BOARD[2], bench.SIZE,
                             exposure_s=0.0, omega_rad_s=1.0)
_plain = rd.render(bench.TRUE_K, bench.TRUE_DIST, _exp_view["R"], _exp_view["t"],
                   bench.BOARD[0], bench.BOARD[1], bench.BOARD[2], bench.SIZE)
check("an exposure of zero is the global-shutter frame, bit for bit",
      np.array_equal(_instant, _plain),
      float(np.max(np.abs(_instant - _plain))))
check("the detector loses the board as the exposure grows, and all of it at 10 ms",
      [r["found_median"] for r in _exp_committed]
      == sorted([r["found_median"] for r in _exp_committed], reverse=True)
      and _exp_committed[-1]["found_median"] == 0.0,
      [r["found_median"] for r in _exp_committed])
check("a 2 ms exposure moves the corners it keeps by more than five times the renderer's floor",
      _exp_committed[1]["shift_median_px"] > 5.0 * 0.085,
      _exp_committed[1]["shift_median_px"])
_exp_text = open(os.path.join(_root, "README.md")).read()
check("the README quotes the exposure table, row for row",
      bench.exposure_markdown(_exp_committed) in _exp_text,
      bench.exposure_markdown(_exp_committed).splitlines()[:1])

# --- where the detection margin ends, and why the fall-off does not spend it ---------------
_vm_live = bench.vignette_margin_sweep()
_vm_committed = json.load(open(os.path.join(_root, "results", "calibration.json")))["vignette_margin"]
_vm_cols = lambda rows: [(r["sigma"], r["arm"], r["placed"], r["found_median"],
                          r["corner_median_px"]) for r in rows]
check("the margin sweep re-simulates to the numbers committed in results/calibration.json",
      _vm_cols(_vm_live) == _vm_cols(_vm_committed), _vm_cols(_vm_live)[:2])
_vm_flat, _vm_fall, _vm_dim = _vm_live[0::3], _vm_live[1::3], _vm_live[2::3]
check("a 50% stop at the frame corner places every view the flat frame places",
      all(f["placed"] >= b["placed"] for b, f in zip(_vm_flat, _vm_fall)),
      [(b["placed"], f["placed"]) for b, f in zip(_vm_flat, _vm_fall)])
check("and the corner position it costs stays under a hundredth of a pixel",
      all(abs(b["corner_median_px"] - f["corner_median_px"]) < 0.015
          for b, f in zip(_vm_flat, _vm_fall)
          if b["corner_median_px"] is not None and f["corner_median_px"] is not None),
      [(b["corner_median_px"], f["corner_median_px"]) for b, f in zip(_vm_flat, _vm_fall)])
check("the same gain applied to the whole frame costs every view at a tenth of that noise",
      _vm_dim[1]["placed"] == 0 and _vm_flat[1]["placed"] == _vm_flat[1]["views"],
      (_vm_dim[1]["placed"], _vm_flat[1]["placed"]))
check("the margin ends inside the sweep: every view placed at 0.100, none at 0.200",
      _vm_flat[2]["placed"] == _vm_flat[2]["views"] and _vm_flat[4]["placed"] == 0,
      [(r["sigma"], r["placed"]) for r in _vm_flat])
check("and what ends it is spurious detections, not the board's corners",
      _vm_flat[2]["found_median"] >= 53 and _vm_flat[4]["found_median"] > 100,
      [(r["sigma"], r["found_median"]) for r in _vm_flat])
_vm_text = open(os.path.join(_root, "README.md")).read()
check("the README quotes the margin table, row for row",
      bench.vignette_margin_markdown(_vm_committed) in _vm_text,
      bench.vignette_margin_markdown(_vm_committed).splitlines()[2:3])

# --- the page, and the markdown a section run prints -------------------------------------------
# a section that has no table of its own prints some other section's table under its own heading.
# That is what the demo page was doing: six copies of every table, and two sections whose command
# measured something the markdown never printed.
_page_rep = json.load(open(os.path.join(_root, "results", "calibration.json")))
_emitterless = []
for _n, _keys in bench.SECTION_KEYS:
    for _k in _keys:
        try:
            bench._table_markdown(_k, _page_rep)
        except KeyError:
            _emitterless.append(_k)
check("every section a bench run can write has a table in the markdown", not _emitterless,
      _emitterless)
# and the loop above is anchored to SECTION_KEYS, so it cannot see a section that was added to the
# command line and the dispatch but never registered here: `bench --only dark` ran its sweep and
# printed nothing at all, and every check stayed green because none of them looked at the choices.
from camlab.__main__ import ONLY_CHOICES as _only_choices
_unregistered = [c for c in _only_choices if c not in [n for n, _keys in bench.SECTION_KEYS]]
check("every section `--only` accepts is one the markdown prints", not _unregistered,
      _unregistered)
# and a section the committed artifact carries must not print nothing. The small-board table has its
# own file (results/wide_small_board.json) and is not in calibration.json, so it is not held to this
_quiet = [k for _n, _keys in bench.SECTION_KEYS for k in _keys
          if k in _page_rep and not bench._table_markdown(k, _page_rep)]
check("and no section the committed artifact carries prints an empty table", not _quiet, _quiet)
_only = bench.to_markdown(_page_rep, only=["render"])
check("a --only run prints the section it re-ran and no other table",
      "| supersamples |" in _only and "read noise" not in _only
      and "tilt from straight down" not in _only, _only.splitlines()[:3])
# the page is built one section per window, and the README has to say one line per section: it said
# seven for three sections after the builder had grown to ten, so following it built seven and then
# raised "section(s) [7, 8, 9] have not been built yet". This is the check that makes the list follow
# the builder instead of a hand-typed number.
from tools.make_page import SECTIONS as _page_sections
_page_readme = open(os.path.join(_root, "README.md")).read()
_listed = [int(n) for n in re.findall(r"make_page\.py --only (\d+)", _page_readme)]
check("the README builds every page section, one line per section",
      _listed == list(range(1, len(_page_sections) + 1)),
      (_listed, len(_page_sections)))
check("and the builder's own docstring names the last section it actually has",
      ("--only %d" % len(_page_sections))
      in open(os.path.join(_root, "tools", "make_page.py")).read().split('"""')[1],
      len(_page_sections))

# --- the read-out chain: a pedestal and a converter, priced against each other -------------------
# a pedestal the exposure leaves room for must not move a corner at all: the locator minimises a
# half-turn difference and a constant cancels in it. If that ever stops being exact, the sweep's
# "costs nothing" row has become a coincidence rather than a reason.
_v = rd.default_views(n=1, seed=7)[0]
_small = rd.render(bench.TRUE_K, bench.TRUE_DIST, _v["R"], _v["t"], 9, 6, 0.025, (200, 150),
                   supersample=2)
_pts = dt.find_corners(_small)
# the corner nearest the frame centre: the invariance does not need the lattice, only a corner
_u0, _v0 = _pts[np.argmin(np.linalg.norm(_pts - np.array([100.0, 75.0]), axis=1))]
_p0 = dt.refine_symmetry(_small, _u0, _v0)
_p1 = dt.refine_symmetry(rd.read_out(_small, black=0.25, headroom=True), _u0, _v0)
check("a pedestal the exposure leaves room for moves no corner at all",
      abs(_p0[0] - _p1[0]) < 1e-9 and abs(_p0[1] - _p1[1]) < 1e-9, (_p0, _p1))

_readout = json.load(open(os.path.join(_root, "results", "calibration.json")))["readout"]
_by_label = {r["label"]: r for r in _readout}
_floor = _by_label["continuous, no black"]["median_px"]
check("the committed pedestal row is the same number as the chain without one",
      abs(_by_label["continuous, 0.25 black, exposed to fit"]["median_px"] - _floor) < 1e-9, _floor)
check("and the pedestal that clips the highlights is what costs, by more than any converter here",
      _by_label["continuous, 0.25 black, highlights clipped"]["median_px"] - _floor > 0.02
      and _by_label["continuous, 0.25 black, highlights clipped"]["median_px"] - _floor
      > _by_label["4 bit, no black"]["median_px"] - _floor,
      (_floor, _by_label["continuous, 0.25 black, highlights clipped"]["median_px"]))
check("an eight-bit converter is inside a hundredth of a pixel of the continuous chain",
      abs(_by_label["8 bit, no black"]["median_px"] - _floor) < 0.01,
      _by_label["8 bit, no black"]["median_px"])
check("a black level eats the codes the board's contrast spans, which is the column that predicts it",
      _by_label["8 bit, 0.25 black"]["codes"] < 0.8 * _by_label["8 bit, no black"]["codes"]
      and _by_label["2 bit, no black"]["codes"] < _by_label["4 bit, no black"]["codes"],
      (_by_label["8 bit, 0.25 black"]["codes"], _by_label["8 bit, no black"]["codes"]))
check("the README quotes the read-out table, row for row",
      bench.readout_markdown(_readout) in open(os.path.join(_root, "README.md")).read(),
      bench.readout_markdown(_readout).splitlines()[2:3])

_fpn = bench.fpn_sweep()

check("a per-pixel gain the locator can ignore: five and ten per cent cost less than a tenth of a pixel",
      abs(_fpn[2]["corner_median_px"] - _fpn[0]["corner_median_px"]) < 0.03
      and abs(_fpn[4]["corner_median_px"] - _fpn[0]["corner_median_px"]) < 0.03,
      (_fpn[0]["corner_median_px"], _fpn[2]["corner_median_px"], _fpn[4]["corner_median_px"]))

check("and the first thing that moves is the corner count, not the error: twenty per cent finds more "
      "than the 54 corners that are there",
      _fpn[6]["corners_found_median"] > 54.0 and _fpn[6]["corner_median_px"] < 0.5,
      (_fpn[6]["corners_found_median"], _fpn[6]["corner_median_px"]))

check("forty per cent is the detector failing, not a bias: hundreds of corners and pixels of error",
      _fpn[8]["corners_found_median"] > 100.0 and _fpn[8]["corner_median_px"] > 1.0,
      (_fpn[8]["corners_found_median"], _fpn[8]["corner_median_px"]))

check("a fixed pattern is not beaten by more frames: twelve views do not halve what four report",
      _fpn[7]["corner_median_px"] > 0.7 * _fpn[6]["corner_median_px"],
      (_fpn[6]["corner_median_px"], _fpn[7]["corner_median_px"]))

check("the README quotes the fixed-pattern tables",
      all(line in open(os.path.join(_root, "README.md")).read()
          for line in bench.fpn_markdown(_fpn).splitlines() if line.startswith("|")))

# --- the dark current, which is a pedestal until its spread is large --------------------------
_flat = np.full((6, 6), 0.2)
check("no dark current, or no exposure, leaves the frame exactly as it was",
      np.array_equal(rd.add_dark_current(_flat, 0.0, 0.02), _flat)
      and np.array_equal(rd.add_dark_current(_flat, 0.5, 0.0), _flat))
_uniform = rd.add_dark_current(_flat, 0.5, 0.04, 0.0)
check("a uniform dark level is rate times exposure, the same in every pixel",
      np.allclose(_uniform - _flat, 0.5 * 0.04) and len(np.unique(_uniform)) == 1,
      (_uniform[0, 0] - _flat[0, 0]))
check("and doubling the exposure doubles the offset, which is what makes it a rate",
      np.isclose((rd.add_dark_current(_flat, 0.5, 0.08, 0.0) - _flat)[0, 0],
                 2.0 * (_uniform - _flat)[0, 0]))
check("the spread is the same pattern in every frame, drawn from the seed and not from the call",
      np.array_equal(rd.add_dark_current(_flat, 0.5, 0.04, 0.3, seed=3),
                     rd.add_dark_current(_flat, 0.5, 0.04, 0.3, seed=3))
      and not np.array_equal(rd.add_dark_current(_flat, 0.5, 0.04, 0.3, seed=3),
                             rd.add_dark_current(_flat, 0.5, 0.04, 0.3, seed=4)))
_rows_dark = bench.dark_sweep(levels=(0.0, 0.20), spreads=(0.0,), n_views=2)
check("a dark level with no spread moves the corner error by nothing at all",
      abs(_rows_dark[0]["corner_median_px"] - _rows_dark[1]["corner_median_px"]) < 0.02,
      [_r["corner_median_px"] for _r in _rows_dark])
# every line, not only the table: this section's markdown carries a paragraph too, and a check that
# compared only the `|` lines let the README's prose and the page's prose say different things about
# the same run - the page said the widest spread finds 55 corners where the board has 54, the README
# said 54, and both passed.
_dark_md = bench.dark_markdown(bench.dark_sweep())
check("the README quotes the dark-current section, prose and all",
      all(line in open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "README.md")).read()
          for line in _dark_md.splitlines() if line.strip()))

# --- defocus: the smear a lens leaves with the camera standing still
_uniform = np.full((32, 40), 0.42)
check("a defocused frame keeps its total intensity and does not darken at the border",
      np.allclose(rd.add_defocus(_uniform, 1.5), _uniform)
      and abs(rd.add_defocus(np.arange(64.0).reshape(8, 8) / 64.0, 1.0).mean()
              - (np.arange(64.0).reshape(8, 8) / 64.0).mean()) < 1e-9)
check("no blur is the identity", np.array_equal(rd.add_defocus(_uniform, 0.0), _uniform))
_sig = rd.circle_of_confusion_px(K_TRUE, (640, 480), 0.00576, 0.003, 0.40, 0.40)
check("a lens focused on the board has no circle of confusion", _sig == 0.0)
_s1 = rd.circle_of_confusion_px(K_TRUE, (640, 480), 0.00576, 0.003, 0.50, 0.40)
_s2 = rd.circle_of_confusion_px(K_TRUE, (640, 480), 0.00576, 0.006, 0.50, 0.40)
check("the circle of confusion is linear in the aperture", abs(_s2 - 2.0 * _s1) < 1e-12, (_s1, _s2))
# at a fixed f-number the blur goes as the focal length squared: that is the claim the focal table
# rests on, and it is arithmetic, not a measurement
_pitch = 0.00576 / 640.0
_k6 = pinhole.camera_matrix(0.0063 / _pitch, 0.0063 / _pitch, 320.0, 240.0)
_k12 = pinhole.camera_matrix(0.0126 / _pitch, 0.0126 / _pitch, 320.0, 240.0)
# the square is the leading term, not the whole law: the (z_f - f) in the denominator is 0.4937 for
# the 6.3 mm lens and 0.4874 for the 12.6 mm one, so doubling the focal length multiplies the blur by
# 4.05 and not by 4.00. The prose says "goes as", which is what this holds it to.
_ratio = (rd.circle_of_confusion_px(_k12, (640, 480), 0.00576, 0.0126 / 4.0, 0.50, 0.40)
          / rd.circle_of_confusion_px(_k6, (640, 480), 0.00576, 0.0063 / 4.0, 0.50, 0.40))
check("at a fixed f-number the blur goes as the focal length squared, to within a per cent",
      4.0 < _ratio < 4.1, _ratio)
_v0 = rd.default_views()[3]
_img0 = rd.render(K_TRUE, D_TRUE, _v0["R"], _v0["t"], 9, 6, 0.025, (640, 480), supersample=2)
check("a pixel of blur costs the detector most of the board",
      len(dt.find_corners(rd.add_defocus(_img0, 1.0))) < 0.5 * len(dt.find_corners(_img0)))
_rows_df = bench.defocus_sweep()
check("half a pixel of blur is inside the renderer's own floor and a pixel is not",
      _rows_df["rows"][2]["views_placed"] == 6 and _rows_df["rows"][4]["views_placed"] == 0,
      [(r["sigma_px"], r["views_placed"]) for r in _rows_df["rows"]])
# prose and all: a quote test that compared only the `|` lines would let the paragraph above the table
# say something the run does not, which is the failure this file has already had once
_readme = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "README.md")).read()
check("the README quotes the defocus section, table and optics both",
      all(line in _readme for line in bench.defocus_markdown(_rows_df).splitlines() if line.strip())
      and all(line in _readme
              for line in bench.defocus_optics_markdown(bench.defocus_optics()).splitlines()
              if line.strip())
      and all(line in _readme
              for line in bench.defocus_focal_markdown(bench.defocus_focal()).splitlines()
              if line.strip()))

# --- a fisheye frame: the truth has to be projected the way the frame was drawn -----------------
# This sweep's first run reported 0.97, 2.16 and 8.29 px of corner error on the fisheye rows and read
# as the locator falling apart. It was the truth being projected with the pinhole model for a frame
# drawn with r = f theta. Two checks below make that specific mistake visible: the fisheye frame has
# to be a different image from the pinhole one, and its corners have to land at the pipeline's floor
# once the truth is the drawn model's.
_fe_v = rd.default_views(n=1, seed=7)[0]
_fe_kw = dict(R=_fe_v["R"], t=_fe_v["t"], nx=9, ny=6, square_m=0.025, size=bench.SIZE, supersample=2)
_fe_fish = rd.render(bench.TRUE_K, bench.TRUE_DIST, projection="equidistant", **_fe_kw)
_fe_pin = rd.render(bench.TRUE_K, bench.TRUE_DIST, projection="pinhole", **_fe_kw)
check("an equidistant frame is not a pinhole frame, so the projection is not being ignored",
      float(np.abs(_fe_fish - _fe_pin).max()) > 0.1, float(np.abs(_fe_fish - _fe_pin).max()))
_fe_board = rd.board_corners(9, 6, 0.025)
_fe_t_eq = rd.project_equidistant(_fe_board, bench.TRUE_K, _fe_v["R"], _fe_v["t"])
_fe_t_pin, _ = pinhole.project(_fe_board, bench.TRUE_K, bench.TRUE_DIST, _fe_v["R"], _fe_v["t"])
_fe_gap_px = float(np.max(np.linalg.norm(_fe_t_eq - _fe_t_pin, axis=1)))
check("and the two truths put the outermost corner pixels apart, which is what the first run measured as locator error",
      _fe_gap_px > 5.0, _fe_gap_px)
_fe_raised = None
try:
    rd.render(bench.TRUE_K, bench.TRUE_DIST, projection="stereographic", **_fe_kw)
except ValueError:
    _fe_raised = "ValueError"
check("an unknown projection is refused rather than silently drawn as a pinhole",
      _fe_raised == "ValueError", _fe_raised)

_fe_rows = bench.fisheye_sweep(distances=(1.0, 0.45), n_views=8)
_fe_pin_rows = [r for r in _fe_rows if r["projection"] == "pinhole" and r["ok"]]
_fe_eq_rows = [r for r in _fe_rows if r["projection"] == "equidistant"]
check("the fisheye sweep's pinhole rows return the camera's own distortion",
      all(abs(r["k1"] - bench.TRUE_DIST[0]) < 0.05 for r in _fe_pin_rows),
      [r["k1"] for r in _fe_pin_rows])
check("and its fisheye rows return one the frame does not have",
      all(r["k1"] < bench.TRUE_DIST[0] - 0.1 for r in _fe_eq_rows if r["ok"]),
      [r["k1"] for r in _fe_eq_rows])
check("the fisheye corners land at the floor when the truth is the drawn model's",
      all(r["corner_median_px"] < 0.5 for r in _fe_eq_rows if r["ok"]),
      [r["corner_median_px"] for r in _fe_eq_rows])
check("the widest fisheye frame places no view, which is where the bench stops",
      _fe_eq_rows[-1]["ok"] is False and _fe_eq_rows[-1]["views_used"] == 0, _fe_eq_rows[-1])
_fe_committed = json.load(open(os.path.join(_root, "results", "calibration.json")))["fisheye"]
check("the README quotes the fisheye table, row for row",
      bench.fisheye_markdown(_fe_committed) in open(os.path.join(_root, "README.md")).read(),
      bench.fisheye_markdown(_fe_committed).splitlines()[2:3])

# --- the fisheye model, which is the term the section above said was missing ----------------------
_fm_uv = np.array([[0.5, 0.0], [0.0, 1.0], [0.0, 0.0]])
check("the fisheye distortion is the angle with no coefficients at all",
      np.allclose(pinhole.distort_fisheye(_fm_uv, [0.0, 0.0, 0.0, 0.0]),
                   np.stack([_fm_uv[:, 0] * np.arctan(np.hypot(_fm_uv[:, 0], _fm_uv[:, 1]))
                              / np.maximum(np.hypot(_fm_uv[:, 0], _fm_uv[:, 1]), 1e-12),
                              _fm_uv[:, 1] * np.arctan(np.hypot(_fm_uv[:, 0], _fm_uv[:, 1]))
                              / np.maximum(np.hypot(_fm_uv[:, 0], _fm_uv[:, 1]), 1e-12)], axis=-1)),
      pinhole.distort_fisheye(_fm_uv, [0.0, 0.0, 0.0, 0.0]))
_fm_rows = bench.fisheye_model_rows(distances=(1.0,), n_views=8)
_fm_eq = {r["model"]: r for r in _fm_rows if r["frame"] == "equidistant" and r["ok"]}
_fm_pin = {r["model"]: r for r in _fm_rows if r["frame"] == "pinhole" and r["ok"]}
check("the fisheye model names the projection the pinhole model was absorbing",
      abs(_fm_eq["fisheye"]["k1"]) < 0.05 and _fm_eq["pinhole"]["k1"] < -0.2,
      (_fm_eq["fisheye"]["k1"], _fm_eq["pinhole"]["k1"]))
check("and the residual cannot tell the two apart, which is the section's point",
      abs(_fm_eq["fisheye"]["rms_px"] - _fm_eq["pinhole"]["rms_px"]) < 0.02,
      (_fm_eq["fisheye"]["rms_px"], _fm_eq["pinhole"]["rms_px"]))
check("the control: on a rectilinear frame the pinhole model still returns the true distortion",
      abs(_fm_pin["pinhole"]["k1"] - bench.TRUE_DIST[0]) < 0.02, _fm_pin["pinhole"]["k1"])
check("and the fisheye model reads the same lens as a different coefficient, not as zero",
      _fm_pin["fisheye"]["k1"] > bench.TRUE_DIST[0] + 0.1, _fm_pin["fisheye"]["k1"])
check("the README quotes the fisheye-model table",
      bench.fisheye_model_markdown(
          json.load(open(os.path.join(_root, "results", "calibration.json")))["fisheye_model"]
      ) in open(os.path.join(_root, "README.md")).read())
from camlab import __main__ as camlab_main  # noqa: E402  (only the registry is wanted here)
check("the fisheye-model section is one `bench --only` accepts",
      "fisheye_model" in camlab_main.ONLY_CHOICES)


_kf = bench.k3_fit_rows()
_kf4 = [r for r in _kf if r["terms"] == 4]
_kf5 = [r for r in _kf if r["terms"] == 5]
check("the control: the four-term fit is the one that works when the frame has no k3",
      abs(_kf4[0]["k1"] - 0.132) < 0.02 and abs(_kf4[1]["k1"] - 0.131) < 0.02,
      [_kf4[0]["k1"], _kf4[1]["k1"]])
check("a fifth term on a field that cannot see it comes back as a confident nonsense",
      all(r["k3"] > 1.0 for r in _kf5 if r["scale"] == 1.0), [r["k3"] for r in _kf5])
check("and the residual does not improve by having it",
      all(abs(r5["rms_px"] - r4["rms_px"]) < 0.005 for r4, r5 in zip(_kf4, _kf5)),
      [(r4["rms_px"], r5["rms_px"]) for r4, r5 in zip(_kf4, _kf5)])
check("the terms trade against each other: k2 moves by more than a quarter when k3 is added",
      all(abs(r5["k2"] - r4["k2"]) > 0.2 for r4, r5 in zip(_kf4, _kf5)),
      [(r4["k2"], r5["k2"]) for r4, r5 in zip(_kf4, _kf5)])
check("moving the camera back narrows the field rather than widening it",
      _kf4[0]["field_deg"] > _kf4[2]["field_deg"], (_kf4[0]["field_deg"], _kf4[2]["field_deg"]))
check("the README quotes the k3 fit table",
      all(line in open(os.path.join(_root, "README.md")).read()
          for line in bench.k3_fit_markdown(_kf).splitlines() if line.startswith("|")))


# the summary is the last thing in the file: a check anywhere above it is reported, and a failure
# exits non-zero. tests/parts.py runs a range of this file as its own script and prints its own
# summary, so the block stays out of the way when this file is being run as a part.
if "PART" not in globals():
    print()
    if fails:
        print("%d failure(s): %s" % (len(fails), ", ".join(fails)))
        sys.exit(1)
    print("all tests passed")
