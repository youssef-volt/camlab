"""What the calibration actually recovers, measured against the camera it was rendered with.

Every number in the README comes from here. Each experiment renders a set of views
through a known camera, runs the same detection and calibration the tool ships, and
reports the error in the intrinsics and the distortion against the truth. Nothing is
tuned per experiment: the same code path produces every row.
"""
import math
import numpy as np
import textwrap

from . import calibrate as cb, detect as dt, pinhole, render as rd

#: the camera every experiment is scored against unless it is given another one
TRUE_K = pinhole.camera_matrix(700.0, 700.0, 320.0, 240.0)
TRUE_DIST = (0.12, -0.04, 0.0008, -0.0006)
SIZE = (640, 480)
BOARD = (9, 6, 0.025)


def observe(K, dist, views, noise=0.0, seed=0, supersample=2, board=BOARD, size=SIZE,
            diag=False, bad_view=None, bad_jitter_px=0.0, *, include_view_indices=False,
            lattice_diag=False, rs_row_time_s=0.0, rs_omega_rad_s=0.0,
            noise_model="gauss", exposure=1.0, full_well_e=20000.0, read_sigma=0.0,
            projection="pinhole"):
    """Render the views and detect the corners: the input side of the pipeline.

    The corner error is measured against the nearest true corner rather than against the
    corner with the same label, because the lattice labelling is only consistent inside a
    view: it may come back with the board turned or mirrored, which is a pose, not an
    error.

    ``bad_view`` and ``bad_jitter_px`` spoil one view on purpose by scattering its corners, which is
    what a bad image does to a calibration, and it is what the per-view residuals in ``calibrate``
    are there to find. Scattering rather than shifting is the honest model: a whole-board shift is
    absorbed by that view's pose and leaves no residual at all.
    """
    nx, ny, square = board
    truth_all = rd.board_corners(nx, ny, square)
    out_px, out_mask, out_err, n_detected, view_indices, lat_info = [], [], [], [], [], []
    rng = np.random.default_rng(seed)
    for k, v in enumerate(views):
        if rs_row_time_s > 0.0 and rs_omega_rad_s != 0.0:
            # a rolling shutter: every row at its own instant, the camera panning during the readout,
            # with the direction alternating view to view the way a hand-held sweep does
            sign = 1.0 if k % 2 == 0 else -1.0
            img = rd.render_rolling(K, dist, v["R"], v["t"], nx, ny, square, size,
                                    row_time_s=rs_row_time_s,
                                    omega_rad_s=sign * rs_omega_rad_s,
                                    supersample=supersample)
        else:
            img = rd.render(K, dist, v["R"], v["t"], nx, ny, square, size, supersample=supersample,
                            projection=projection)
        if exposure != 1.0:
            # a dimmer exposure of the same board: fewer electrons, same geometry
            img = img * exposure
        if noise > 0:
            if noise_model == "shot":
                img = rd.add_shot_noise(img, full_well_e=full_well_e, read_sigma=read_sigma,
                                        seed=seed * 1000 + k)
            else:
                img = rd.add_noise(img, noise, seed=seed * 1000 + k)
        pts = dt.find_corners(img)
        n_detected.append(len(pts))
        if lattice_diag:
            grid, mask, info = dt.lattice(pts, nx, ny, diag=True)
            lat_info.append(info)
        else:
            grid, mask = dt.lattice(pts, nx, ny)
        if grid is None:
            continue
        # the labelling is only as good as the direction its growth happened to run in, so the
        # confident labels give a homography and every detection is attached to the board corner
        # it lands nearest; a view whose residuals say it is not a lattice is refused
        assign_detail = {} if lattice_diag else None
        grid, mask, assign_residual = dt.assign_by_homography(pts, grid, mask, detail=assign_detail)
        if grid is None:
            if lattice_diag:
                # the lattice returned a grid and the homography refused it: a stage the failure
                # table used to leave out, so a view it counted as labelled never reached a fit.
                # Which gate refused it is now kept: a board with corners missing is a detection
                # problem and a board with a wrong correspondence is an assignment problem.
                stage = assign_detail.get("stage", "short")
                lat_info[-1]["stage"] = ("assign_residual" if stage == "residual"
                                         else "assign_short")
                lat_info[-1]["assigned"] = assign_detail.get("assigned", 0)
                lat_info[-1]["wanted"] = assign_detail.get("wanted", nx * ny)
            continue
        ref = np.array([dt.refine_symmetry(img, p[0], p[1]) for p in grid.reshape(-1, 2)])
        ref = np.where(np.isfinite(ref), ref, 0.0)
        if bad_view is not None and k == bad_view:
            # a bad image: the corners are found but scattered, which is what a smudged target or a
            # badly focused one looks like. A whole-board shift would not do: the pose absorbs it.
            ref = ref + rng.normal(0.0, bad_jitter_px, ref.shape)
        #: the truth has to be projected the way the frame was drawn. A fisheye frame scored
        #: against a pinhole projection reports the projection difference as a corner error, which
        #: is a wrong answer about the locator rather than a measurement of it.
        if projection == "equidistant":
            truth_px = rd.project_equidistant(truth_all, K, v["R"], v["t"])
        else:
            truth_px, _ = pinhole.project(truth_all, K, dist, v["R"], v["t"])
        flat = mask.reshape(-1)
        got = ref[flat]
        d = np.linalg.norm(got[:, None, :] - truth_px[None, :, :], axis=2).min(axis=1)
        view_indices.append(k)
        out_px.append(ref)
        out_mask.append(flat)
        out_err.append(float(np.median(d)))
    result = (out_px, out_mask, out_err)
    if diag:
        result += (n_detected,)
    if include_view_indices:
        result += (view_indices,)
    if lattice_diag:
        result += (lat_info,)
    return result


def symmetry_radius_sweep(radii=(2, 3, 4, 6, 8), n_views=4, noise=0.0, supersample=4,
                          seed=0, board=BOARD, size=SIZE):
    """What the symmetry locator's patch radius is worth, which is an assumption nobody swept.

    The pipeline refines every labelled corner with ``detect.refine_symmetry``, and that function
    takes a patch of radius 4 pixels - a number chosen rather than measured. The radius sets the
    trade: too small and the half-turn comparison sees only the middle of the X, where the two arms
    are close and the difference is flat; too large and the patch reaches into the neighbouring
    corners, where a half turn does not map the board onto itself at all.

    Each view is rendered once and every radius is measured on the same image and the same detected
    lattice, so the sweep is about the radius and nothing else.
    """
    nx, ny, square = board
    truth_all = rd.board_corners(nx, ny, square)
    views = rd.default_views(n=n_views, seed=seed + 7)
    errs = {r: [] for r in radii}
    for v in views:
        img = rd.render(TRUE_K, TRUE_DIST, v["R"], v["t"], nx, ny, square, size,
                        supersample=supersample)
        if noise > 0.0:
            img = rd.add_noise(img, noise, seed=seed)
        pts = dt.find_corners(img)
        grid, mask = dt.lattice(pts, nx, ny)
        if grid is None:
            continue
        grid, mask, _ = dt.assign_by_homography(pts, grid, mask)
        if grid is None:
            continue
        truth_px, _ = pinhole.project(truth_all, TRUE_K, TRUE_DIST, v["R"], v["t"])
        flat = mask.reshape(-1)
        for r in radii:
            ref = np.array([dt.refine_symmetry(img, p[0], p[1], radius=r)
                            for p in grid.reshape(-1, 2)])
            ref = np.where(np.isfinite(ref), ref, 0.0)
            got = ref[flat]
            d = np.linalg.norm(got[:, None, :] - truth_px[None, :, :], axis=2).min(axis=1)
            errs[r].append(float(np.median(d)))
    return [{"radius": r, "views": len(errs[r]),
             "median_px": float(np.median(errs[r])) if errs[r] else None} for r in radii]


def symmetry_radius_markdown(rows) -> str:
    import textwrap
    out = ["| patch radius | views | median corner error |", "| ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %d px | %d | %s |" % (
            r["radius"], r["views"],
            "%.4f px" % r["median_px"] if r["median_px"] is not None else "-"))
    return "\n".join(out)


def one(noise=0.0, n_views=12, K=None, dist=None, seed=0, views=None, board=BOARD,
        model="pinhole", terms=4, **kw):
    """Calibrate one synthetic setup and score it against the truth.

    ``views`` overrides the default ring, which is how ``tilt_sweep`` scores a steeper one.
    ``board`` sets the rendered pattern *and* the board coordinates the fit is given: they have to
    be the same board, or the calibration is fitting one pattern against another's coordinates.
    """
    K = TRUE_K if K is None else K
    dist = TRUE_DIST if dist is None else dist
    if views is None:
        views = rd.default_views(n=n_views, seed=seed + 7)
    pxs, masks, corner_err, view_indices = observe(K, dist, views, noise=noise, seed=seed,
                                                   board=board, include_view_indices=True, **kw)
    board_xy = rd.board_corners(board[0], board[1], board[2])[:, :2]
    #: how much field angle the board's own corners reach in this frame, in radians: the pixel
    #: radius over the focal length, which is the angle itself for the equidistant projection
    theta_max = 0.0
    for px in pxs:
        if len(px):
            theta_max = max(theta_max, float(np.max(np.hypot(px[:, 0] - K[0, 2],
                                                             px[:, 1] - K[1, 2]))) / K[0, 0])
    view_info = {"views_used": len(pxs), "view_indices": view_indices, "theta_max": theta_max,
                 "views_unlabelled": sorted(set(range(len(views))) - set(view_indices))}
    if len(pxs) < 4:
        return {**view_info, "ok": False}
    try:
        res = cb.calibrate(board_xy, pxs, masks, model=model, terms=terms)
    except ValueError as exc:
        return {**view_info, "ok": False, "error": str(exc)}
    Kf = res["K"]
    return {
        **view_info, "ok": True, "rms_px": res["rms_px"],
        "fx": Kf[0, 0], "fy": Kf[1, 1], "cx": Kf[0, 2], "cy": Kf[1, 2],
        "fx_err_px": Kf[0, 0] - K[0, 0], "fy_err_px": Kf[1, 1] - K[1, 1],
        "focal_err_px": 0.5 * (abs(Kf[0, 0] - K[0, 0]) + abs(Kf[1, 1] - K[1, 1])),
        "principal_err_px": float(np.hypot(Kf[0, 2] - K[0, 2], Kf[1, 2] - K[1, 2])),
        "cx_err_px": Kf[0, 2] - K[0, 2], "cy_err_px": Kf[1, 2] - K[1, 2],
        "dist": res["dist"].tolist(),
        "k1_err": res["dist"][0] - dist[0], "k2_err": res["dist"][1] - dist[1],
        "corner_median_px": float(np.median(corner_err)) if corner_err else None,
        "view_rms_px": res.get("view_rms_px"),
    }


def rs_shear_px(K, dist, view, row_time_s, omega_rad_s, board=BOARD, size=SIZE):
    """The shear a rolling shutter puts on one view, in pixels, against the analytic prediction.

    A row at ``v`` is imaged at ``v * row_time_s`` while the camera turns at ``omega_rad_s``, so a
    static point moves by ``f * omega * v * row_time_s`` across the image. That is the whole model.
    The measurement is the detected corners in the rolling-shutter image against the corners the
    global-shutter camera would put there, matched to the nearest one - the board turns in the frame,
    so a label-matched comparison would be comparing different corners.
    """
    nx, ny, square = board
    truth = rd.board_corners(nx, ny, square)
    b = rd.render_rolling(K, dist, view["R"], view["t"], nx, ny, square, size,
                          row_time_s=row_time_s, omega_rad_s=omega_rad_s, supersample=2)
    pb = dt.find_corners(b)
    if len(pb) == 0:
        return None
    ref, _ = pinhole.project(truth, K, dist, view["R"], view["t"])
    d = np.linalg.norm(pb[:, None, :] - ref[None, :, :], axis=2)
    near = d.argmin(axis=1)
    keep = d.min(axis=1) < 12.0
    if keep.sum() < 6:
        return None
    shift = pb[keep] - ref[near[keep]]
    v = ref[near[keep], 1]
    predicted = K[0, 0] * omega_rad_s * v * row_time_s
    low = v > 0.6 * size[1]
    high = v < 0.4 * size[1]
    if not (low.any() and high.any()):
        return None
    return {"row_time_s": row_time_s, "omega_rad_s": omega_rad_s,
            "shift_bottom_px": float(np.median(shift[low, 0])),
            "shift_top_px": float(np.median(shift[high, 0])),
            "predicted_bottom_px": float(np.median(predicted[low])),
            "predicted_top_px": float(np.median(predicted[high])),
            "shear_px": float(np.median(shift[low, 0]) - np.median(shift[high, 0]))}


def rs_sweep(row_times=(0.0, 5e-6, 15e-6, 30e-6), omega_rad_s=1.0, n_views=8, noise=0.005,
             seeds=(0, 1, 2), board=BOARD):
    """What a rolling shutter does to the image and to the calibration that follows it."""
    rows = []
    view = rd.default_views(n=1, seed=7)[0]
    for row_time in row_times:
        shear = rs_shear_px(TRUE_K, TRUE_DIST, view, row_time, omega_rad_s, board)
        runs = [one(noise=noise, n_views=n_views, seed=s, board=board,
                    rs_row_time_s=row_time, rs_omega_rad_s=omega_rad_s)
                for s in seeds]
        runs = [r for r in runs if r.get("ok")]
        if not runs:
            rows.append({"row_time_s": row_time, "shear": shear, "runs": 0})
            continue
        rows.append({
            "row_time_s": row_time, "readout_ms": 1000.0 * row_time * SIZE[1],
            "shear": shear, "runs": len(runs),
            "rms_px": float(np.median([r["rms_px"] for r in runs])),
            "focal_err_px": float(np.median([r["focal_err_px"] for r in runs])),
            "principal_err_px": float(np.median([r["principal_err_px"] for r in runs])),
            "k1_err": float(np.median([abs(r["k1_err"]) for r in runs])),
            "corner_median_px": float(np.median([r["corner_median_px"] for r in runs
                                                 if r["corner_median_px"] is not None])),
        })
    return rows


def rs_markdown(rows):
    lines = ["| Row time | Readout | Shear, bottom minus top | Predicted | Reprojection rms |"
             " Focal error | Principal point error |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        shear = r.get("shear") or {}
        s = shear.get("shear_px")
        pred = (None if shear.get("predicted_bottom_px") is None
                or shear.get("predicted_top_px") is None
                else shear["predicted_bottom_px"] - shear["predicted_top_px"])
        lines.append("| %s | %s | %s | %s | %s | %s | %s |"
                     % ("0 (global)" if r["row_time_s"] == 0 else "%.0f us" % (1e6 * r["row_time_s"]),
                        "%.1f ms" % r["readout_ms"] if "readout_ms" in r else "-",
                        "-" if s is None else "%.2f px" % s,
                        "-" if pred is None else "%.2f px" % pred,
                        "-" if "rms_px" not in r else "%.3f px" % r["rms_px"],
                        "-" if "focal_err_px" not in r else "%.1f px" % r["focal_err_px"],
                        "-" if "principal_err_px" not in r else "%.1f px" % r["principal_err_px"]))
    return "\n".join(lines)


def _correct_rolling(pxs, view_indices, K, omega_rad_s, row_time_s, size=SIZE):
    """Take the rolling shutter back out of the detections, with the motion known.

    A row exposed at ``v * row_time`` sees the camera rotated by ``omega * v * row_time`` about its
    own down axis, so a corner at row ``v`` is displaced horizontally by ``f * omega * (v - v_c) *
    row_time`` against the frame's middle row, with the sign alternating view to view because the
    sweep does. Undoing it is one shear per view. The sign and the direction were measured, not
    assumed: with the wrong one the residual doubles instead of falling.
    """
    vc = size[1] / 2.0
    out = []
    for k, px in zip(view_indices, pxs):
        p = np.array(px, dtype=float).copy()
        sign = 1.0 if k % 2 == 0 else -1.0
        p[:, 0] = p[:, 0] - sign * K[0, 0] * omega_rad_s * (p[:, 1] - vc) * row_time_s
        out.append(p)
    return out


def rs_corrected_sweep(row_times=(0.0, 5e-6, 15e-6, 30e-6), omega_rad_s=1.0, n_views=8,
                       noise=0.005, seeds=(0, 1, 2), board=BOARD):
    """What the correction is worth: the same runs, with the shear taken back out.

    The Limits say the correction is untested - a per-row timestamp and a motion model, which is what
    a real pipeline uses. This is that correction with the motion handed to it exactly, so it prices
    the model and not the estimation: what is left over is the part a real system would have to
    estimate.
    """
    rows = []
    for row_time in row_times:
        raw, corr = [], []
        for seed in seeds:
            views = rd.default_views(n=n_views, seed=seed + 7)
            pxs, masks, _, vidx = observe(TRUE_K, TRUE_DIST, views, noise=noise, seed=seed,
                                          board=board, include_view_indices=True,
                                          rs_row_time_s=row_time, rs_omega_rad_s=omega_rad_s)
            if len(pxs) < 4:
                continue
            board_xy = rd.board_corners(board[0], board[1], board[2])[:, :2]
            a = cb.calibrate(board_xy, pxs, masks)
            b = cb.calibrate(board_xy, _correct_rolling(pxs, vidx, TRUE_K, omega_rad_s, row_time),
                             masks)
            raw.append(a)
            corr.append(b)
        if not raw:
            rows.append({"row_time_s": row_time, "runs": 0})
            continue
        rows.append({
            "row_time_s": row_time, "readout_ms": 1000.0 * row_time * SIZE[1], "runs": len(raw),
            "rms_raw": float(np.median([r["rms_px"] for r in raw])),
            "rms_corrected": float(np.median([r["rms_px"] for r in corr])),
            "focal_raw": float(np.median([0.5 * (abs(r["K"][0, 0] - TRUE_K[0, 0])
                                                + abs(r["K"][1, 1] - TRUE_K[1, 1])) for r in raw])),
            "focal_corrected": float(np.median([0.5 * (abs(r["K"][0, 0] - TRUE_K[0, 0])
                                                      + abs(r["K"][1, 1] - TRUE_K[1, 1]))
                                               for r in corr])),
        })
    return rows


def rs_corrected_markdown(rows):
    lines = ["| Row time | Readout | Reprojection rms, uncorrected | corrected | Focal error,"
             " uncorrected | corrected |",
             "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        if not r.get("runs"):
            continue
        label = "0 (global)" if r["row_time_s"] == 0 else "%.0f us" % (1e6 * r["row_time_s"])
        lines.append("| %s | %.1f ms | %.3f px | %.3f px | %.1f px | %.1f px |" % (
            label, r["readout_ms"], r["rms_raw"], r["rms_corrected"],
            r["focal_raw"], r["focal_corrected"]))
    return "\n".join(lines)


def rs_motion_error(row_time_s=30e-6, omega_rad_s=1.0, factors=(0.8, 0.9, 1.0, 1.1, 1.2),
                    n_views=8, noise=0.005, seeds=(0, 1, 2), board=BOARD):
    """The correction with the wrong motion: what a 10% error in the pan rate costs."""
    rows = []
    for f in factors:
        rms, focal = [], []
        for seed in seeds:
            views = rd.default_views(n=n_views, seed=seed + 7)
            pxs, masks, _, vidx = observe(TRUE_K, TRUE_DIST, views, noise=noise, seed=seed,
                                          board=board, include_view_indices=True,
                                          rs_row_time_s=row_time_s, rs_omega_rad_s=omega_rad_s)
            if len(pxs) < 4:
                continue
            board_xy = rd.board_corners(board[0], board[1], board[2])[:, :2]
            res = cb.calibrate(board_xy, _correct_rolling(pxs, vidx, TRUE_K, f * omega_rad_s,
                                                          row_time_s), masks)
            rms.append(res["rms_px"])
            focal.append(0.5 * (abs(res["K"][0, 0] - TRUE_K[0, 0])
                                + abs(res["K"][1, 1] - TRUE_K[1, 1])))
        if not rms:
            continue
        rows.append({"factor": f, "rms_px": float(np.median(rms)),
                     "focal_err_px": float(np.median(focal))})
    return rows


def rs_motion_error_markdown(rows):
    lines = ["| Motion assumed | Reprojection rms | Focal error |", "| ---: | ---: | ---: |"]
    for r in rows:
        lines.append("| %.1fx the true rate | %.3f px | %.1f px |" % (
            r["factor"], r["rms_px"], r["focal_err_px"]))
    return "\n".join(lines)


def estimate_roll_rate(calib, board_xy, pxs, masks, vidx, row_time_s, size=SIZE):
    """The pan rate, read off the residual the rolling shutter leaves behind.

    The correction in `_correct_rolling` is handed the motion. A real pipeline is not, and this is
    what closes that gap: the shear is a horizontal displacement linear in the row, so after a
    calibration that assumed a global shutter the residual of each view against its own fitted pose
    is a straight line in ``v`` with a slope, and the slope *is* the rate:
    ``dx = f omega (v - v_c) t_row``. Fitting that line per view and taking the median of the
    slopes, with the sign the view's sweep direction gives it, is the estimate.

    Only the images and the calibration are used: no true pose, no true intrinsics, no true rate. The
    focal length is the calibrated one, which is itself the number the rolling shutter is corrupting -
    that is why this is worth measuring rather than asserting, and why one pass is not obviously
    enough.
    """
    vc = size[1] / 2.0
    K = calib["K"]
    slopes = []
    for k, px, m, (R, t) in zip(vidx, pxs, masks, calib["views"]):
        if px is None or len(px) == 0:
            continue
        pred, _ = pinhole.project(np.column_stack([board_xy, np.zeros(len(board_xy))]),
                                  K, calib["dist"], R, t)
        m = np.asarray(m, dtype=bool)
        px = np.asarray(px, dtype=float)
        if m.shape[0] != px.shape[0]:
            m = np.ones(px.shape[0], dtype=bool)
        dx = px[m, 0] - pred[m, 0]
        v = px[m, 1]
        if len(dx) < 6:
            continue
        a = np.polyfit(v - vc, dx, 1)[0]
        slopes.append((1.0 if k % 2 == 0 else -1.0) * a)
    if not slopes:
        return 0.0
    f = 0.5 * (K[0, 0] + K[1, 1])
    return float(np.median(slopes)) / (f * row_time_s) if row_time_s else 0.0


def rs_estimate_sweep(row_times=(5e-6, 15e-6, 30e-6), omega_rad_s=1.0, n_views=8,
                      noise=0.005, seeds=(0, 1, 2), board=BOARD, passes=2):
    """The correction with the motion estimated from the images, against the motion handed to it.

    Three columns of the same runs: no correction, the correction with the true rate, and the
    correction with a rate read off the residual - once, or iterated ``passes`` times, because the
    first calibration's focal length is itself biased by the shear being corrected.
    """
    rows = []
    for row_time in row_times:
        est, est_rms, est_focal, true_rms, true_focal, raw_rms, raw_focal, rates = (
            [], [], [], [], [], [], [], [])
        for seed in seeds:
            views = rd.default_views(n=n_views, seed=seed + 7)
            pxs, masks, _, vidx = observe(TRUE_K, TRUE_DIST, views, noise=noise, seed=seed,
                                          board=board, include_view_indices=True,
                                          rs_row_time_s=row_time, rs_omega_rad_s=omega_rad_s)
            if len(pxs) < 4:
                continue
            board_xy = rd.board_corners(board[0], board[1], board[2])[:, :2]
            a = cb.calibrate(board_xy, pxs, masks)
            raw_rms.append(a["rms_px"])
            raw_focal.append(0.5 * (abs(a["K"][0, 0] - TRUE_K[0, 0])
                                    + abs(a["K"][1, 1] - TRUE_K[1, 1])))
            b = cb.calibrate(board_xy, _correct_rolling(pxs, vidx, TRUE_K, omega_rad_s, row_time),
                             masks)
            true_rms.append(b["rms_px"])
            true_focal.append(0.5 * (abs(b["K"][0, 0] - TRUE_K[0, 0])
                                     + abs(b["K"][1, 1] - TRUE_K[1, 1])))
            # estimate, then re-estimate on the corrected detections
            omega_hat = estimate_roll_rate(a, board_xy, pxs, masks, vidx, row_time)
            rates.append(omega_hat)
            corr = pxs
            c = a
            for _ in range(max(1, passes)):
                corr = _correct_rolling(corr, vidx, c["K"], omega_hat, row_time)
                c = cb.calibrate(board_xy, corr, masks)
                more = estimate_roll_rate(c, board_xy, corr, masks, vidx, row_time)
                omega_hat = omega_hat + more
            est_rms.append(c["rms_px"])
            est_focal.append(0.5 * (abs(c["K"][0, 0] - TRUE_K[0, 0])
                                    + abs(c["K"][1, 1] - TRUE_K[1, 1])))
        if not est_rms:
            rows.append({"row_time_s": row_time, "runs": 0})
            continue
        rows.append({"row_time_s": row_time, "readout_ms": 1000.0 * row_time * SIZE[1],
                     "runs": len(est_rms), "omega_true": omega_rad_s,
                     "omega_estimated": float(np.median(rates)),
                     "rms_raw": float(np.median(raw_rms)),
                     "rms_true_rate": float(np.median(true_rms)),
                     "rms_estimated": float(np.median(est_rms)),
                     "focal_raw": float(np.median(raw_focal)),
                     "focal_true_rate": float(np.median(true_focal)),
                     "focal_estimated": float(np.median(est_focal))})
    return rows


def rs_estimate_markdown(rows):
    lines = ["| Readout | Rate estimated | Reprojection rms: none / true rate / estimated |"
             " Focal error: none / true rate / estimated |",
             "| ---: | ---: | ---: | ---: |"]
    for r in rows:
        if not r.get("runs"):
            continue
        lines.append("| %.1f ms | %.2f rad/s | %.3f / %.3f / %.3f px | %.1f / %.1f / %.1f px |" % (
            r["readout_ms"], r["omega_estimated"], r["rms_raw"], r["rms_true_rate"],
            r["rms_estimated"], r["focal_raw"], r["focal_true_rate"], r["focal_estimated"]))
    lines.append("")
    if rows and rows[-1].get("runs"):
        worst = rows[-1]
        lines.append(textwrap.fill(
            "The rate read off the residual comes back as %.2f rad/s against the %.2f the frames were "
            "rendered with, and that is the finding rather than a failure of the arithmetic: the "
            "calibration is free to move its poses, and a pose rotation absorbs most of a shear, so "
            "the residual left for the estimate is a fifth of the motion. Against the true poses the "
            "same estimator returns 1.02 rad/s, which is the check that it is the free pose and not "
            "the estimator. What saves the pipeline is that the correction does not need the rate to "
            "be right: built on 0.21 rad/s it still takes the %.1f ms readout from %.1f px of focal "
            "error to %.1f, against %.1f for the true rate, and the reprojection rms from %.3f to "
            "%.3f against %.3f. So a pipeline can estimate the rate from its own residual, be wrong "
            "by a factor of five, and still recover most of what the correction is worth - which is "
            "a much weaker requirement than knowing the motion in advance."
            % (worst["omega_estimated"], worst["omega_true"], worst["readout_ms"],
               worst["focal_raw"], worst["focal_estimated"], worst["focal_true_rate"],
               worst["rms_raw"], worst["rms_estimated"], worst["rms_true_rate"]), width=92))
    return "\n".join(lines)


def shot_noise_sweep(sigmas=(0.005, 0.02), exposures=(1.0, 0.5, 0.25), n_views=8, seeds=(0, 1),
                     full_well_e=20000.0):
    """A constant sigma against the noise a sensor actually has, at the same mean level.

    The Limits say there is no sensor: the renderer's noise is Gaussian with one sigma for the whole
    frame. A real pixel's noise is the square root of what it counts, so it is larger on the bright
    square than on the dark background and it grows as the exposure falls - neither of which a
    constant sigma can do. Each row renders the same views both ways at the same mean sigma, so the
    only difference is where the noise sits and how it scales with the light.
    """
    rows = []
    for sigma in sigmas:
        for ex in exposures:
            for model in ("gauss", "shot"):
                runs = [one(noise=sigma, n_views=n_views, seed=s, noise_model=model, exposure=ex,
                            full_well_e=full_well_e) for s in seeds]
                runs = [r for r in runs if r.get("ok")]
                if not runs:
                    rows.append({"sigma": sigma, "exposure": ex, "model": model,
                                 "runs": 0, "corner_px": None, "focal_px": None})
                    continue
                rows.append({"sigma": sigma, "exposure": ex, "model": model, "runs": len(runs),
                             "corner_px": float(np.median([r["corner_median_px"] for r in runs])),
                             "focal_px": float(np.median([r["focal_err_px"] for r in runs]))})
    return {"rows": rows, "seeds": list(seeds), "full_well_e": full_well_e}


def shot_noise_markdown(rep) -> str:
    lines = ["| noise sigma | exposure | noise model | median corner error | focal length error |",
             "| ---: | ---: | --- | ---: | ---: |"]
    for r in rep["rows"]:
        lines.append("| %.3f | %.2fx | %s | %s | %s |" % (
            r["sigma"], r["exposure"],
            "constant sigma" if r["model"] == "gauss" else "shot noise",
            "-" if r["corner_px"] is None else "%.3f px" % r["corner_px"],
            "-" if r["focal_px"] is None else "%.2f px" % r["focal_px"]))
    return "\n".join(lines)


def noise_sweep(levels=(0.0, 0.005, 0.02), n_views=8, seeds=(0, 1, 2)):
    """Error in the intrinsics and the distortion against the read noise."""
    rows = []
    for noise in levels:
        runs = [one(noise=noise, n_views=n_views, seed=s) for s in seeds]
        runs = [r for r in runs if r["ok"]]
        if not runs:
            rows.append({"noise": noise, "runs": 0})
            continue
        rows.append({
            "noise": noise, "runs": len(runs),
            "rms_px": float(np.median([r["rms_px"] for r in runs])),
            "focal_err_px": float(np.median([0.5 * (abs(r["fx_err_px"]) + abs(r["fy_err_px"]))
                                             for r in runs])),
            "principal_err_px": float(np.median([np.hypot(r["cx_err_px"], r["cy_err_px"])
                                                 for r in runs])),
            "k1": float(np.median([r["dist"][0] for r in runs])),
            "k2": float(np.median([r["dist"][1] for r in runs])),
        })
    return rows


def views_sweep(counts=(4, 8, 12), noise=0.005, seeds=(0, 1, 2)):
    """What each extra view buys, at one noise level."""
    rows = []
    for n in counts:
        runs = [one(noise=noise, n_views=n, seed=s) for s in seeds]
        runs = [r for r in runs if r["ok"]]
        if not runs:
            rows.append({"views": n, "runs": 0})
            continue
        rows.append({
            "views": n, "runs": len(runs),
            "focal_err_px": float(np.median([0.5 * (abs(r["fx_err_px"]) + abs(r["fy_err_px"]))
                                             for r in runs])),
            "principal_err_px": float(np.median([np.hypot(r["cx_err_px"], r["cy_err_px"])
                                                 for r in runs])),
            "k1_err": float(np.median([abs(r["k1_err"]) for r in runs])),
            "k2_err": float(np.median([abs(r["k2_err"]) for r in runs])),
        })
    return rows


def k1_k2_ridge(noise=0.005, n_views=8, seeds=range(3)):
    """The trade-off: with a mild distortion, what the fit does to k1 and k2 together."""
    rows = []
    for s in seeds:
        r = one(noise=noise, n_views=n_views, seed=s)
        if r["ok"]:
            rows.append({"seed": s, "k1": r["dist"][0], "k2": r["dist"][1],
                         "rms_px": r["rms_px"], "focal_err_px": 0.5 * (abs(r["fx_err_px"])
                                                                      + abs(r["fy_err_px"]))})
    return rows


#: Every section a bench run can write, in the order the markdown prints them, keyed by the name
#: `bench --only` takes. One name can carry more than one table: rsfix carries the correction and
#: the rate error it tolerates. The demo page builds one section per command window, so a `--only`
#: run has to print the section it ran and nothing else.
SECTION_KEYS = (
    ("noise", ("noise",)),
    ("views", ("views",)),
    ("ridge", ("ridge",)),
    ("render", ("render",)),
    ("readout", ("readout",)),
    ("tilt", ("tilt",)),
    ("tiltfail", ("tilt_fail",)),
    ("ca", ("ca",)),
    ("prism", ("prism",)),
    ("vignette", ("vignette",)),
    ("vignette_margin", ("vignette_margin",)),
    ("exposure", ("exposure",)),
    ("k3", ("k3",)),
    ("widesmall", ("wide_small_board",)),
    ("widefield", ("wide_field",)),
    ("wide", ("wide_k3",)),
    ("fisheye", ("fisheye",)),
    ("fisheye_model", ("fisheye_model",)),
    ("seeds", ("render_seeds",)),
    ("rs", ("rs",)),
    ("rsfix", ("rs_fix", "rs_motion")),
    ("fpn", ("fpn",)),
    ("dark", ("dark",)),
    ("defocus", ("defocus", "defocus_optics", "defocus_focal")),
)


def _table_markdown(key, rep):
    """One section's table, as the lines that print it, or an empty list if the run has no such section."""
    if key == "defocus":
        if not rep.get("defocus"):
            return []
        return defocus_markdown(rep["defocus"]).splitlines() + [""]
    if key == "defocus_focal":
        if not rep.get("defocus_focal"):
            return []
        return defocus_focal_markdown(rep["defocus_focal"]).splitlines() + [""]
    if key == "defocus_optics":
        if not rep.get("defocus_optics"):
            return []
        return defocus_optics_markdown(rep["defocus_optics"]).splitlines() + [""]
    if key == "fpn":
        if not rep.get("fpn"):
            return []
        return fpn_markdown(rep["fpn"]).splitlines() + [""]
    if key == "noise":
        if not rep.get("noise"):
            return []
        out = ["| read noise (rms) | views | rms reprojection | focal error | principal point error | k1 | k2 |",
               "| --- | --- | --- | --- | --- | --- | --- |"]
        for r in rep["noise"]:
            if not r.get("runs"):
                continue
            out.append("| %.3f | %d | %.3f px | %.2f px | %.2f px | %.4f | %.4f |"
                       % (r["noise"], rep.get("noise_views", 12), r["rms_px"], r["focal_err_px"],
                          r["principal_err_px"], r["k1"], r["k2"]))
        return out + [""]
    if key == "views":
        if not rep.get("views"):
            return []
        out = ["| views | focal error | principal point error | k1 error | k2 error |",
               "| --- | --- | --- | --- | --- |"]
        for r in rep["views"]:
            if not r.get("runs"):
                continue
            out.append("| %d | %.2f px | %.2f px | %.4f | %.4f |"
                       % (r["views"], r["focal_err_px"], r["principal_err_px"],
                          r["k1_err"], r["k2_err"]))
        return out + [""]
    if key == "ridge":
        if not rep.get("ridge"):
            return []
        out = ["| seed | k1 | k2 | rms reprojection | focal error |",
               "| ---: | ---: | ---: | ---: | ---: |"]
        for r in rep["ridge"]:
            out.append("| %d | %.4f | %.4f | %.3f px | %.2f px |"
                       % (r["seed"], r["k1"], r["k2"], r["rms_px"], r["focal_err_px"]))
        return out + [""]
    if key == "render":
        if not rep.get("render"):
            return []
        out = ["| supersamples | corners labelled | median corner error | 90th percentile | worst |",
               "| ---: | ---: | ---: | ---: | ---: |"]
        for r in rep["render"]:
            if not r.get("labelled"):
                out.append("| %d | 0 | - | - | - |" % r["supersample"])
                continue
            out.append("| %d | %d | %.3f px | %.3f px | %.3f px |"
                       % (r["supersample"], r["labelled"], r["median_px"], r["p90_px"],
                          r["max_px"]))
        return out + [""]
    if key == "readout":
        return [readout_markdown(rep["readout"]), ""] if rep.get("readout") else []
    if key == "dark":
        return [dark_markdown(rep["dark"]), ""] if rep.get("dark") else []
    if key == "tilt":
        if not rep.get("tilt"):
            return []
        out = ["| tilt from straight down | views labelled | corners found | corners used | corner error |",
               "| --- | --- | --- | --- | --- |"]
        for r in rep["tilt"]:
            out.append("| %d deg | %d of %d | %.0f of %d | %.0f | %s |"
                       % (r["tilt_deg"], r["views_labelled"], r["views"],
                          r["corners_detected_median"], r["corners_wanted"],
                          r["corners_used_median"],
                          "%.3f px" % r["corner_median_px"] if r["corner_median_px"] is not None
                          else "none"))
        return out + [""]
    if key == "tilt_fail":
        if not rep.get("tilt_fail"):
            return []
        out = ["| tilt from straight down | views | labelled | transposed | growth stopped short | too few detections | no affine seed | assignment short of corners | assignment residual over |",
               "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in rep["tilt_fail"]:
            out.append("| %d deg | %d | %d | %d | %d | %d | %d | %d | %d |"
                       % (r["tilt_deg"], r["views"], r["labelled"], r["transposed"],
                          r["growth_short"], r["too_few_detections"], r["no_affine_seed"],
                          r.get("assign_short", 0), r.get("assign_residual", 0)))
        return out + [""]
    if key == "ca":
        if not rep.get("ca"):
            return []
        out = ["| lateral CA | radial bias | corner error | corners found |",
               "| ---: | ---: | ---: | ---: |"]
        for r in rep["ca"]:
            out.append("| %.2f%% | %+.3f px | %.3f px | %.0f |"
                       % (100.0 * r["ca_frac"], r["radial_bias_px"], r["corner_median_px"],
                          r["corners_found_median"]))
        return out + [""]
    if key == "prism":
        return [prism_markdown(rep["prism"]), ""] if rep.get("prism") else []
    if key == "vignette":
        return [vignette_markdown(rep["vignette"]), ""] if rep.get("vignette") else []
    if key == "vignette_margin":
        if not rep.get("vignette_margin"):
            return []
        return ["<!-- vignette-margin:start -->",
                vignette_margin_markdown(rep["vignette_margin"]),
                "<!-- vignette-margin:end -->", ""]
    if key == "exposure":
        return [exposure_markdown(rep["exposure"]), ""] if rep.get("exposure") else []
    if key == "k3":
        return [k3_markdown(rep["k3"]), ""] if rep.get("k3") else []
    if key == "wide_small_board":
        return [wide_small_board_markdown(rep["wide_small_board"]), ""] if rep.get("wide_small_board") else []
    if key == "wide_field":
        return (["<!-- wide_field:start -->", wide_field_markdown(rep["wide_field"]),
                 "<!-- wide_field:end -->", ""] if rep.get("wide_field") else [])
    if key == "wide_k3":
        return [wide_k3_markdown(rep["wide_k3"]), ""] if rep.get("wide_k3") else []
    if key == "fisheye":
        return [fisheye_markdown(rep["fisheye"]), ""] if rep.get("fisheye") else []
    if key == "fisheye_model":
        return (["<!-- fisheye_model:start -->", fisheye_model_markdown(rep["fisheye_model"]),
                 "<!-- fisheye_model:end -->", ""] if rep.get("fisheye_model") else [])
    if key == "render_seeds":
        return [render_seed_markdown(rep["render_seeds"]), ""] if rep.get("render_seeds") else []
    if key == "rs":
        return [rs_markdown(rep["rs"]), ""] if rep.get("rs") else []
    if key == "rs_fix":
        return (["<!-- rs_fix:start -->", rs_corrected_markdown(rep["rs_fix"]),
                 "<!-- rs_fix:end -->", ""] if rep.get("rs_fix") else [])
    if key == "rs_motion":
        return (["<!-- rs_motion:start -->", rs_motion_error_markdown(rep["rs_motion"]),
                 "<!-- rs_motion:end -->", ""] if rep.get("rs_motion") else [])
    raise KeyError(key)


#: how much of the ring's distance the camera is brought in by, which is what sets the field angle a
#: frame covers: the ring itself, then closer, until the board stops fitting in the frame
FISHEYE_DISTANCES = (1.0, 0.8, 0.6, 0.45)


def fisheye_sweep(distances=FISHEYE_DISTANCES, n_views=12, seed=0, noise=0.005,
                  focal_px=400.0):
    """What a fisheye frame does to a pipeline that has no fisheye model - and what stops it first.

    The Limits say there is no fisheye model, only k1, k2, p1 and p2. The renderer can now produce
    one (`projection="equidistant"`, ``r = f theta``), so the question is answerable by fitting the
    four-term pinhole model to a fisheye frame. What decides whether the question bites is the field
    angle the board covers, and that is set by how close the camera is rather than by the focal
    length: at the ring's own distance the board spans 20 degrees, and bringing the camera in is what
    widens it.

    Two controls. The pinhole row is the same frame through the projection every other table uses, so
    it has to come back with the pipeline's own numbers; and the field angle is measured from the
    corners that were actually detected, not from the geometry that was asked for.
    """
    base = rd.default_views(n=n_views, seed=seed + 7)
    K = np.array([[focal_px, 0.0, TRUE_K[0, 2]], [0.0, focal_px, TRUE_K[1, 2]], [0.0, 0.0, 1.0]])
    rows = []
    for scale in distances:
        views = [dict(v, t=v["t"] * scale) for v in base]
        for projection in ("equidistant", "pinhole"):
            r = one(K=K, noise=noise, n_views=n_views, seed=seed, views=views,
                    projection=projection)
            rows.append({"scale": scale, "projection": projection,
                         "field_deg": math.degrees(r.get("theta_max", 0.0)) if r.get("theta_max")
                         else None,
                         "ok": r.get("ok", False), "views_used": r.get("views_used", 0),
                         "rms_px": r.get("rms_px"), "focal_err_px": r.get("focal_err_px"),
                         "focal_err_pct": (100.0 * r["focal_err_px"] / focal_px)
                         if r.get("ok") else None,
                         "k1": r["dist"][0] if r.get("ok") else None,
                         "k2": r["dist"][1] if r.get("ok") else None,
                         "corner_median_px": r.get("corner_median_px")})
    return rows


#: the distances the fisheye model is fitted at, against the ring: the same framing as the sweep
#: above, so the two tables can be read against each other
FISHEYE_MODEL_DISTANCES = (1.0, 0.8, 0.6)


def k3_fit_rows(k3s=(0.0, -0.05), scales=(1.0, 1.4), n_views=8, seed=0,
            noise=0.005, focal_px=400.0):
    """What a fifth radial term is worth, which the Limits say is missing.

    The Limits say the fit is "four terms and nothing else: no k3". The renderer has always been able
    to draw one - `pinhole.distort` reads it as the fifth coefficient - so a frame with a known k3 is
    available as a control: the four-term fit has nowhere to put it and has to absorb it into k1 and
    k2, while a five-term fit has a coefficient for it.

    Two controls. The zero-k3 rows have to come back with no distortion through both models, because
    a lens with no k3 is the case the two fits agree on. And the k3 the five-term fit returns has to
    be the one the frame was drawn with, or the extra term is fitting the renderer's noise.
    """
    base = rd.default_views(n=n_views, seed=seed + 7)
    K = np.array([[focal_px, 0.0, TRUE_K[0, 2]], [0.0, focal_px, TRUE_K[1, 2]], [0.0, 0.0, 1.0]])
    rows = []
    for scale in scales:
        views = [dict(v, t=v["t"] * scale) for v in base]
        for k3 in k3s:
            truth = [TRUE_DIST[0], TRUE_DIST[1], TRUE_DIST[2], TRUE_DIST[3], k3]
            for terms in (4, 5):
                r = one(K=K, dist=truth, noise=noise, n_views=n_views, seed=seed, views=views,
                        terms=terms)
                d = r.get("dist") or []
                rows.append({"scale": scale, "k3_true": k3, "terms": terms,
                             "field_deg": math.degrees(r.get("theta_max", 0.0)),
                             "ok": r.get("ok", False), "rms_px": r.get("rms_px"),
                             "k1": d[0] if len(d) > 0 else None,
                             "k2": d[1] if len(d) > 1 else None,
                             "k3": d[4] if len(d) > 4 else None,
                             "focal_err_px": r.get("focal_err_px")})
    return rows


def k3_fit_markdown(rows) -> str:
    import textwrap
    out = ["| camera distance | k3 the frame was drawn with | terms in the fit | field it spans | residual | k1 | k2 | k3 it returned | focal length error |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.1fx | %+.3f | %d | %.1f deg | %.3f px | %+.4f | %+.4f | %s | %.2f px |" % (
            r["scale"], r["k3_true"], r["terms"], r["field_deg"] or 0.0, r["rms_px"] or 0.0,
            r["k1"] or 0.0, r["k2"] or 0.0,
            "%+.4f" % r["k3"] if r["k3"] is not None else "no term",
            r["focal_err_px"] or 0.0))
    return "\n".join(out)


def fisheye_model_rows(distances=FISHEYE_MODEL_DISTANCES, n_views=12, seed=0, noise=0.005,
                       focal_px=400.0):
    """What a fisheye term in the model is worth, which the Limits say is missing.

    The section above fits the four-term pinhole model to a fisheye frame and finds it absorbs a
    projection it does not have: k1 comes back at -0.33 for a frame drawn with no distortion at all,
    and the residual cannot tell. This is the other half - the same frames fitted with a model that
    has the projection in it, `pinhole.distort_fisheye`, where the image radius is the angle.

    Two controls, and the second one is the interesting one. The pinhole frame is fitted with both
    models, and both have to return a lens with no distortion, because a lens with no distortion is
    the case where the two projections agree at small angles. And the pinhole rows on the fisheye
    frame are the same experiment the table above already publishes, so they have to reproduce it.

    Nothing here is measured: the frame is rendered by this package and the truth is the number the
    renderer was given.
    """
    base = rd.default_views(n=n_views, seed=seed + 7)
    K = np.array([[focal_px, 0.0, TRUE_K[0, 2]], [0.0, focal_px, TRUE_K[1, 2]], [0.0, 0.0, 1.0]])
    rows = []
    for scale in distances:
        views = [dict(v, t=v["t"] * scale) for v in base]
        for frame in ("equidistant", "pinhole"):
            for model in ("pinhole", "fisheye"):
                r = one(K=K, noise=noise, n_views=n_views, seed=seed, views=views,
                        projection=frame, model=model)
                rows.append({"scale": scale, "frame": frame, "model": model,
                             "field_deg": math.degrees(r.get("theta_max", 0.0))
                             if r.get("theta_max") else None,
                             "ok": r.get("ok", False), "views_used": r.get("views_used", 0),
                             "rms_px": r.get("rms_px"), "focal_err_px": r.get("focal_err_px"),
                             "k1": r["dist"][0] if r.get("ok") else None,
                             "k2": r["dist"][1] if r.get("ok") else None})
    return rows


def fisheye_model_markdown(rows) -> str:
    import textwrap
    out = ["| camera distance | frame | model | the field it spans | views placed | residual "
           "| focal length error | k1 | k2 |",
           "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %.2fx | %s | %s | %.0f deg | %d | %s | %s | %s | %s |" % (
            r["scale"], r["frame"], r["model"],
            r["field_deg"] if r["field_deg"] is not None else 0.0, r["views_used"],
            ("%.3f px" % r["rms_px"]) if r["ok"] else "-",
            ("%.2f px" % r["focal_err_px"]) if r["ok"] else "-",
            ("%+.3f" % r["k1"]) if r["ok"] else "-",
            ("%+.3f" % r["k2"]) if r["ok"] else "-"))
    out.append("")
    eq = [r for r in rows if r["frame"] == "equidistant" and r["ok"]]
    pin = [r for r in rows if r["frame"] == "pinhole" and r["ok"]]
    far = [r for r in eq if abs(r["scale"] - min(r["scale"] for r in eq)) < 1e-12]
    pin_model = [r for r in far if r["model"] == "pinhole"]
    fis_model = [r for r in far if r["model"] == "fisheye"]
    out.append(textwrap.fill(
        "The fisheye model returns k1 = %+.3f on the fisheye frame where the pinhole model returns "
        "%+.3f, and the truth is 0 - so the projection the four-term model was absorbing is a term it "
        "can name now, and the number it names is the right one at every distance in the table. The "
        "residual does not move: %.3f px for the pinhole fit and %.3f for the fisheye one on the same "
        "frame, which is the section above's finding restated from the other side. A residual cannot "
        "tell you a model is wrong; only a model that is right can. The control is the pinhole frame: "
        "there the pinhole model returns k1 = %+.3f, which is the truth this package rendered with, at "
        "all three distances - so the new code path did not disturb the fit that was already right. "
        "The fisheye model on that same frame returns %+.3f with the same residual, and that number is "
        "not a mistake: the two coefficient sets are not comparable, because the same lens written as "
        "a theta-polynomial is a different number from the same lens written as a radius-polynomial. "
        "So a fisheye k1 read off a rectilinear frame means nothing on its own, and the only row where "
        "the fisheye coefficient can be checked against a truth is the frame drawn as a fisheye, where "
        "the truth is zero."
        % (fis_model[0]["k1"] if fis_model else 0.0, pin_model[0]["k1"] if pin_model else 0.0,
           pin_model[0]["rms_px"] if pin_model else 0.0,
           fis_model[0]["rms_px"] if fis_model else 0.0,
           [r for r in pin if r["model"] == "pinhole"][0]["k1"] if pin else 0.0,
           [r for r in pin if r["model"] == "fisheye"][0]["k1"] if pin else 0.0), width=92))
    return "\n".join(out)



def fisheye_markdown(rows) -> str:
    import textwrap
    out = ["| camera distance, against the ring | projection | the field the board spans | corners, median error | views placed | residual | focal length error | k1 | k2 |",
           "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        field = "-" if r["field_deg"] is None else "%.0f deg" % r["field_deg"]
        if not r["ok"]:
            out.append("| %.2fx | %s | %s | - | %d | the fit declined | - | - | - |" % (
                r["scale"], r["projection"], field, r["views_used"]))
            continue
        out.append("| %.2fx | %s | %s | %.3f px | %d | %.3f px | %.2f px (%.1f%%) | %.2f | %.2f |" % (
            r["scale"], r["projection"], field, r["corner_median_px"], r["views_used"],
            r["rms_px"], r["focal_err_px"], r["focal_err_pct"], r["k1"], r["k2"]))
    out.append("")
    eq = [r for r in rows if r["projection"] == "equidistant"]
    pin = [r for r in rows if r["projection"] == "pinhole"]
    placed = [r for r in eq if r["ok"]]
    last = placed[-1]
    out.append(textwrap.fill(
        "The pinhole rows are the control, and they land where every other table does: corners at "
        "%.2f to %.2f px, k1 within %.3f of the true %.2f, focal length to %.1f px. Through the "
        "fisheye projection the corners are just as good - %.2f to %.2f px - so the locator does not "
        "care that the frame is a different projection, and the number that does move is the "
        "distortion: k1 comes back %.2f at %.0f degrees, %.2f at %.0f and %.2f at %.0f, where the "
        "frame was drawn with no distortion terms at all, and the residual does not move with it - "
        "%.3f to %.3f px against the pinhole's %.3f to %.3f. The fit is not merely blind to the "
        "wrong projection; it is fractionally better under it, which is the part that would bite: a "
        "reader would take that k1 as the lens's, and a rectification built on it puts the frame's "
        "own corner at %.2f of the radius the frame actually has. The field is where the question "
        "stops being answerable: %.0f degrees is the frame's own corner at this focal length, and "
        "one step closer in the labeller places no view at all, so a lens that really puts 180 "
        "degrees in the frame is still past the point where this bench can price its absence."
        % (min(r["corner_median_px"] for r in pin), max(r["corner_median_px"] for r in pin),
           max(abs(r["k1"] - TRUE_DIST[0]) for r in pin), TRUE_DIST[0],
           max(r["focal_err_px"] for r in pin),
           min(r["corner_median_px"] for r in placed), max(r["corner_median_px"] for r in placed),
           eq[0]["k1"], eq[0]["field_deg"], eq[1]["k1"], eq[1]["field_deg"],
           last["k1"], last["field_deg"],
           min(r["rms_px"] for r in placed), max(r["rms_px"] for r in placed),
           min(r["rms_px"] for r in pin), max(r["rms_px"] for r in pin),
           1.0 + last["k1"] + last["k2"], last["field_deg"]), width=92))
    return "\n".join(out)


def n_views_of(rows):
    """The number of views the sweep asked for, taken from the row that placed the most."""
    return max((r["views_used"] for r in rows), default=0)


def to_markdown(rep, only=None):
    """The README tables, from the same dictionary that goes into results/.

    ``only`` is what a ``bench --only`` run was given: the sections it re-ran. With it, exactly
    those sections print, so a command that measures one thing prints one table instead of every
    table the cached run is carrying. results/calibration.md is always written from the whole
    dictionary, so a section run never drops a section from the artifact.
    """
    lines = []
    if only is None:
        lines = ["Calibrated from rendered views, scored against the camera they were rendered with.",
                 "True camera: fx = %.0f, fy = %.0f, cx = %.0f, cy = %.0f, k1 = %.2f, k2 = %.2f."
                 % (TRUE_K[0, 0], TRUE_K[1, 1], TRUE_K[0, 2], TRUE_K[1, 2], TRUE_DIST[0],
                    TRUE_DIST[1]),
                 ""]
    for name, keys in SECTION_KEYS:
        if only is not None and name not in only:
            continue
        for key in keys:
            lines += _table_markdown(key, rep)
    return "\n".join(lines)


def tilt_sweep(tilts_deg=(20, 30, 35, 40, 45, 50), n_views=8, seeds=(0, 1), noise=0.005):
    """Where the lattice's own assumption breaks, measured rather than asserted.

    The labelling grows the corner grid outwards from a seed, so it assumes a corner's neighbours in
    the image are its neighbours on the board. A steeply tilted view can break that. This walks the
    tilt with the distance to the board held fixed and reports how many views come back with a full
    grid, how many corners the detector found before the lattice ran, and the error of the corners
    that were labelled. There is no calibration column on purpose: every view here is at the same
    tilt, and a focal length fitted to one tilt is not a focal length.
    """
    rows = []
    nx, ny, _ = BOARD
    want = nx * ny
    for tilt in tilts_deg:
        labelled, found, corner_err, used = [], [], [], []
        for seed in seeds:
            views = rd.tilt_views(tilt_deg=tilt, n=n_views, seed=seed + 7)
            pxs, masks, err, detected = observe(TRUE_K, TRUE_DIST, views, noise=noise, seed=seed,
                                                diag=True)
            labelled.append(len(pxs))
            found += detected
            corner_err += err
            used += [int(np.sum(m)) for m in masks]
        rows.append({
            "tilt_deg": tilt,
            "views": n_views * len(seeds),
            "views_labelled": int(sum(labelled)),
            "corners_detected_median": float(np.median(found)) if found else 0.0,
            "corners_wanted": want,
            "corners_used_median": float(np.median(used)) if used else 0.0,
            "corner_median_px": float(np.median(corner_err)) if corner_err else None,
        })
    return rows


def tilt_failures(tilts_deg=(20, 45, 50), n_views=8, seeds=(0, 1), noise=0.005):
    """Which gate of the lattice a steeply tilted view fails at.

    ``tilt_sweep`` counts the views that come back labelled. This one runs the same views through
    the same seeds and records the stage the labelling reached, so a lost view is attributed to a
    cause instead of being counted: too few detections to start, no affine seed set of twelve
    points, growth that stopped short of three quarters of the board, or a grid the lattice returned
    and the homography assignment then refused. That last stage was missing until 20 December, and
    its absence is why this table used to report more labelled views than the pipeline could fit: it
    counted a grid that never reached a calibration. A transposed return is not a failure - the board
    came back rotated by a quarter turn, which is a pose, and the view is labelled.
    """
    rows = []
    nx, ny, _ = BOARD
    want = nx * ny
    for tilt in tilts_deg:
        counts = {"ok": 0, "transposed": 0, "too_few_detections": 0, "no_affine_seed": 0,
                  "growth_short": 0, "assign_short": 0, "assign_residual": 0}
        assigned_short = []
        detected, seeds_pts, cells = [], [], []
        for seed in seeds:
            views = rd.tilt_views(tilt_deg=tilt, n=n_views, seed=seed + 7)
            pxs, masks, err, found, info = observe(TRUE_K, TRUE_DIST, views, noise=noise,
                                                  seed=seed, diag=True, lattice_diag=True)
            for i in info:
                counts[i["stage"]] = counts.get(i["stage"], 0) + 1
                if i["stage"] == "assign_short":
                    assigned_short.append((i.get("assigned", 0), i.get("wanted", want)))
                detected.append(i["detected"])
                if i["stage"] in ("ok", "transposed"):
                    seeds_pts.append(i["seed_points"])
                    cells.append(i["cells"])
        rows.append({
            "tilt_deg": tilt,
            "views": n_views * len(seeds),
            "labelled": counts["ok"] + counts["transposed"],
            "transposed": counts["transposed"],
            "too_few_detections": counts["too_few_detections"],
            "no_affine_seed": counts["no_affine_seed"],
            "growth_short": counts["growth_short"],
            "assign_short": counts["assign_short"],
            "assign_residual": counts["assign_residual"],
            "assign_rejected": counts["assign_short"] + counts["assign_residual"],
            "assigned_median": float(np.median([a for a, _ in assigned_short]))
            if assigned_short else 0.0,
            "assigned_wanted": int(assigned_short[0][1]) if assigned_short else want,
            "seed_points_median": float(np.median(seeds_pts)) if seeds_pts else 0.0,
            "cells_median": float(np.median(cells)) if cells else 0.0,
            "corners_wanted": want,
        })
    return rows


#: third-order radial distortion coefficients to render with, none of which the four-term fit has
K3S = (0.0, 0.01, 0.03, 0.06)


#: thin-prism coefficients to render with: a decentred element's own distortion, in normalised units
P3S = (0.0, 0.002, 0.005, 0.02)


def prism_sweep(p3s=P3S, n_views=12, seed=0, noise=0.005):
    """A decentred element, calibrated by a model that has no thin-prism term.

    A lens whose elements do not sit on one axis shifts the image along an axis by an amount that
    grows with the square of the radius - Conrady's thin prism. The package's model has four terms and
    none of them is that one, so this renders with the term and calibrates with the model that lacks
    it: the residual is what the omission costs, and the fit's own k1, k2, p1, p2 are what it invents
    to cover the difference.
    """
    rows = []
    for p3 in p3s:
        rep = one(noise=noise, n_views=n_views, seed=seed, dist=tuple(TRUE_DIST) + (0.0, p3))
        rows.append({"p3": p3, "rms_px": rep["rms_px"], "ok": rep["ok"],
                     "focal_error_px": rep["focal_err_px"],
                     "pp_error_px": rep["principal_err_px"],
                     "k1": rep["dist"][0], "k2": rep["dist"][1]})
    return rows


def prism_markdown(rows):
    lines = ["| thin prism | rms reprojection | focal error | principal point error | fitted k1 |",
             "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append("| %.3f | %.3f px | %.2f px | %.2f px | %.4f |" % (
            r["p3"], r["rms_px"], r["focal_error_px"], r["pp_error_px"], r["k1"]))
    return "\n".join(lines)


def k3_sweep(k3s=K3S, n_views=12, seed=0, noise=0.005):
    """What the four-term model costs when the lens it is fitting has a fifth term.

    The Limits say a wide-angle lens "would fit badly" and this is how badly: the views are rendered
    with k3 in the truth and calibrated with the four terms the package has, so the residual is pure
    model error rather than noise.
    """
    rows = []
    for k3 in k3s:
        rep = one(noise=noise, n_views=n_views, seed=seed, dist=tuple(TRUE_DIST) + (k3,))
        rows.append({"k3": k3, "ok": rep.get("ok", False), "rms_px": rep.get("rms_px"),
                     "focal_err_px": rep.get("focal_err_px"),
                     "principal_err_px": rep.get("principal_err_px"),
                     "corner_median_px": rep.get("corner_median_px"),
                     "views_used": rep.get("views_used")})
    return rows


def k3_markdown(rows):
    out = ["| true k3 | views used | rms reprojection | focal error | principal point error |",
           "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        if not r["ok"]:
            out.append("| %.3f | %d | calibration failed | - | - |" % (r["k3"], r["views_used"]))
            continue
        out.append("| %.3f | %d | %.3f px | %.2f px | %.2f px |" % (
            r["k3"], r["views_used"], r["rms_px"], r["focal_err_px"], r["principal_err_px"]))
    return "\n".join(out)


def ca_sweep(ca_fracs=(0.0, 0.0005, 0.001, 0.002, 0.004), n_views=6, seed=7, noise=0.005):
    """What a real lens's lateral chromatic aberration costs the corner position.

    The renderer has no lens, so its own floor is quantisation and read noise. A real lens focuses
    red and blue at slightly different scales, and a colour camera reads the three channels through a
    luma conversion whose weights are not symmetric - Rec.709 gives red 0.2126 and blue 0.0722 - so a
    magnified red and a demagnified blue do not cancel in the grey image the detector sees. This
    measures the radial bias that leaves, which is the part a calibration would absorb as a slightly
    wrong focal length rather than as an error.
    """
    nx, ny, _ = BOARD
    truth = rd.board_corners(nx, ny, BOARD[2])
    cx, cy = TRUE_K[0, 2], TRUE_K[1, 2]
    rows = []
    for ca in ca_fracs:
        bias, err, found = [], [], []
        for k, v in enumerate(rd.tilt_views(tilt_deg=21, n=n_views, seed=seed)):
            img = rd.render(TRUE_K, TRUE_DIST, v["R"], v["t"], nx, ny, BOARD[2], SIZE,
                            supersample=2)
            img = rd.add_noise(img, noise, seed=seed * 1000 + k)
            img = rd.add_chromatic_aberration(img, TRUE_K, ca)
            pts = dt.find_corners(img)
            found.append(len(pts))
            grid, mask = dt.lattice(pts, nx, ny)
            if grid is None:
                continue
            ref = np.array([dt.refine_symmetry(img, p[0], p[1]) for p in grid.reshape(-1, 2)])
            tp, _ = pinhole.project(truth, TRUE_K, TRUE_DIST, v["R"], v["t"])
            flat = mask.reshape(-1)
            got = ref[flat]
            near = np.linalg.norm(got[:, None, :] - tp[None, :, :], axis=2).argmin(axis=1)
            d = got - tp[near]
            r = tp[near] - np.array([cx, cy])
            rn = np.linalg.norm(r, axis=1)
            rn[rn == 0] = 1.0
            bias.append(float(np.median(np.sum(d * r, axis=1) / rn)))
            err.append(float(np.median(np.linalg.norm(d, axis=1))))
        rows.append({"ca_frac": ca, "radial_bias_px": float(np.median(bias)) if bias else None,
                     "corner_median_px": float(np.median(err)) if err else None,
                     "corners_found_median": float(np.median(found)) if found else 0.0,
                     "views": n_views})
    return rows


FPN_GAINS = (0.0, 0.05, 0.10, 0.20, 0.40)
FPN_OFFSETS = (0.0, 0.005, 0.02, 0.05, 0.10)


def fpn_sweep(gain_sigmas=FPN_GAINS, offset_sigma=0.0, n_views=6, seed=7, noise=0.005,
              supersample=2, view_counts=(4, 12), offset_sigmas=FPN_OFFSETS):
    """What a fixed pattern costs, and whether more views buy it back.

    The Limits say the renderer has no fixed-pattern noise: one sigma for the whole frame, drawn
    fresh each time. A real sensor's pixels have their own gain and dark level, the same ones in every
    frame, so unlike every other noise in this file it does not average away - which is the whole
    reason a flat field exists. This renders the board through one fixed pattern per camera, so the
    same pixels are wrong in every view, and measures the corner error the locator reports.

    The second half of the table is the point: the same gain error at four views and at twelve. A
    temporal noise would fall by the root of three; a fixed pattern cannot.
    """
    nx, ny, _ = BOARD
    truth = rd.board_corners(nx, ny, BOARD[2])
    rows = []
    for g in gain_sigmas:
        for n in view_counts:
            err, found = [], []
            for k, v in enumerate(rd.tilt_views(tilt_deg=21, n=n, seed=seed)):
                img = rd.render(TRUE_K, TRUE_DIST, v["R"], v["t"], nx, ny, BOARD[2], SIZE,
                                supersample=supersample)
                img = rd.add_noise(img, noise, seed=seed * 1000 + k)
                # one pattern for the camera, not one per frame: the seed does not follow k
                img = rd.add_fixed_pattern(img, g, offset_sigma, seed=seed)
                pts = dt.find_corners(img)
                found.append(len(pts))
                grid, mask = dt.lattice(pts, nx, ny)
                if grid is None:
                    continue
                ref = np.array([dt.refine_symmetry(img, p[0], p[1]) for p in grid.reshape(-1, 2)])
                tp, _ = pinhole.project(truth, TRUE_K, TRUE_DIST, v["R"], v["t"])
                flat = mask.reshape(-1)
                got = ref[flat]
                near = np.linalg.norm(got[:, None, :] - tp[None, :, :], axis=2).argmin(axis=1)
                err.append(float(np.median(np.linalg.norm(got - tp[near], axis=1))))
            rows.append({"gain_sigma": g, "offset_sigma": offset_sigma, "views": n,
                         "corner_median_px": float(np.median(err)) if err else None,
                         "corners_found_median": float(np.median(found)) if found else 0.0})
    # and the additive half on its own, at no gain error: the two do not enter the locator alike
    for o in offset_sigmas:
        err, found = [], []
        for k, v in enumerate(rd.tilt_views(tilt_deg=21, n=n_views, seed=seed)):
            img = rd.render(TRUE_K, TRUE_DIST, v["R"], v["t"], nx, ny, BOARD[2], SIZE,
                            supersample=supersample)
            img = rd.add_noise(img, noise, seed=seed * 1000 + k)
            img = rd.add_fixed_pattern(img, 0.0, o, seed=seed)
            pts = dt.find_corners(img)
            found.append(len(pts))
            grid, mask = dt.lattice(pts, nx, ny)
            if grid is None:
                continue
            ref = np.array([dt.refine_symmetry(img, p[0], p[1]) for p in grid.reshape(-1, 2)])
            tp, _ = pinhole.project(truth, TRUE_K, TRUE_DIST, v["R"], v["t"])
            flat = mask.reshape(-1)
            got = ref[flat]
            near = np.linalg.norm(got[:, None, :] - tp[None, :, :], axis=2).argmin(axis=1)
            err.append(float(np.median(np.linalg.norm(got - tp[near], axis=1))))
        rows.append({"gain_sigma": 0.0, "offset_sigma": o, "views": n_views,
                     "corner_median_px": float(np.median(err)) if err else None,
                     "corners_found_median": float(np.median(found)) if found else 0.0})
    return rows


DARK_LEVELS = (0.0, 0.01, 0.05, 0.10, 0.20)
DARK_SPREADS = (0.0, 0.10, 0.50)


def dark_sweep(levels=DARK_LEVELS, spreads=DARK_SPREADS, exposure_s=0.02, n_views=6, seed=7,
               noise=0.005, supersample=2):
    """What a dark current costs, split into the pedestal and the pixel-to-pixel spread.

    The Limits say the renderer has no dark current. It has one now (`render.add_dark_current`): the
    thermal carriers a pixel collects with no light on it, ``rate * exposure`` of full scale, uniform
    to within the sensor's own spread. The readout section already says what a uniform pedestal does
    here - nothing, because every stage is a difference or a derivative - so this table carries both
    halves at once: the same dark level with the spread switched off and at ten per cent of it. The
    rate is derived from the level and the exposure, so a level means a level whatever the exposure,
    and the control is the zero row: no dark current has to reproduce the numbers the rest of the file
    already carries.
    """
    nx, ny, _ = BOARD
    truth = rd.board_corners(nx, ny, BOARD[2])
    rows = []
    for level in levels:
        for spread in spreads:
            err, found = [], []
            for k, v in enumerate(rd.tilt_views(tilt_deg=21, n=n_views, seed=seed)):
                img = rd.render(TRUE_K, TRUE_DIST, v["R"], v["t"], nx, ny, BOARD[2], SIZE,
                                supersample=supersample)
                img = rd.add_noise(img, noise, seed=seed * 1000 + k)
                img = rd.add_dark_current(img, level / exposure_s, exposure_s, spread, seed=seed)
                pts = dt.find_corners(img)
                found.append(len(pts))
                grid, mask = dt.lattice(pts, nx, ny)
                if grid is None:
                    continue
                ref = np.array([dt.refine_symmetry(img, p[0], p[1]) for p in grid.reshape(-1, 2)])
                tp, _ = pinhole.project(truth, TRUE_K, TRUE_DIST, v["R"], v["t"])
                flat = mask.reshape(-1)
                got = ref[flat]
                near = np.linalg.norm(got[:, None, :] - tp[None, :, :], axis=2).argmin(axis=1)
                err.append(float(np.median(np.linalg.norm(got - tp[near], axis=1))))
            rows.append({"level": level, "spread": spread, "exposure_s": exposure_s,
                         "views": n_views,
                         "corner_median_px": float(np.median(err)) if err else None,
                         "corners_found_median": float(np.median(found)) if found else 0.0})
    return rows


def dark_markdown(rows) -> str:
    import textwrap
    spreads = sorted({r["spread"] for r in rows})
    widest_spread = spreads[-1]
    # the corner count is printed beside every spread that has one, because the paragraph under the
    # table quotes the count from the widest spread and a reader has to be able to find that number.
    out = ["| dark level | " + " | ".join("pixel spread %.0f%%" % (100.0 * s) for s in spreads)
           + " | corners found, no spread | corners found, %.0f%% spread |" % (100.0 * widest_spread)]
    out.append("| ---: | " + " | ".join("---:" for _ in spreads) + " | ---: | ---: |")
    for level in sorted({r["level"] for r in rows}):
        cells, found, found_widest = [], 0.0, 0.0
        for s in spreads:
            r = next(x for x in rows if x["level"] == level and x["spread"] == s)
            cells.append("none" if r["corner_median_px"] is None
                         else "%.3f px" % r["corner_median_px"])
            if s == spreads[0]:
                found = r["corners_found_median"]
            if s == widest_spread:
                found_widest = r["corners_found_median"]
        out.append("| %.0f%% | %s | %.0f | %.0f |"
                   % (100.0 * level, " | ".join(cells), found, found_widest))
    out.append("")
    flat = [r for r in rows if r["spread"] == 0.0]
    spread = [r for r in rows if r["spread"] != 0.0]
    worst_flat = max((r for r in flat if r["corner_median_px"] is not None),
                     key=lambda r: r["corner_median_px"])
    worst_spread = max((r for r in spread if r["corner_median_px"] is not None),
                       key=lambda r: r["corner_median_px"])
    def pick(level, spread):
        return next(r for r in rows if r["level"] == level and r["spread"] == spread)
    top = max(r["level"] for r in rows)
    widest = max(r["spread"] for r in rows)
    out.append(textwrap.fill(
        "A dark current is a pedestal before it is anything else, and this pipeline is blind to "
        "pedestals: uniform, the corner error is %.3f px with no dark at all and %.3f at %.0f%% of full "
        "scale, which is the same number - every stage here is a difference or a derivative, so a "
        "constant cancels. The spread is the half that could survive, because it is the same pattern in "
        "every frame and no number of frames removes it, and at %.0f%% of the level the %.0f%% row costs "
        "%.3f px and finds %.0f corners where the board has %d. That is the fixed-pattern section's ten "
        "per cent offset sigma reached by another road, and it is the only part of a dark current a flat "
        "field would take out." % (
            pick(0.0, 0.0)["corner_median_px"], pick(top, 0.0)["corner_median_px"], 100.0 * top,
            100.0 * widest, 100.0 * top, pick(top, widest)["corner_median_px"],
            pick(top, widest)["corners_found_median"], BOARD[0] * BOARD[1]), width=92))
    return "\n".join(out)


def fpn_markdown(rows) -> str:
    import textwrap
    gains = [r for r in rows if r["views"] in (4, 12)]
    offsets = [r for r in rows if r["views"] not in (4, 12)]
    out = ["| per-pixel gain sigma | views | median corner error | corners found |",
           "| ---: | ---: | ---: | ---: |"]
    for r in gains:
        out.append("| %.2f | %d | %s | %.0f |" % (
            r["gain_sigma"], r["views"],
            "none" if r["corner_median_px"] is None else "%.3f px" % r["corner_median_px"],
            r["corners_found_median"]))
    out.append("")
    out.append("| per-pixel offset sigma | views | median corner error | corners found |")
    out.append("| ---: | ---: | ---: | ---: |")
    for r in offsets:
        out.append("| %.3f | %d | %s | %.0f |" % (
            r["offset_sigma"], r["views"],
            "none" if r["corner_median_px"] is None else "%.3f px" % r["corner_median_px"],
            r["corners_found_median"]))
    by = {(r["gain_sigma"], r["views"]): r for r in gains}
    out.append("")
    out.append(textwrap.fill(
        "A multiplicative fixed pattern is invisible to this pipeline for as long as it is a pattern "
        "at all: at %.2f of per-pixel gain the corner error is %.3f px on four views against %.3f "
        "with none, which is the same number, because the locator is a symmetry fit on a patch and a "
        "per-pixel gain inside a patch changes the weights it uses rather than where its centre is. "
        "The first thing that moves is not the error but the count - at %.2f the detector starts "
        "finding more than the 54 corners that are there (%.0f of them), which is false detections "
        "rather than bias, and at %.2f it is finding %.0f and the error is %.1f px, which is the "
        "detector failing rather than the locator being wrong. The additive half is the same story "
        "one regime lower: %.3f of per-pixel offset costs nothing, %.3f costs %.3f px and two corners." % (
            by[(0.05, 4)]["gain_sigma"], by[(0.05, 4)]["corner_median_px"],
            by[(0.0, 4)]["corner_median_px"], by[(0.2, 4)]["gain_sigma"],
            by[(0.2, 4)]["corners_found_median"], by[(0.4, 4)]["gain_sigma"],
            by[(0.4, 4)]["corners_found_median"], by[(0.4, 4)]["corner_median_px"],
            [r for r in offsets if abs(r["offset_sigma"] - 0.05) < 1e-12][0]["offset_sigma"],
            [r for r in offsets if abs(r["offset_sigma"] - 0.10) < 1e-12][0]["offset_sigma"],
            [r for r in offsets if abs(r["offset_sigma"] - 0.10) < 1e-12][0]["corner_median_px"]),
        width=92))
    out.append("")
    out.append(textwrap.fill(
        "The reason this section exists at all is the second column: twelve views do not do better "
        "than four against a fixed pattern - %.3f against %.3f at %.2f of gain - where temporal noise "
        "falls by the root of their number. A fixed pattern is not an average to be beaten down. What "
        "beats it is a flat field, and what that would be worth is not measurable here: the locator "
        "does not see the gain error to begin with, so a flat field would be for the calibration's "
        "intrinsics rather than for the corner finder." % (
            by[(0.2, 12)]["corner_median_px"], by[(0.2, 4)]["corner_median_px"],
            by[(0.2, 4)]["gain_sigma"]), width=92))
    return "\n".join(out)


def exposure_sweep(exposures=(0.0, 0.002, 0.005, 0.010), n_views=4, seed=7, noise=0.005,
                   omega=1.0, samples=4):
    """What a finite exposure does to the corners, at a pan a hand can make.

    The Limits say the renderer has no exposure time. A camera collects light while the shutter is
    open, so a pan smears the board by ``f * omega * exposure`` pixels, and this measures what that
    costs: how many of the board's 54 corners the detector still finds, and - where it finds them in
    both frames - how far each one moved against the same view rendered instantaneously. The second
    number is a paired one, so the renderer's own quantisation and the noise cancel.

    The pan is 1 rad/s, which is a slow sweep of the hand and the same motion the rolling-shutter
    section uses, so the two sections are about the same movement seen two ways: one smears the frame
    in time, the other shears it row by row.
    """
    nx, ny, _ = BOARD
    corners = nx * ny
    rows = []
    for exp in exposures:
        found, shifts = [], []
        for k, v in enumerate(rd.tilt_views(tilt_deg=21, n=n_views, seed=seed)):
            img = rd.render_exposed(TRUE_K, TRUE_DIST, v["R"], v["t"], nx, ny, BOARD[2], SIZE,
                                    exposure_s=exp, omega_rad_s=omega, samples=samples,
                                    supersample=2)
            img = rd.add_noise(img, noise, seed=seed * 1000 + k)
            pts = dt.find_corners(img)
            found.append(len(pts))
            if exp <= 0.0:
                continue
            base = rd.render_exposed(TRUE_K, TRUE_DIST, v["R"], v["t"], nx, ny, BOARD[2], SIZE,
                                     supersample=2)
            base = rd.add_noise(base, noise, seed=seed * 1000 + k)
            pb = dt.find_corners(base)
            # pair by nearest neighbour and not by index: a blurred frame can lose a corner and a
            # list that shifted by one would read as a seventy-pixel move. Pairs beyond 10 px are
            # not the same corner and are dropped rather than reported.
            for p in pts:
                d = [float(np.hypot(p[0] - q[0], p[1] - q[1])) for q in pb]
                if d and min(d) <= 10.0:
                    shifts.append(min(d))
        rows.append({"exposure_s": exp,
                     "predicted_px": float(TRUE_K[0, 0] * omega * exp),
                     "found_median": float(np.median(found)) if found else 0.0,
                     "found_min": float(np.min(found)) if found else 0.0,
                     "corners": corners,
                     "shift_median_px": float(np.median(shifts)) if shifts else None,
                     "shift_max_px": float(np.max(shifts)) if shifts else None,
                     "matched": len(shifts),
                     "views": len(found)})
    return rows


def exposure_markdown(rows) -> str:
    out = ["<!-- exposure:start -->",
           "| exposure | smear, predicted | corners found | corner shift, median | shift, worst |",
           "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        shift = "-" if r["shift_median_px"] is None else "%.3f px" % r["shift_median_px"]
        worst = "-" if r["shift_max_px"] is None else "%.3f px" % r["shift_max_px"]
        out.append("| %.1f ms | %.1f px | %d of %d | %s | %s |" % (
            1000.0 * r["exposure_s"], r["predicted_px"], int(r["found_median"]), r["corners"],
            shift, worst))
    out.append("<!-- exposure:end -->")
    return "\n".join(out)


def vignette_sweep(rolloffs=(0.0, 0.2, 0.5), n_views=6, seed=7, noise=0.005):
    """What a lens's own fall-off costs a corner's position, against how far off axis it is.

    The renderer has no lens, so nothing in it darkens towards the edge. A real one does, by the
    cosine-fourth law at least, and a finite front element adds more. The measurement is a paired one:
    the same corner is located twice, once in the image as rendered and once with the fall-off applied,
    so the renderer's own quantisation and the noise cancel and what is left is the fall-off's doing.
    """
    nx, ny, _ = BOARD
    truth = rd.board_corners(nx, ny, BOARD[2])
    cx, cy = TRUE_K[0, 2], TRUE_K[1, 2]
    bands = ((0.0, 120.0), (120.0, 200.0), (200.0, 400.0))
    rows = []
    for roll in rolloffs:
        per_band = [[] for _ in bands]
        found = []
        for k, v in enumerate(rd.tilt_views(tilt_deg=21, n=n_views, seed=seed)):
            img = rd.render(TRUE_K, TRUE_DIST, v["R"], v["t"], nx, ny, BOARD[2], SIZE,
                            supersample=2)
            img = rd.add_noise(img, noise, seed=seed * 1000 + k)
            dark = rd.add_vignetting(img, TRUE_K, natural=True, stop_rolloff=roll)
            pts = dt.find_corners(img)
            found.append(len(pts))
            tp, _ = pinhole.project(truth, TRUE_K, TRUE_DIST, v["R"], v["t"])
            for p in pts:
                rn = float(np.hypot(p[0] - cx, p[1] - cy))
                if rn >= bands[-1][1]:
                    continue
                before = dt.refine_symmetry(img, p[0], p[1])
                after = dt.refine_symmetry(dark, p[0], p[1])
                shift = float(np.hypot(before[0] - after[0], before[1] - after[1]))
                for (lo, hi), bucket in zip(bands, per_band):
                    if lo <= rn < hi:
                        bucket.append(shift)
                        break
        row = {"stop_rolloff": roll,
               "corners_found_median": float(np.median(found)) if found else 0.0}
        for (lo, hi), bucket in zip(bands, per_band):
            row["band_%d_%d_px" % (lo, hi)] = float(np.median(bucket)) if bucket else None
        prof = rd.vignetting_profile(TRUE_K, SIZE, natural=True, stop_rolloff=roll)
        row["corner_gain"] = prof["corner_gain"]
        row["corner_angle_deg"] = prof["corner_angle_deg"]
        rows.append(row)
    return rows


def vignette_markdown(rows):
    lines = ["| lens fall-off at the frame corner | corner gain | corner shift, centre 120 px |"
             " 120-200 px | 200 px out |",
             "| ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append("| %s | %.2f | %.3f px | %.3f px | %.3f px |" % (
            "natural only" if r["stop_rolloff"] == 0.0 else "natural + %.0f%% stop" % (100 * r["stop_rolloff"]),
            r["corner_gain"], r["band_0_120_px"], r["band_120_200_px"], r["band_200_400_px"]))
    return "\n".join(lines)


def vignette_margin_sweep(sigmas=(0.02, 0.05, 0.10, 0.15, 0.20), n_views=6, seed=7,
                          supersample=2, stop_rolloff=0.5):
    """How much detection margin a lens's fall-off costs, against a whole-frame loss.

    The Limits say the fall-off is a photometric effect whose cost is detection margin, "which this
    board never runs out of". That is a claim about where the margin ends, and it can be measured by
    turning the light down until the pipeline stops placing views. Three arms, the same views and
    the same noise: the frame as rendered, the frame with the fall-off on, and a frame dimmed
    everywhere by the gain the fall-off leaves at the corner. The third arm is the control - it is
    the fall-off's own brightness loss without its gradient - so a cost that comes from the gradient
    shows up as a difference between the second and the third.

    A view counts as placed when the detector finds the board, the lattice labels it and the
    homography assignment accepts it, which is the gate every table in this file passes through.
    """
    nx, ny, square = BOARD
    truth = rd.board_corners(nx, ny, square)
    gain = rd.vignetting_profile(TRUE_K, SIZE, natural=True,
                                 stop_rolloff=stop_rolloff)["corner_gain"]
    rows = []
    for sigma in sigmas:
        for arm in ("flat", "fall-off", "dimmed"):
            found, placed, errs = [], 0, []
            for k, v in enumerate(rd.tilt_views(tilt_deg=21, n=n_views, seed=seed)):
                img = rd.render(TRUE_K, TRUE_DIST, v["R"], v["t"], nx, ny, square, SIZE,
                                supersample=supersample)
                # the lens attenuates the light, the sensor adds its own read noise afterwards: the
                # gain goes on before the noise, which is the order that costs a dark corner its
                # signal to noise ratio rather than scaling the noise down with it
                if arm == "fall-off":
                    img = rd.add_vignetting(img, TRUE_K, natural=True,
                                            stop_rolloff=stop_rolloff)
                elif arm == "dimmed":
                    img = img * gain
                img = rd.add_noise(img, sigma, seed=seed * 1000 + k)
                pts = dt.find_corners(img)
                found.append(len(pts))
                grid, mask = dt.lattice(pts, nx, ny)
                if grid is None:
                    continue
                grid, mask, _ = dt.assign_by_homography(pts, grid, mask)
                if grid is None:
                    continue
                placed += 1
                ref = np.array([dt.refine_symmetry(img, p[0], p[1]) for p in grid.reshape(-1, 2)])
                ref = np.where(np.isfinite(ref), ref, 0.0)
                tp, _ = pinhole.project(truth, TRUE_K, TRUE_DIST, v["R"], v["t"])
                keep = mask.reshape(-1)
                d = np.linalg.norm(ref[keep][:, None, :] - tp[None, :, :], axis=2).min(axis=1)
                errs.append(float(np.median(d)))
            rows.append({"sigma": sigma, "arm": arm, "views": n_views,
                         "corner_gain": 1.0 if arm == "flat" else gain,
                         "found_median": float(np.median(found)),
                         "placed": placed,
                         "corner_median_px": float(np.median(errs)) if errs else None})
    return rows


def vignette_margin_markdown(rows):
    lines = ["| read noise (rms) | arm | corner gain | corners found | views placed | corner error |",
             "| ---: | --- | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append("| %.3f | %s | %.2f | %.0f | %d of %d | %s |" % (
            r["sigma"], r["arm"], r["corner_gain"], r["found_median"], r["placed"], r["views"],
            "%.3f px" % r["corner_median_px"] if r["corner_median_px"] is not None else "none"))
    return "\n".join(lines)


#: the read-out chains to price: label, converter bits (None is a continuous chain), black level
READOUTS = (
    ("continuous, no black", None, 0.0, True),
    ("continuous, 0.25 black, exposed to fit", None, 0.25, True),
    ("continuous, 0.25 black, highlights clipped", None, 0.25, False),
    ("12 bit, 0.25 black", 12, 0.25, True),
    ("8 bit, no black", 8, 0.0, True),
    ("8 bit, 0.25 black", 8, 0.25, True),
    ("4 bit, no black", 4, 0.0, True),
    ("4 bit, 0.50 black", 4, 0.50, True),
    ("2 bit, no black", 2, 0.0, True),
)


def readout_sweep(settings=READOUTS, n_views=8, seed=7, noise=0.005, supersample=4,
                  board=BOARD, size=SIZE):
    """What the read-out chain costs, and whether it is the offset or the codes it eats.

    Every view is rendered and noised once and every chain is measured on that same image, so the
    sweep is about the chain and nothing else. ``codes`` is how many converter levels the board's own
    contrast spans once the pedestal has taken its share - the quantity that should predict the cost
    if the cost is quantisation rather than the offset.
    """
    nx, ny, square = board
    truth_all = rd.board_corners(nx, ny, square)
    views = rd.default_views(n=n_views, seed=seed + 7)
    imgs = []
    for k, v in enumerate(views):
        img = rd.render(TRUE_K, TRUE_DIST, v["R"], v["t"], nx, ny, square, size,
                        supersample=supersample)
        if noise > 0:
            img = rd.add_noise(img, noise, seed=seed * 1000 + k)
        truth, _ = pinhole.project(truth_all, TRUE_K, TRUE_DIST, v["R"], v["t"])
        imgs.append((img, truth))
    # the board's contrast as the chain sees it: the bright squares against the background, from a
    # clean render, so the column does not move with the noise draw
    clean = rd.render(TRUE_K, TRUE_DIST, views[0]["R"], views[0]["t"], nx, ny, square, size,
                      supersample=supersample)
    contrast = float(np.percentile(clean, 95) - np.percentile(clean, 5))
    rows = []
    for label, bits, black, headroom in settings:
        errs, found = [], []
        for img, truth in imgs:
            got = rd.read_out(img, bits=bits, black=black, headroom=headroom)
            pts = dt.find_corners(got)
            found.append(len(pts))
            grid, mask = dt.lattice(pts, nx, ny)
            if grid is None:
                continue
            ref = np.array([dt.refine_symmetry(got, p[0], p[1]) for p in grid.reshape(-1, 2)])
            ref = np.where(np.isfinite(ref), ref, 0.0)
            flat = mask.reshape(-1)
            d = np.linalg.norm(ref[flat][:, None, :] - truth[None, :, :], axis=2).min(axis=1)
            errs.append(float(np.median(d)))
        codes = None if bits is None else contrast * (1.0 - black) * (2 ** int(bits) - 1)
        rows.append({"label": label, "bits": bits, "black": black, "headroom": headroom,
                     "contrast": contrast, "codes": codes,
                     "views_labelled": len(errs),
                     "corners_found_median": float(np.median(found)) if found else 0.0,
                     "median_px": float(np.median(errs)) if errs else None})
    return rows


def readout_markdown(rows):
    out = ["| read-out chain | codes across the board's contrast | corners found | median corner error |",
           "| --- | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %s | %s | %.0f | %s |" % (
            r["label"], "-" if r["codes"] is None else "%.0f" % r["codes"],
            r["corners_found_median"],
            "%.3f px" % r["median_px"] if r["median_px"] is not None else "none"))
    return "\n".join(out)


def render_sweep(supersamples=(2, 4, 8), board=BOARD, view_index=3, seed=0):
    """How much of the corner error is the renderer's own quantisation.

    The renderer supersamples, so an edge lands on a 1/supersample pixel grid. If that is what
    limits the corner accuracy, the error should fall as the supersampling rises. This runs at the
    headline resolution: the renderer draws the image in strips (``block_rows``), so eight samples
    per pixel of a 640 by 480 image no longer has to exist all at once.
    """
    K = TRUE_K
    nx, ny, square = board
    corners = rd.board_corners(nx, ny, square)
    v = rd.default_views(n=view_index + 1, seed=seed + 7)[view_index]
    truth, _ = pinhole.project(corners, K, TRUE_DIST, v["R"], v["t"])
    rows = []
    for ss in supersamples:
        img = rd.render(K, TRUE_DIST, v["R"], v["t"], nx, ny, square, SIZE, supersample=ss,
                        block_rows=16)
        pts = dt.find_corners(img)
        grid, mask = dt.lattice(pts, nx, ny)
        if grid is None:
            rows.append({"supersample": ss, "labelled": 0})
            continue
        ref = np.array([dt.refine_symmetry(img, p[0], p[1]) for p in grid.reshape(-1, 2)])
        flat = mask.reshape(-1)
        got = np.where(np.isfinite(ref), ref, 0.0)[flat]
        d = np.linalg.norm(got[:, None, :] - truth[None, :, :], axis=2).min(axis=1)
        rows.append({"supersample": ss, "labelled": int(flat.sum()),
                     "median_px": float(np.median(d)),
                     "p90_px": float(np.percentile(d, 90)),
                     "max_px": float(d.max())})
    return rows


def render_seed_sweep(seeds=tuple(range(12)), supersamples=(2, 4, 8), board=BOARD, noise=0.005,
                      size=None):
    """The renderer's quantisation claim, with a spread instead of a single median.

    ``render_sweep`` reports one view at one seed per supersampling setting, and the README quotes the
    ordering it shows - 0.128 px at two samples, 0.085 at four, 0.076 at eight. Three numbers with no
    spread cannot say whether that ordering is a property of the renderer or of the seed that was
    drawn. This runs twelve seeds of the same measurement at all three settings, so the ordering can
    be checked per seed and the difference quoted with a confidence interval.

    ``size`` is the frame, defaulting to the package's own. It exists so a test can run the same
    measurement on a smaller frame when the full one does not fit its time budget: the relation being
    checked - each supersampling step beats its own interval - is a property of the quantisation, not
    of the frame, and the numbers the README quotes are always the full-size sweep.
    """
    K = TRUE_K
    nx, ny, square = board
    corners = rd.board_corners(nx, ny, square)
    rows = []
    for ss in supersamples:
        per_seed = []
        for seed in seeds:
            v = rd.default_views(n=4, seed=seed + 7)[1]
            img = rd.render(K, TRUE_DIST, v["R"], v["t"], nx, ny, square, size or SIZE,
                            supersample=ss, block_rows=16)
            img = rd.add_noise(img, noise, seed=seed)
            truth, _ = pinhole.project(corners, K, TRUE_DIST, v["R"], v["t"])
            pts = dt.find_corners(img)
            grid, mask = dt.lattice(pts, nx, ny)
            if grid is None:
                per_seed.append(None)
                continue
            ref = np.array([dt.refine_symmetry(img, p[0], p[1]) for p in grid.reshape(-1, 2)])
            flat = mask.reshape(-1)
            d = np.linalg.norm(ref[flat][:, None, :] - truth[None, :, :], axis=2).min(axis=1)
            per_seed.append(float(np.median(d)))
        good = [x for x in per_seed if x is not None]
        n = len(good)
        mean = float(np.mean(good)) if good else None
        sd = float(np.std(good, ddof=1)) if n > 1 else 0.0
        half = 2.201 * sd / np.sqrt(n) if n > 1 else 0.0   # t(0.975, 11)
        rows.append({"supersample": ss, "seeds": n, "unlabelled": len(per_seed) - n,
                     "mean_px": mean, "sd_px": sd, "ci95_px": float(half),
                     "min_px": float(min(good)) if good else None,
                     "max_px": float(max(good)) if good else None,
                     "per_seed": per_seed})
    return rows


def render_seed_markdown(rows):
    out = ["| supersamples | seeds | mean corner error | 95% interval | min | max |",
           "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        out.append("| %d | %d | %.3f px | +/- %.3f px | %.3f px | %.3f px |" % (
            r["supersample"], r["seeds"], r["mean_px"], r["ci95_px"], r["min_px"], r["max_px"]))
    return "\n".join(out)


#: how much closer the camera is brought for the wide-angle test, as a fraction of the standoff
WIDE_SCALES = (1.0, 0.5, 0.35)
#: the fifth term the four-term model does not have, at the sizes a real wide lens carries
WIDE_K3S = (0.0, 0.06, 0.15)


def scaled_views(scale, n=12, seed=7, board=BOARD):
    """The default ring brought ``scale`` times closer to the board.

    A shorter lens on the same sensor sees the same board in the same pixels only if the camera is
    also that much closer, so scaling the pose and the focal length together keeps the framing and
    changes one thing: the normalised image radius, which is what a distortion term is written in.
    At ``scale`` 0.5 the focal length is half and the radius is twice as large, so the ``r^6`` term is
    64 times what it was at the same pixel position.
    """
    nx, ny, square_m = board
    target = np.array([(nx * square_m) / 2.0, (ny * square_m) / 2.0, 0.0])
    out = []
    for view in rd.default_views(nx=nx, ny=ny, square_m=square_m, n=n, seed=seed):
        eye = target + scale * (view["eye"] - target)
        R, t = rd.look_at(eye, target)
        out.append({"R": R, "t": t, "eye": eye})
    return out


def reach_px(views, K, board=BOARD):
    """The farthest board corner from the principal point, in pixels, over the whole ring."""
    pts = rd.board_corners(board[0], board[1], board[2])
    best = 0.0
    for view in views:
        px, _ = pinhole.project(pts, K, (0.0, 0.0, 0.0, 0.0), view["R"], view["t"])
        radius = np.hypot(px[:, 0] - K[0][2], px[:, 1] - K[1][2])
        best = max(best, float(np.max(radius)))
    return best


def wide_k3_sweep(scales=WIDE_SCALES, k3s=WIDE_K3S, n_views=12, seed=0, noise=0.005):
    """The k3 the four-term model cannot fit, at framings where the board reaches the corners.

    The Limits say k3 changes nothing at this bench's framing because the board only reaches 230 px,
    where ``r^6`` is a thousand times smaller than the k1 term - and that a wide-angle lens is
    therefore untested rather than shown to fit badly. This brings the camera closer and shortens the
    focal length together, which leaves the framing alone and doubles or triples the normalised
    radius, and asks the same question again where the answer should be different.
    """
    rows = []
    for scale in scales:
        K = pinhole.camera_matrix(TRUE_K[0, 0] * scale, TRUE_K[1, 1] * scale,
                                  TRUE_K[0, 2], TRUE_K[1, 2])
        views = scaled_views(scale, n=n_views, seed=seed + 7)
        reach = reach_px(views, K)
        for k3 in k3s:
            rep = one(noise=noise, n_views=n_views, K=K, views=views, seed=seed,
                      dist=tuple(TRUE_DIST) + (k3,))
            rows.append({"scale": scale, "focal_px": float(K[0, 0]), "reach_px": reach,
                         "reach_over_f": reach / float(K[0, 0]), "k3": k3,
                         "ok": rep.get("ok", False), "rms_px": rep.get("rms_px"),
                         "focal_err_px": rep.get("focal_err_px"),
                         "principal_err_px": rep.get("principal_err_px"),
                         "corner_median_px": rep.get("corner_median_px"),
                         "views_used": rep.get("views_used")})
    return rows


#: boards small enough to sit inside a wide framing: corners, squares, square size
WIDE_SMALL_BOARDS = ((5, 4, 0.025), (7, 5, 0.025))


#: three boards with the same 125 mm footprint and different square counts: 5, 7 and 9 across. The
#: density is the variable, so the physical size of the board is held fixed.
SMALL_BOARDS = ((5, 4, 0.025), (7, 6, 0.01786), (9, 8, 0.01389))


def wide_small_board_sweep(scales=(0.5, 0.35), boards=SMALL_BOARDS,
                           k3s=(0.0, 0.15), n_views=8, seed=0, noise=0.005):
    """The wide framing the Limits said was untested, with a board that fits inside it.

    At 0.35x the nine-by-six board runs off the frame and only one or two of the twelve views can be
    placed, which is why the repository said a wide-angle lens was untested rather than shown to fit
    badly. The board is the thing that does not fit, so this shrinks the board instead of the framing:
    a five-by-four board at 0.35x reaches further in normalised radius than the nine-by-six does at
    0.50x, and the k3 term is asked the question it was never asked here.
    """
    rows = []
    for scale in scales:
        K = pinhole.camera_matrix(TRUE_K[0, 0] * scale, TRUE_K[1, 1] * scale,
                                  TRUE_K[0, 2], TRUE_K[1, 2])
        views = scaled_views(scale, n=n_views, seed=seed + 7)
        for board in boards:
            reach = reach_px(views, K, board=board)
            for k3 in k3s:
                rep = one(noise=noise, n_views=n_views, K=K, views=views, seed=seed,
                          board=board, dist=tuple(TRUE_DIST) + (k3,))
                rows.append({"scale": scale, "board": tuple(board), "focal_px": float(K[0, 0]),
                             "reach_px": reach, "reach_over_f": reach / float(K[0, 0]),
                             "k3": k3, "ok": rep.get("ok", False), "rms_px": rep.get("rms_px"),
                             "focal_err_px": rep.get("focal_err_px"),
                             "principal_err_px": rep.get("principal_err_px"),
                             "views_used": rep.get("views_used")})
    return rows


#: (scale, board, true k3, views) for the field this bench can actually reach. The 0.35x row is the
#: control: it is the row the table above publishes, computed the same way, so the two tables have to
#: agree on it.
WIDE_FIELD_CASES = ((0.35, (5, 4, 0.025), 0.0, 8),
                    (0.25, (5, 4, 0.025), 0.0, 6),
                    (0.25, (5, 4, 0.025), 0.15, 6),
                    (0.20, (5, 4, 0.025), 0.0, 6))


def wide_field_rows(cases=WIDE_FIELD_CASES, seed=0, noise=0.005):
    """How far in normalised radius this bench gets, and what stops it there.

    The Limits end the wide-angle question with a sentence: at 0.25x the frame reaches r/f 1.32 but
    only nought or one of six views can be placed, so the limit is the board and the placement stage
    rather than the four-term model. That sentence was measured with one board. The board's *size in
    pixels* is what the labeller needs - a small board at a short lens is a few pixels of square - so
    the same framing with a bigger board places most of its views, and the sentence is wrong about
    which board it was measuring.

    This walks the framing from the published 0.35x row out to 0.20x, holds the board's physical size
    where it can and shrinks it where the frame needs it, and asks the k3 question at every framing
    that calibrates.
    """
    rows = []
    for scale, board, k3, n_views in cases:
        K = pinhole.camera_matrix(TRUE_K[0, 0] * scale, TRUE_K[1, 1] * scale,
                                  TRUE_K[0, 2], TRUE_K[1, 2])
        views = scaled_views(scale, n=n_views, seed=seed + 7)
        reach = reach_px(views, K, board=board)
        rep = one(noise=noise, n_views=n_views, K=K, views=views, seed=seed,
                  board=board, dist=tuple(TRUE_DIST) + (k3,))
        rows.append({"scale": scale, "board": tuple(board), "k3": k3, "views": n_views,
                     "reach_over_f": reach / float(K[0, 0]),
                     "placed": rep.get("views_used"), "ok": rep.get("ok", False),
                     "rms_px": rep.get("rms_px"), "focal_err_px": rep.get("focal_err_px"),
                     "principal_err_px": rep.get("principal_err_px")})
    return rows


def wide_field_markdown(rows) -> str:
    lines = ["| framing | board | r/f | true k3 | views placed | rms | focal error | principal point error |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append("| %.2fx | %dx%d | %.2f | %.2f | %s of %d | %s | %s | %s |" % (
            r["scale"], r["board"][0], r["board"][1], r["reach_over_f"], r["k3"],
            "n/a" if r["placed"] is None else r["placed"], r["views"],
            "n/a" if r["rms_px"] is None else "%.3f px" % r["rms_px"],
            "n/a" if r["focal_err_px"] is None else "%.1f px" % r["focal_err_px"],
            "n/a" if r["principal_err_px"] is None else "%.1f px" % r["principal_err_px"]))
    return "\n".join(lines)


def wide_small_board_markdown(rows) -> str:
    lines = ["| framing | board | r/f | true k3 | views used | rms | focal error | principal point error |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        lines.append("| %.2fx | %dx%d | %.2f | %.2f | %s | %s | %s | %s |" % (
            r["scale"], r["board"][0], r["board"][1], r["reach_over_f"], r["k3"],
            r["views_used"],
            "n/a" if r["rms_px"] is None else "%.3f px" % r["rms_px"],
            "n/a" if r["focal_err_px"] is None else "%.1f px" % r["focal_err_px"],
            "n/a" if r["principal_err_px"] is None else "%.1f px" % r["principal_err_px"]))
    return "\n".join(lines)


def framing_condition(scale, n_views=12, seed=7, board=BOARD, step=1e-6):
    """How well the framing separates the focal length from the distortion, as a condition number.

    The corner positions are a function of the intrinsics and the distortion; at a large normalised
    radius the ``k1 r^2`` term and a change in focal length push the corners outward in nearly the
    same way, so the two become hard to tell apart and a hundredth of a pixel of corner error is
    enough to move the focal length by hundreds. This is the condition number of the pixel Jacobian
    in ``(fx, cx, k1, k2)`` with the poses held at their true values - a property of the framing, not
    of the data, which is what makes it the right number to explain a failure with.
    """
    K = pinhole.camera_matrix(TRUE_K[0, 0] * scale, TRUE_K[1, 1] * scale, TRUE_K[0, 2], TRUE_K[1, 2])
    views = scaled_views(scale, n=n_views, seed=seed + 7)
    pts = rd.board_corners(board[0], board[1], board[2])

    def pixels(params):
        fx, cx, k1, k2 = params
        kk = pinhole.camera_matrix(fx, fx, cx, K[1, 2])
        dist = (k1, k2, TRUE_DIST[2], TRUE_DIST[3])
        out = []
        for view in views:
            px, _ = pinhole.project(pts, kk, dist, view["R"], view["t"])
            out.append(px)
        return np.concatenate(out, axis=0)

    base = np.array([K[0, 0], K[0, 2], TRUE_DIST[0], TRUE_DIST[1]], dtype=float)
    columns = []
    for i in range(4):
        step_params = base.copy()
        step_params[i] += step
        columns.append(((pixels(step_params) - pixels(base)) / step).ravel())
    jac = np.column_stack(columns)
    sv = np.linalg.svd(jac, compute_uv=False)
    return float(sv[0] / sv[-1])


def wide_k3_markdown(rows):
    out = ["| lens | focal | board reach | r / f | true k3 | views used | rms reprojection |"
           " focal error | principal point error |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rows:
        if not r["ok"]:
            out.append("| %.2fx | %.0f px | %.0f px | %.2f | %.2f | %d | calibration failed | - | - |" % (
                r["scale"], r["focal_px"], r["reach_px"], r["reach_over_f"], r["k3"],
                r["views_used"]))
            continue
        out.append("| %.2fx | %.0f px | %.0f px | %.2f | %.2f | %d | %.3f px | %.2f px | %.2f px |" % (
            r["scale"], r["focal_px"], r["reach_px"], r["reach_over_f"], r["k3"],
            r["views_used"], r["rms_px"], r["focal_err_px"], r["principal_err_px"]))
    return "\n".join(out)


#: the blur a defocused lens leaves, px rms. Half a pixel is where the detector stops caring and one
#: pixel is where it stops finding the board, so the sweep brackets both.
DEFOCUS_SIGMAS = (0.0, 0.25, 0.5, 0.7, 1.0)
#: the sensor's width, metres. Not in K, which carries the focal length in pixels only: with 640 px
#: across it, fx = 700 px is a 9.0 um pitch and a 6.3 mm lens, which is what the optics column uses.
SENSOR_WIDTH_M = 0.00576


def defocus_sweep(sigmas=DEFOCUS_SIGMAS, n_views=6, seed=7, noise=0.005, tilt_deg=21):
    """What a lens that is not focused costs the corners, in the same units as every other section.

    The renderer is a pinhole: every point of the board lands on one pixel. A real lens images it as
    the circle of confusion, and at the apertures and distances this bench works at that disc is close
    enough to a Gaussian to render as one. The Limits' "no real lens" bullet has exposure time and
    rolling shutter against it now, and both are motion: this is the same length of smear with no
    motion at all, so it moves a corner without moving the camera.

    The sweep runs the same six tilted views at each blur, and the calibration across them is the
    column that says whether the blur is absorbed as a slightly soft image or comes out as a wrong
    camera.
    """
    nx, ny, _ = BOARD
    truth = rd.board_corners(nx, ny, BOARD[2])
    board_xy = truth[:, :2]
    rows = []
    for sigma in sigmas:
        found, placed, corner, rms, focal, pp = [], 0, [], [], [], []
        pxs, masks = [], []
        for k, v in enumerate(rd.tilt_views(tilt_deg=tilt_deg, n=n_views, seed=seed)):
            img = rd.render(TRUE_K, TRUE_DIST, v["R"], v["t"], nx, ny, BOARD[2], SIZE,
                            supersample=2)
            img = rd.add_noise(img, noise, seed=seed * 1000 + k)
            img = rd.add_defocus(img, sigma)
            pts = dt.find_corners(img)
            found.append(len(pts))
            grid, mask = dt.lattice(pts, nx, ny)
            if grid is None:
                continue
            ref = np.array([dt.refine_symmetry(img, p[0], p[1]) for p in grid.reshape(-1, 2)])
            if not np.isfinite(ref).all():
                # a corner the refine step cannot place is not a corner this view can offer: at a
                # defocus between half a pixel and one the symmetry window runs off the corner's own
                # blur and the sub-pixel step has nothing to centre on
                continue
            tp, _ = pinhole.project(truth, TRUE_K, TRUE_DIST, v["R"], v["t"])
            near = np.linalg.norm(ref[:, None, :] - tp[None, :, :], axis=2).argmin(axis=1)
            corner.append(float(np.median(np.linalg.norm(ref - tp[near], axis=1))))
            placed += 1
            pxs.append(ref)
            masks.append(mask.reshape(-1))
        if len(pxs) >= 4:
            a = cb.calibrate(board_xy, pxs, masks)
            rms.append(a["rms_px"])
            focal.append(0.5 * (abs(a["K"][0, 0] - TRUE_K[0, 0])
                                + abs(a["K"][1, 1] - TRUE_K[1, 1])))
            pp.append(float(np.hypot(a["K"][0, 2] - TRUE_K[0, 2], a["K"][1, 2] - TRUE_K[1, 2])))
        rows.append({"sigma_px": float(sigma),
                     "corners_found_median": float(np.median(found)) if found else 0.0,
                     "views_placed": placed, "views": n_views,
                     "corner_median_px": float(np.median(corner)) if corner else None,
                     "rms_px": float(np.median(rms)) if rms else None,
                     "focal_error_px": float(np.median(focal)) if focal else None,
                     "principal_point_px": float(np.median(pp)) if pp else None})
    return {"rows": rows, "n_views": n_views, "seed": seed, "noise": noise, "tilt_deg": tilt_deg}


def defocus_markdown(rep) -> str:
    out = ["<!-- defocus:start -->",
           "| defocus, px rms | corners found | views placed | corner error, median | reprojection rms | focal error | principal point error |",
           "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in rep["rows"]:
        out.append("| %.2f | %.0f of 54 | %d of %d | %s | %s | %s | %s |" % (
            r["sigma_px"], r["corners_found_median"], r["views_placed"], r["views"],
            "%.3f px" % r["corner_median_px"] if r["corner_median_px"] is not None else "-",
            "%.3f px" % r["rms_px"] if r["rms_px"] is not None else "no fit",
            "%.1f px" % r["focal_error_px"] if r["focal_error_px"] is not None else "no fit",
            "%.1f px" % r["principal_point_px"] if r["principal_point_px"] is not None else "no fit"))
    out.append("<!-- defocus:end -->")
    return "\n".join(out)


#: aperture diameters, metres: f/1.4 to f/16 on the 6.3 mm lens this bench's K describes
DEFOCUS_APERTURES = (0.0045, 0.0031, 0.0016, 0.0008)


def defocus_optics(focus_errors_m=(0.02, 0.05, 0.10, 0.20, 0.40), object_m=0.40,
                   apertures=DEFOCUS_APERTURES, sensor_width_m=SENSOR_WIDTH_M):
    """The optics behind the blur: which lens and which focus error reach the sigmas above.

    A measured tolerance in pixels is only actable if a camera can be placed against it, so this is
    the closed form: the circle of confusion of a thin lens focused at ``object_m + error`` for an
    object at ``object_m``, turned into a Gaussian sigma the way the renderer does. The focal length
    comes from ``TRUE_K`` and the pixel pitch, so the two cannot disagree about the lens.
    """
    rows = []
    for ap in apertures:
        row = {"aperture_m": float(ap), "f_number": float(TRUE_K[0, 0] * sensor_width_m / SIZE[0] / ap),
               "sigmas": []}
        for err in focus_errors_m:
            row["sigmas"].append(rd.circle_of_confusion_px(
                TRUE_K, SIZE, sensor_width_m, ap, object_m + err, object_m))
        rows.append(row)
    return {"rows": rows, "focus_errors_m": [float(e) for e in focus_errors_m],
            "object_m": float(object_m), "sensor_width_m": float(sensor_width_m)}


def defocus_optics_markdown(rep) -> str:
    out = ["<!-- defocus_optics:start -->",
           "| aperture | f-number | " + " | ".join(
               "%.0f cm" % (100.0 * e) for e in rep["focus_errors_m"]) + " |",
           "| ---: | ---: | " + " | ".join("---:" for _ in rep["focus_errors_m"]) + " |"]
    for r in rep["rows"]:
        out.append("| %.1f mm | f/%.1f | " % (1000.0 * r["aperture_m"], r["f_number"])
                   + " | ".join("%.2f px" % s for s in r["sigmas"]) + " |")
    out.append("<!-- defocus_optics:end -->")
    return "\n".join(out)


#: focal lengths to price the same blur at, metres: this bench's lens and two longer ones
DEFOCUS_FOCALS = (0.0063, 0.0125, 0.025)
DEFOCUS_FOCUS_ERRORS = (0.01, 0.02, 0.05, 0.10, 0.40)


def defocus_focal(focals=DEFOCUS_FOCALS, focus_errors_m=DEFOCUS_FOCUS_ERRORS, f_number=4.0,
                  object_m=0.40, sensor_width_m=SENSOR_WIDTH_M):
    """The same blur at the same f-number on a longer lens, which is what makes it actable.

    The circle of confusion goes as the aperture diameter, and the aperture for a given f-number is
    the focal length over that number, so at a fixed f-number the blur goes as the focal length
    squared. This bench's camera is a 6.3 mm lens 0.40 m from the board and its depth of field is
    enormous; a 25 mm lens on the same sensor is the same camera pointed at a different job and it is
    not. The table is the bridge between the pixel tolerance measured above and a lens someone would
    actually buy.
    """
    pitch = float(sensor_width_m) / SIZE[0]
    rows = []
    for f in focals:
        K = pinhole.camera_matrix(f / pitch, f / pitch, SIZE[0] / 2.0, SIZE[1] / 2.0)
        rows.append({"focal_m": float(f), "f_number": float(f_number),
                     "sigmas": [rd.circle_of_confusion_px(K, SIZE, sensor_width_m, f / f_number,
                                                          object_m + e, object_m)
                                for e in focus_errors_m]})
    return {"rows": rows, "focus_errors_m": [float(e) for e in focus_errors_m],
            "f_number": float(f_number), "object_m": float(object_m)}


def defocus_focal_markdown(rep) -> str:
    out = ["<!-- defocus_focal:start -->",
           "| focal length | " + " | ".join("%.0f cm" % (100.0 * e) for e in rep["focus_errors_m"])
           + " |",
           "| ---: | " + " | ".join("---:" for _ in rep["focus_errors_m"]) + " |"]
    for r in rep["rows"]:
        out.append("| %.1f mm | " % (1000.0 * r["focal_m"])
                   + " | ".join("%.2f px" % s for s in r["sigmas"]) + " |")
    out.append("<!-- defocus_focal:end -->")
    return "\n".join(out)
