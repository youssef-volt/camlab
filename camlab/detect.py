"""Find the inner corners of the checkerboard in an image, to subpixel precision.

Two steps, and the second one is what makes the calibration worth anything. The
Harris response says where a corner probably is, to the nearest pixel. A saddle fit
on a small patch then says where it is to a fraction of a pixel: on a checkerboard
corner the intensity surface is a saddle, so a quadratic fitted to the patch has a
stationary point whose Hessian is indefinite, and that point is the corner.

The lattice step turns an unordered set of points into an (i, j) grid. It only needs
to be consistent inside one view, not between views: a checkerboard labelled with a
rotated basis is the same board seen with the camera rolled, which is a pose the
calibration already allows.
"""
import numpy as np


def _blur(img, sigma):
    """Separable Gaussian blur, since scipy is not a dependency here."""
    if sigma <= 0:
        return img
    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    out = np.apply_along_axis(lambda r: np.convolve(r, k, mode="same"), 1, img)
    out = np.apply_along_axis(lambda c: np.convolve(c, k, mode="same"), 0, out)
    return out


def _gradients(img):
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = 0.5 * (img[:, 2:] - img[:, :-2])
    gy[1:-1, :] = 0.5 * (img[2:, :] - img[:-2, :])
    return gx, gy


def harris(img, sigma=1.0, k=0.04):
    """The Harris corner response, smoothed before the products are taken."""
    smooth = _blur(np.asarray(img, dtype=float), sigma)
    gx, gy = _gradients(smooth)
    sxx = _blur(gx * gx, sigma)
    syy = _blur(gy * gy, sigma)
    sxy = _blur(gx * gy, sigma)
    det = sxx * syy - sxy * sxy
    trace = sxx + syy
    return det - k * trace * trace


def _nonmax(response, radius=3, relative=0.05):
    """Local maxima of the response, at least `radius` apart, above a relative floor."""
    h, w = response.shape
    floor = relative * float(np.max(response))
    keep = []
    for v in range(radius, h - radius):
        row = response[v]
        for u in range(radius, w - radius):
            val = row[u]
            if val <= floor:
                continue
            patch = response[v - radius:v + radius + 1, u - radius:u + radius + 1]
            if val >= patch.max():
                keep.append((u, v))
    return keep


def _saddle(img, u, v, half=4):
    """Subpixel corner: the stationary point of a quadratic fitted to the patch."""
    h, w = img.shape
    if u - half < 0 or v - half < 0 or u + half >= w or v + half >= h:
        return None
    ys, xs = np.mgrid[v - half:v + half + 1, u - half:u + half + 1]
    dx = (xs - u).astype(float)
    dy = (ys - v).astype(float)
    patch = img[v - half:v + half + 1, u - half:u + half + 1]
    A = np.stack([np.ones_like(dx), dx, dy, dx * dx, dx * dy, dy * dy], axis=-1).reshape(-1, 6)
    coef, *_ = np.linalg.lstsq(A, patch.ravel(), rcond=None)
    b, c, d, e, f = coef[1], coef[2], coef[3], coef[4], coef[5]
    H = np.array([[2.0 * d, e], [e, 2.0 * f]])
    if np.linalg.det(H) >= 0.0:
        return None                      # not a saddle: an edge or a blob, not a corner
    offset = np.linalg.solve(H, -np.array([b, c]))
    if np.max(np.abs(offset)) > 1.5:
        return None                      # the fit wandered: not a corner after all
    # the projection convention puts pixel (0, 0) at the corner of the first pixel, while an
    # array index names a pixel centre, so the index carries a half-pixel offset
    return float(u + 0.5 + offset[0]), float(v + 0.5 + offset[1])


def find_corners(img, expected=None, sigma=0.8, radius=2, relative=0.02, half=3):
    """Corners of the checkerboard, subpixel, as an (N, 2) array of (u, v) pixels."""
    img = np.asarray(img, dtype=float)
    resp = harris(img, sigma=sigma)
    peaks = _nonmax(resp, radius=radius, relative=relative)
    pts = []
    for u, v in peaks:
        p = _saddle(img, u, v, half=half)
        if p is not None:
            pts.append(p)
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    if expected is not None and len(pts) > expected:
        # keep the strongest `expected` responses, which is what the board can supply
        strength = np.array([resp[int(round(p[1] - 0.5)), int(round(p[0] - 0.5))] for p in pts])
        order = np.argsort(strength)[::-1][:expected]
        pts = pts[np.sort(order)]
    return pts


def lattice(points, nx, ny, tol=0.35, diag=False):
    """Label an unordered corner set as an (i, j) grid, up to a rotation of the basis.

    A perspective image of a square lattice is not an affine lattice: the steps shrink
    towards the horizon, so a single pair of basis vectors labels the points near it and
    drifts off the integer grid further away. So the basis only seeds the labels, and the
    rest is grown: from a labelled point, the step to the next one in a direction is
    extrapolated from the last two points in that line, which follows the perspective, and
    the nearest unlabelled detection within half a step of that prediction takes the next
    label. Growth stops when no direction finds a point.

    The labelling is consistent inside one view, not between views, which is all the
    calibration needs: a rotated basis is the same board with the camera rolled.

    A corner the detector missed leaves a hole in the grid rather than sinking the view:
    the mask says which cells were labelled, and a view that labelled less than three
    quarters of the board is rejected instead.

    ``diag`` returns the stage the labelling reached as a third value, which is how the
    tilt table says which gate a steeply tilted view fails at rather than only that it failed.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    info = {"detected": int(len(points)), "seed_points": 0, "cells": 0, "stage": "ok"}

    def done(grid, mask, stage):
        info["stage"] = stage
        if grid is None:
            return (None, None, info) if diag else (None, None)
        info["cells"] = int(mask.sum())
        return (grid, mask, info) if diag else (grid, mask)

    if len(points) < 0.75 * nx * ny:
        return done(None, None, "too_few_detections")
    centre = points.mean(axis=0)
    origin_idx = int(np.argmin(np.linalg.norm(points - centre, axis=1)))
    d = points - points[origin_idx]
    order = np.argsort(np.linalg.norm(d, axis=1))[1:9]
    best = None
    for a in range(len(order)):
        for b in range(a + 1, len(order)):
            va, vb = d[order[a]], d[order[b]]
            na, nb = np.linalg.norm(va), np.linalg.norm(vb)
            if na < 1e-9 or nb < 1e-9:
                continue
            cos = abs(va @ vb) / (na * nb)
            ratio = max(na, nb) / min(na, nb)
            if cos > 0.35 or ratio > 1.6:
                continue                     # not a lattice basis: too parallel or too unequal
            B = np.stack([va, vb], axis=1)
            if abs(np.linalg.det(B)) < 1e-12:
                continue
            ij = np.linalg.solve(B, d.T).T
            good = np.linalg.norm(ij - np.round(ij), axis=1) < tol
            if best is None or good.sum() > best[0]:
                best = (int(good.sum()), B, good)
    if best is None or best[0] < 12:
        return done(None, None, "no_affine_seed")
    info["seed_points"] = int(best[0])
    _, B, seed = best
    ij_seed = np.round(np.linalg.solve(B, d.T).T)[seed]
    ij_seed = ij_seed - ij_seed.min(axis=0)
    labels = {}
    taken = set()
    for idx in np.where(seed)[0]:
        lab = tuple(int(v) for v in np.round(np.linalg.solve(B, d[idx]).T))
        lab = (lab[0] - int(ij_seed[:, 0].min()), lab[1] - int(ij_seed[:, 1].min()))
        if lab not in labels:
            labels[lab] = idx
            taken.add(int(idx))
    step0 = np.stack([B[0], B[1]])
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    changed = True
    while changed:
        changed = False
        for (i, j), idx in list(labels.items()):
            for di, dj in dirs:
                nxt = (i + di, j + dj)
                if nxt in labels:
                    continue
                prev = (i - di, j - dj)
                p = points[idx]
                if prev in labels:
                    step = p - points[labels[prev]]
                else:
                    step = step0[0] * di + step0[1] * dj
                pred = p + step
                dist = np.linalg.norm(points - pred, axis=1)
                for k in taken:
                    dist[k] = np.inf
                k = int(np.argmin(dist))
                if dist[k] > 0.5 * np.linalg.norm(step):
                    continue
                labels[nxt] = k
                taken.add(k)
                changed = True
    i0 = min(i for i, _ in labels)
    j0 = min(j for _, j in labels)
    grid = np.full((ny, nx, 2), np.nan)
    for (i, j), idx in labels.items():
        ii, jj = i - i0, j - j0
        if 0 <= ii < nx and 0 <= jj < ny:
            grid[jj, ii] = points[idx]
    mask = np.isfinite(grid[..., 0])
    if mask.sum() < 0.75 * nx * ny:
        # a rotated basis labels the board transposed; try that before giving up
        alt = np.full((nx, ny, 2), np.nan)
        for (i, j), idx in labels.items():
            ii, jj = i - i0, j - j0
            if 0 <= ii < ny and 0 <= jj < nx:
                alt[jj, ii] = points[idx]
        alt_mask = np.isfinite(alt[..., 0])
        if alt_mask.sum() > mask.sum():
            return done(np.transpose(alt, (1, 0, 2)), np.transpose(alt_mask), "transposed")
        return done(None, None, "growth_short")
    return done(grid, mask, "ok")


def _homography(src, dst):
    """Least-squares DLT from four or more point pairs, src and dst both (N, 2)."""
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(A))
    return vt[-1].reshape(3, 3)


def _apply_h(H, pts):
    pts = np.asarray(pts, dtype=float)
    hom = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return hom[:, :2] / hom[:, 2:3]


def assign_by_homography(points, grid, mask, min_corners=12, max_residual=2.0, detail=None):
    """Attach every detection to a board corner through a homography, or reject the view.

    The labelling that comes out of :func:`lattice` is only right if its growth happened to run in
    the board's own direction, and at a wide framing it sometimes does not: a growth that starts at
    the far corner returns the board reversed, and one that doubles back returns it scrambled. A
    chessboard under a perspective camera is a plane, so the confident labels give a homography, and
    the homography says where every board corner should be. Each detection then takes the board
    corner it lands nearest, one to one, and the view is refused when the residuals say the
    assignment is not a lattice - which is the honest answer for a view the labeller cannot place.

    Returns (grid, mask, residual_px) or (None, None, residual). Pass a dict as ``detail`` to be
    told which gate refused a view: ``stage`` is one of ``ok``, ``too_few_labels`` (the confident
    labels cannot even seed a homography), ``short`` (the assignment placed fewer corners than the
    board needs) or ``residual`` (the assignment placed them, and the residuals say they are not a
    lattice). The two refusals are not the same finding - one is missing detections and the other is
    a wrong correspondence - and a count that merges them cannot say which.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    ny, nx = mask.shape
    src = np.array([[ii, jj] for jj in range(ny) for ii in range(nx) if mask[jj, ii]], dtype=float)
    dst = np.array([grid[jj, ii] for jj in range(ny) for ii in range(nx) if mask[jj, ii]], dtype=float)
    if detail is not None:
        detail["stage"] = "ok"
        detail["assigned"] = 0
        detail["wanted"] = int(max(min_corners, 0.75 * nx * ny))
    if len(src) < max(min_corners, 4):
        if detail is not None:
            detail["stage"] = "too_few_labels"
        return None, None, float("inf")
    H = _homography(src, dst)
    board = np.array([[ii, jj] for jj in range(ny) for ii in range(nx)], dtype=float)
    pred = _apply_h(H, board)
    if not np.all(np.isfinite(pred)):
        if detail is not None:
            detail["stage"] = "too_few_labels"
        return None, None, float("inf")
    d = np.linalg.norm(points[:, None, :] - pred[None, :, :], axis=2)
    order = np.argsort(d, axis=None)
    taken_pt, taken_cell, pair = set(), set(), {}
    for flat in order:
        i, c = divmod(int(flat), len(pred))
        if i in taken_pt or c in taken_cell:
            continue
        if d[i, c] > 0.5 * np.median(np.linalg.norm(np.diff(pred, axis=0), axis=1)[np.isfinite(np.diff(pred, axis=0)).all(axis=1)]):
            break
        taken_pt.add(i); taken_cell.add(c); pair[c] = i
    if detail is not None:
        detail["assigned"] = len(pair)
    if len(pair) < max(min_corners, 0.75 * nx * ny):
        if detail is not None:
            detail["stage"] = "short"
        return None, None, float("inf")
    out = np.full((ny, nx, 2), np.nan)
    res = []
    for c, i in pair.items():
        jj, ii = divmod(c, nx)
        out[jj, ii] = points[i]
        res.append(d[i, c])
    residual = float(np.median(res))
    if residual > max_residual:
        if detail is not None:
            detail["stage"] = "residual"
            detail["residual"] = residual
        return None, None, residual
    return out, np.isfinite(out[..., 0]), residual


def _sample(img, xs, ys):
    """Bilinear sample, indices clipped to the image, and a non-finite point sampled as NaN.

    The clipping is what keeps a point just outside the frame readable, but a NaN or infinite
    coordinate cannot be clipped into anything meaningful: casting it to an integer is undefined and
    numpy says so ("invalid value encountered in cast"), and whatever it lands on is then clipped to
    the nearest pixel, so the caller gets a real corner of the image where it asked for a point that
    does not exist. Those come back NaN instead, and the arithmetic that follows carries the NaN
    rather than a plausible pixel.
    """
    h, w = img.shape
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    xf = np.where(ok, xs, 0.0)
    yf = np.where(ok, ys, 0.0)
    x0 = np.floor(xf).astype(np.int64)
    y0 = np.floor(yf).astype(np.int64)
    fx = xf - x0
    fy = yf - y0
    x0 = np.clip(x0, 0, w - 2)
    y0 = np.clip(y0, 0, h - 2)
    v00 = img[y0, x0]
    v10 = img[y0, x0 + 1]
    v01 = img[y0 + 1, x0]
    v11 = img[y0 + 1, x0 + 1]
    out = (v00 * (1 - fx) * (1 - fy) + v10 * fx * (1 - fy)
           + v01 * (1 - fx) * fy + v11 * fx * fy)
    return np.where(ok, out, np.nan)


def refine_symmetry(img, u, v, radius=4, span=0.6, step=0.1):
    """Move a corner to the point its own patch is symmetric about.

    A checkerboard corner is invariant under a half turn about itself: for the right
    centre p, I(p + d) equals I(p - d) for every offset d in the patch. So the corner is
    the p that minimises the difference between opposite samples, and that is a search
    over a small grid followed by a parabola through the best three costs. It uses the
    whole patch rather than a quadratic fit, which is what a sharp X-corner needs: a
    quadratic cannot represent it and pulls the answer towards the flat quadrants.
    """
    img = np.asarray(img, dtype=float)
    # the image is sampled in index space, where a pixel centre sits on an integer, while the
    # caller works in projection space, where it sits half a pixel in
    u = u - 0.5
    v = v - 0.5
    offsets = np.arange(-span, span + 1e-9, step)
    du, dv = np.meshgrid(offsets, offsets)
    du = du.ravel()
    dv = dv.ravel()
    r = np.arange(-radius, radius + 1, dtype=float)
    dx, dy = np.meshgrid(r, r)
    dx = dx.ravel()
    dy = dy.ravel()
    pu = u + du[:, None] + dx[None, :]
    pv = v + dv[:, None] + dy[None, :]
    qu = u + du[:, None] - dx[None, :]
    qv = v + dv[:, None] - dy[None, :]
    a = _sample(img, pu, pv)
    b = _sample(img, qu, qv)
    cost = np.mean((a - b) ** 2, axis=1)
    k = int(np.argmin(cost))
    i, j = divmod(k, len(offsets))
    best_u, best_v = du[k], dv[k]
    # parabola through the neighbours along each axis, where they exist
    cu = cost.reshape(len(offsets), len(offsets))
    if 0 < i < len(offsets) - 1:
        y0, y1, y2 = cu[i - 1, j], cu[i, j], cu[i + 1, j]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-18:
            best_u += 0.5 * step * (y0 - y2) / denom
    if 0 < j < len(offsets) - 1:
        x0, x1, x2 = cu[i, j - 1], cu[i, j], cu[i, j + 1]
        denom = x0 - 2.0 * x1 + x2
        if abs(denom) > 1e-18:
            best_v += 0.5 * step * (x0 - x2) / denom
    return float(u + best_u + 0.5), float(v + best_v + 0.5)
