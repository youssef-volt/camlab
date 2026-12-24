"""Calibrate a camera from checkerboard views, and score the result against the truth.

The pipeline is the standard one, written out because the point of this repository is
to measure it rather than call it:

1. A homography per view from the board plane to the image, by DLT on the corner grid.
2. Zhang's closed form for the intrinsics, from the two constraints each homography
   gives on the image of the absolute conic. No distortion yet: the closed form assumes
   a pinhole.
3. Poses from the homographies, then one Gauss-Newton over everything at once -
   four intrinsics, four distortion parameters and six pose numbers per view - on the
   reprojection error, which is what actually couples the distortion to the intrinsics.

The Jacobian is numeric: seven parameters are cheap to perturb and the alternative is a
hand-derived derivative that would be wrong in a way nothing here would catch.
"""
import numpy as np

from . import pinhole


def homography(board_xy, pixels):
    """DLT homography from planar board coordinates to pixels, normalised for conditioning."""
    board_xy = np.asarray(board_xy, dtype=float)
    pixels = np.asarray(pixels, dtype=float)
    def normalise(pts):
        c = pts.mean(axis=0)
        d = np.mean(np.linalg.norm(pts - c, axis=1))
        s = np.sqrt(2.0) / d if d > 0 else 1.0
        T = np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])
        hom = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ T.T
        return hom[:, :2], T
    b, Tb = normalise(board_xy)
    p, Tp = normalise(pixels)
    rows = []
    for (X, Y), (u, v) in zip(b, p):
        rows.append([-X, -Y, -1.0, 0.0, 0.0, 0.0, u * X, u * Y, u])
        rows.append([0.0, 0.0, 0.0, -X, -Y, -1.0, v * X, v * Y, v])
    A = np.asarray(rows)
    _, _, vt = np.linalg.svd(A)
    Hn = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Tp) @ Hn @ Tb
    return H / H[2, 2]


def intrinsics_from_homographies(Hs):
    """Zhang's closed form: the intrinsics that make every homography's columns consistent."""
    rows = []
    for H in Hs:
        h1, h2 = H[:, 0], H[:, 1]
        def v_ij(a, b):
            return np.array([a[0] * b[0], a[0] * b[1] + a[1] * b[0], a[1] * b[1],
                             a[2] * b[0] + a[0] * b[2], a[2] * b[1] + a[1] * b[2],
                             a[2] * b[2]])
        rows.append(v_ij(h1, h2))
        rows.append(v_ij(h1, h1) - v_ij(h2, h2))
    A = np.asarray(rows)
    _, _, vt = np.linalg.svd(A)
    b = vt[-1]
    B11, B12, B22, B13, B23, B33 = b
    if abs(B11) < 1e-18 or abs(B11 * B22 - B12 * B12) < 1e-18:
        return None
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12 * B12)
    lam = B33 - (B13 * B13 + v0 * (B12 * B13 - B11 * B23)) / B11
    alpha = np.sqrt(lam / B11)
    beta = np.sqrt(lam * B11 / (B11 * B22 - B12 * B12))
    gamma = -B12 * alpha * alpha * beta / lam
    u0 = gamma * v0 / beta - B13 * alpha * alpha / lam
    if not np.all(np.isfinite([alpha, beta, u0, v0])) or alpha <= 0 or beta <= 0:
        return None
    return np.array([[alpha, gamma, u0], [0.0, beta, v0], [0.0, 0.0, 1.0]])


def pose_from_homography(H, K):
    """Rotation and translation of one view, from its homography and the intrinsics."""
    Kinv = np.linalg.inv(K)
    h1, h2, h3 = Kinv @ H[:, 0], Kinv @ H[:, 1], Kinv @ H[:, 2]
    lam = 2.0 / (np.linalg.norm(h1) + np.linalg.norm(h2))
    r1, r2, t = h1 * lam, h2 * lam, h3 * lam
    r3 = np.cross(r1, r2)
    R = np.stack([r1, r2, r3], axis=1)
    u, _, vt = np.linalg.svd(R)
    R = u @ vt
    if np.linalg.det(R) < 0:
        R = -R
        t = -t
    rvec = rotation_vector(R)
    return rvec, t


def rotation_vector(R):
    """Axis-angle vector from a rotation matrix, the inverse of `pinhole.rodrigues`."""
    R = np.asarray(R, dtype=float)
    cos = (np.trace(R) - 1.0) / 2.0
    cos = float(np.clip(cos, -1.0, 1.0))
    theta = np.arccos(cos)
    if theta < 1e-9:
        return np.zeros(3)
    if abs(np.pi - theta) < 1e-6:
        # near a half turn the antisymmetric part vanishes, so read the axis off R + I
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        return axis / np.linalg.norm(axis) * theta
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(theta))
    return axis * theta


def _residuals(params, board, views, model="pinhole"):
    """Reprojection residual vector for the packed parameter set.

    Each view carries the mask of the corners it actually saw, so a view with a hole
    contributes the corners it has and no residual for the ones it missed.
    """
    K = np.array([[params[0], 0.0, params[2]], [0.0, params[1], params[3]], [0.0, 0.0, 1.0]])
    # the distortion block is as long as the fit asked for: four terms by default, five with k3, and
    # the pose blocks start after it. It is inferred from the parameter count rather than passed, so a
    # fit cannot be built with one length and read with another.
    nd = len(params) - 4 - 6 * len(views)
    if not 4 <= nd <= 6:
        raise ValueError("a distortion block is 4 to 6 terms, not %d" % nd)
    dist = params[4:4 + nd]
    res = []
    for k, (pixels, mask, _) in enumerate(views):
        base = 4 + nd + 6 * k
        R = pinhole.rodrigues(params[base:base + 3])
        t = params[base + 3:base + 6]
        pred, _ = pinhole.project(board[mask], K, dist, R, t, model=model)
        res.append((pred - pixels).ravel())
    return np.concatenate(res)


def refine(K0, dist0, board, views, iters=30, tol=1e-10, verbose=False, model="pinhole"):
    """Gauss-Newton on the reprojection error over intrinsics, distortion and every pose.

    Returns the fitted camera and, beside the overall rms, one rms per view: a single bad image is
    what usually spoils a real calibration, and the overall number cannot tell you which one it was.
    """
    params = np.concatenate([[K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2]], np.asarray(dist0, dtype=float)])
    for pixels, mask, (rvec, t) in views:
        params = np.concatenate([params, rvec, t])
    res = _residuals(params, board, views, model=model)
    cost = float(res @ res)
    lam = 1e-6
    for it in range(iters):
        J = np.zeros((len(res), len(params)))
        h = 1e-6
        for j in range(len(params)):
            step = np.zeros_like(params)
            step[j] = h
            J[:, j] = (_residuals(params + step, board, views, model=model) - res) / h
        JTJ = J.T @ J
        g = J.T @ res
        improved = False
        for _ in range(8):
            try:
                delta = np.linalg.solve(JTJ + lam * np.diag(np.diag(JTJ) + 1e-12), -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            trial = params + delta
            r2 = _residuals(trial, board, views, model=model)
            c2 = float(r2 @ r2)
            if c2 < cost:
                params, res, cost = trial, r2, c2
                lam = max(lam / 3.0, 1e-12)
                improved = True
                break
            lam *= 10.0
        if verbose:
            print("  iter %2d  rms %.4f px  lambda %.1e" % (it, np.sqrt(cost / len(res)), lam))
        if not improved or np.max(np.abs(delta)) < tol:
            break
    K = np.array([[params[0], 0.0, params[2]], [0.0, params[1], params[3]], [0.0, 0.0, 1.0]])
    out_views = []
    for k, (pixels, mask, _) in enumerate(views):
        base = 8 + 6 * k
        out_views.append((pinhole.rodrigues(params[base:base + 3]), params[base + 3:base + 6]))
    sizes = [2 * int(np.sum(mask)) for _, mask, _ in views]
    per_view, start = [], 0
    for size in sizes:
        chunk = res[start:start + size]
        start += size
        per_view.append(float(np.sqrt(np.mean(chunk ** 2))) if size else 0.0)
    nd = len(params) - 4 - 6 * len(views)
    return {"K": K, "dist": params[4:4 + nd], "views": out_views,
            "rms_px": float(np.sqrt(cost / len(res))), "params": params,
            "view_rms_px": per_view}


def calibrate(board_xy, pixel_views, masks=None, K0=None, dist0=None, model="pinhole",
              terms=4):
    """Full pipeline: homographies, closed-form intrinsics, then one joint refinement.

    `pixel_views` is one array of corner positions per view; `masks` says which board
    corners each view actually saw, and defaults to all of them.
    """
    board_xy = np.asarray(board_xy, dtype=float)
    board3 = np.column_stack([board_xy, np.zeros(len(board_xy))])
    pixel_views = [np.asarray(px, dtype=float) for px in pixel_views]
    if masks is None:
        masks = [np.ones(len(board_xy), dtype=bool) for _ in pixel_views]
    masks = [np.asarray(m, dtype=bool) for m in masks]
    Hs = [homography(board_xy[m], px[m]) for px, m in zip(pixel_views, masks)]
    K_guess = K0 if K0 is not None else intrinsics_from_homographies(Hs)
    if K_guess is None:
        raise ValueError("the closed form found no valid intrinsics from these views")
    poses = [pose_from_homography(H, K_guess) for H in Hs]
    views = [(px[m], m, pose) for px, m, pose in zip(pixel_views, masks, poses)]
    d0 = np.zeros(terms) if dist0 is None else np.asarray(dist0, dtype=float)
    out = refine(K_guess, d0, board3, views, model=model)
    out["K_closed_form"] = K_guess
    out["homographies"] = Hs
    return out
