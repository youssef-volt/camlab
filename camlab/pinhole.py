"""A pinhole camera with radial and tangential distortion, and the inverse of it.

The forward model is the one every calibration routine fits:

    x = R X + t,   u = x/z,  v = y/z
    r2 = u^2 + v^2
    radial   = 1 + k1 r2 + k2 r2^2
    u_d = u radial + 2 p1 u v + p2 (r2 + 2 u^2)
    v_d = v radial + p1 (r2 + 2 v^2) + 2 p2 u v
    pixel = K [u_d, v_d, 1]

Two parameters of radial distortion and two of tangential, which is what a
checkerboard calibration actually constrains. Nothing here is measured on a real
lens: the "true" camera in this repository is a number this code chose.
"""
import numpy as np


def camera_matrix(fx, fy, cx, cy):
    """The 3x3 intrinsic matrix, from the four numbers that matter."""
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=float)


def rodrigues(rvec):
    """Rotation matrix from an axis-angle vector, without scipy."""
    r = np.asarray(rvec, dtype=float).reshape(3)
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        return np.eye(3)
    k = r / theta
    Kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(theta) * Kx + (1.0 - np.cos(theta)) * (Kx @ Kx)


def distort(uv, dist):
    """Distort normalised coordinates. `dist` is (k1, k2, p1, p2), optionally with k3 fifth and p3
    sixth.

    The fifth and sixth terms are only ever used to *render* a lens this package's model cannot fit:
    the calibration is four terms, and the sections on wide-angle lenses and on a decentred element
    measure what that costs when the truth has a k3 or a thin prism in it.
    """
    k1, k2, p1, p2 = [float(v) for v in dist[:4]]
    k3 = float(dist[4]) if len(dist) > 4 else 0.0
    p3 = float(dist[5]) if len(dist) > 5 else 0.0
    u = uv[..., 0]
    v = uv[..., 1]
    r2 = u * u + v * v
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    # Conrady's thin prism: a decentred element shifts the image along one axis, growing with r^2
    u_d = u * radial + 2.0 * p1 * u * v + p2 * (r2 + 2.0 * u * u) + p3 * r2
    v_d = v * radial + p1 * (r2 + 2.0 * v * v) + 2.0 * p2 * u * v
    return np.stack([u_d, v_d], axis=-1)


def distort_fisheye(uv, dist):
    """The equidistant fisheye model: the pixel radius is the angle, not its tangent.

    ``theta = atan(r)`` is the ray's angle off the axis, and the image radius is
    ``theta_d = theta (1 + k1 theta^2 + k2 theta^4)``, so ``k1 = k2 = 0`` is a lens with no
    distortion at all and the renderer's ``projection="equidistant"`` frame is exactly that. The
    tangential terms keep the form they have in the pinhole model, because a decentred element is a
    decentred element whatever the projection.
    """
    k1, k2, p1, p2 = [float(v) for v in dist[:4]]
    u = uv[..., 0]
    v = uv[..., 1]
    r = np.hypot(u, v)
    theta = np.arctan(r)
    theta_d = theta * (1.0 + k1 * theta * theta + k2 * theta ** 4)
    safe = np.where(r > 1e-12, r, 1.0)
    scale = np.where(r > 1e-12, theta_d / safe, 1.0)
    r2 = u * u + v * v
    u_d = u * scale + 2.0 * p1 * u * v + p2 * (r2 + 2.0 * u * u)
    v_d = v * scale + p1 * (r2 + 2.0 * v * v) + 2.0 * p2 * u * v
    return np.stack([u_d, v_d], axis=-1)


def undistort(uv_d, dist, iters=30, tol=1e-14):
    """Invert the distortion by Newton's method on the two-parameter map.

    The forward map has no closed-form inverse once the tangential terms are in, so
    this is a solve, not a formula. It converges in about five steps for the
    distortions a lens actually has.
    """
    uv_d = np.asarray(uv_d, dtype=float)
    uv = uv_d.copy()
    h = 1e-7
    for _ in range(iters):
        f = distort(uv, dist) - uv_d
        if np.max(np.abs(f)) < tol:
            break
        du = np.zeros_like(uv)
        du[..., 0] = h
        dv = np.zeros_like(uv)
        dv[..., 1] = h
        fu = (distort(uv + du, dist) - distort(uv - du, dist)) / (2.0 * h)
        fv = (distort(uv + dv, dist) - distort(uv - dv, dist)) / (2.0 * h)
        det = fu[..., 0] * fv[..., 1] - fv[..., 0] * fu[..., 1]
        det = np.where(np.abs(det) < 1e-18, 1e-18, det)
        step_u = (fv[..., 1] * f[..., 0] - fv[..., 0] * f[..., 1]) / det
        step_v = (fu[..., 0] * f[..., 1] - fu[..., 1] * f[..., 0]) / det
        uv = uv - np.stack([step_u, step_v], axis=-1)
    return uv


def project(points, K, dist, R=None, t=None, model="pinhole"):
    """Project world points to pixels. Returns (pixels, in_front) with z > 0 marked.

    ``model`` is ``"pinhole"`` for the four-term model every other table fits, or ``"fisheye"`` for
    the equidistant one above.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if R is not None:
        points = points @ np.asarray(R, dtype=float).T
    if t is not None:
        points = points + np.asarray(t, dtype=float).reshape(1, 3)
    z = points[:, 2]
    safe = np.where(np.abs(z) < 1e-12, 1e-12, z)
    uv = points[:, :2] / safe[:, None]
    uv_d = distort(uv, dist) if model == "pinhole" else distort_fisheye(uv, dist)
    hom = np.concatenate([uv_d, np.ones((len(uv_d), 1))], axis=1)
    px = hom @ np.asarray(K, dtype=float).T
    return px[:, :2], z > 0


def reprojection_error(points, pixels, K, dist, R, t):
    """Per-point pixel distance between the model and the observation."""
    pred, front = project(points, K, dist, R, t)
    err = np.linalg.norm(pred - np.asarray(pixels, dtype=float), axis=1)
    return err, front
