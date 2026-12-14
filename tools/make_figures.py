"""Every figure in the README, rebuilt from results/calibration.json and one render.

Run from the repository root: python3 tools/make_figures.py
"""
import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from camlab import bench, calibrate as cb, detect as dt, pinhole, render as rd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
DOCS = os.path.join(ROOT, "docs")


def load():
    with open(os.path.join(RESULTS, "calibration.json")) as fh:
        return json.load(fh)


def fig_corners(rep):
    """One rendered view with the detected corners and the calibration's residuals on it."""
    K = np.array(rep["settings"]["true_K"])
    dist = tuple(rep["settings"]["true_dist"])
    nx, ny, square = rep["settings"]["board"]
    v = rd.default_views(n=4)[3]
    img = rd.render(K, dist, v["R"], v["t"], nx, ny, square, tuple(rep["settings"]["size"]),
                    supersample=4)
    pts = dt.find_corners(img)
    grid, mask = dt.lattice(pts, nx, ny)
    ref = np.array([dt.refine_symmetry(img, p[0], p[1]) for p in grid.reshape(-1, 2)])
    ref = np.where(np.isfinite(ref), ref, 0.0)
    truth, _ = pinhole.project(rd.board_corners(nx, ny, square), K, dist, v["R"], v["t"])
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    axes[0].imshow(img, cmap="gray", vmin=0, vmax=1)
    axes[0].plot(pts[:, 0], pts[:, 1], "+", color="#e8590c", ms=5, mew=0.8)
    axes[0].set_title("what the detector finds, before it knows the board", fontsize=9)
    axes[0].set_axis_off()
    axes[1].imshow(img, cmap="gray", vmin=0, vmax=1)
    flat = mask.reshape(-1)
    got = ref[flat]
    d = np.linalg.norm(got[:, None, :] - truth[None, :, :], axis=2)
    nearest = d.min(axis=1)
    axes[1].plot(got[:, 0], got[:, 1], "o", mfc="none", mec="#0b7285", ms=6, mew=0.9)
    axes[1].set_title("labelled %d of %d, median error %.3f px"
                      % (flat.sum(), nx * ny, float(np.median(nearest))), fontsize=9)
    axes[1].set_axis_off()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "corners.png"), dpi=130)
    plt.close(fig)


def fig_accuracy(rep):
    """Focal error against read noise, and the k1/k2 ridge the fit cannot resolve."""
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9))
    noise = [r for r in rep.get("noise", []) if r.get("runs")]
    if noise:
        x = [r["noise"] for r in noise]
        axes[0].plot(x, [r["focal_err_px"] for r in noise], "o-", color="#0b7285",
                     label="focal length")
        axes[0].plot(x, [r["principal_err_px"] for r in noise], "s--", color="#e8590c",
                     label="principal point")
        axes[0].set_xlabel("read noise (rms, grey levels)")
        axes[0].set_ylabel("error against the true camera (px)")
        axes[0].set_title("the intrinsics barely move with noise", fontsize=9)
        axes[0].legend(fontsize=8, frameon=False)
        axes[0].grid(alpha=0.25)
    ridge = rep.get("ridge", [])
    if ridge:
        k1 = [r["k1"] for r in ridge]
        k2 = [r["k2"] for r in ridge]
        axes[1].scatter(k1, k2, s=42, color="#0b7285", zorder=3, label="each seed's answer")
        axes[1].scatter([rep["settings"]["true_dist"][0]], [rep["settings"]["true_dist"][1]],
                        marker="*", s=180, color="#e8590c", zorder=4, label="the truth")
        for r in ridge:
            axes[1].annotate("rms %.3f px" % r["rms_px"], (r["k1"], r["k2"]),
                             textcoords="offset points", xytext=(6, 4), fontsize=7,
                             color="#495057")
        axes[1].set_xlabel("k1")
        axes[1].set_ylabel("k2")
        axes[1].set_title("k1 holds, k2 wanders: the pair is not identified", fontsize=9)
        axes[1].legend(fontsize=8, frameon=False, loc="best")
        axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "accuracy.png"), dpi=130)
    plt.close(fig)


def fig_hero(rep):
    """The hero: the board as the lens draws it, and the same board with no distortion."""
    K = np.array(rep["settings"]["true_K"])
    dist = tuple(rep["settings"]["true_dist"])
    nx, ny, square = rep["settings"]["board"]
    # the grid runs past the board, out to the edge of the field, which is where a barrel
    # distortion actually shows: at the board's own radius the bow is only a few pixels
    half = 0.15
    xs = np.linspace(-half, half, 160)
    ys = np.linspace(-half, half, 160)
    grid_lines = np.linspace(-half, half, 13)
    lines = []
    for x in grid_lines:
        lines.append(np.stack([np.full_like(ys, x), ys, np.zeros_like(ys)], axis=1))
    for y in grid_lines:
        lines.append(np.stack([xs, np.full_like(xs, y), np.zeros_like(xs)], axis=1))
    R = np.eye(3)
    t = np.array([-nx * square / 2.0, -ny * square / 2.0, 0.30])

    def projected(points, distortion):
        px, _ = pinhole.project(points, K, distortion, R, t)
        return px

    warped = [projected(p, dist) for p in lines]
    straight = [projected(p, (0.0, 0.0, 0.0, 0.0)) for p in lines]
    all_pts = np.concatenate(warped + straight, axis=0)
    box = (560.0, 34.0, 290.0, 200.0)          # x, y, width, height of the drawing area
    lo, hi = all_pts.min(axis=0), all_pts.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    scale = min(box[2] / span[0], box[3] / span[1])
    offset = np.array([box[0] + 0.5 * (box[2] - scale * span[0]) - scale * lo[0],
                       box[1] + 0.5 * (box[3] - scale * span[1]) - scale * lo[1]])

    def poly(points):
        mapped = points * scale + offset
        return " ".join("%.1f,%.1f" % (u, v) for u, v in mapped)

    noise = [r for r in rep.get("noise", []) if r.get("runs")]
    focal = noise[0]["focal_err_px"] if noise else 0.0
    rms = noise[0]["rms_px"] if noise else 0.0
    ridge = rep.get("ridge", [])
    k2s = [r["k2"] for r in ridge] if ridge else [0.0]
    W, H = 880, 300
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">'
           % (W, H, W, H),
           '<rect width="%d" height="%d" fill="#0f1216"/>' % (W, H),
           '<text x="30" y="54" fill="#f1f3f5" font-family="Helvetica,Arial" font-size="32" '
           'font-weight="bold">camlab</text>',
           '<text x="30" y="80" fill="#adb5bd" font-family="Helvetica,Arial" font-size="13">'
           'calibrate a camera from checkerboard views, then score the answer</text>',
           '<text x="30" y="98" fill="#adb5bd" font-family="Helvetica,Arial" font-size="13">'
           'against the camera the images were rendered with</text>']
    for w, s_ in zip(warped, straight):
        out.append('<polyline points="%s" fill="none" stroke="#2b8a9e" stroke-width="0.8" '
                   'stroke-dasharray="3 3" opacity="0.6"/>' % poly(s_))
        out.append('<polyline points="%s" fill="none" stroke="#e8590c" stroke-width="1.2" '
                   'opacity="0.95"/>' % poly(w))
    stats = [("%.3f px" % focal, "focal length error"),
             ("%.3f px" % rms, "reprojection rms"),
             ("%.2f to %.2f" % (min(k2s), max(k2s)), "k2 across seeds"),
             ("12 x 54", "views x corners")]
    for k, (value, label) in enumerate(stats):
        x = 30 + (k % 2) * 250
        y = 150 + (k // 2) * 62
        out.append('<text x="%d" y="%d" fill="#f1f3f5" font-family="Helvetica,Arial" '
                   'font-size="22" font-weight="bold">%s</text>' % (x, y, value))
        out.append('<text x="%d" y="%d" fill="#868e96" font-family="Helvetica,Arial" '
                   'font-size="11">%s</text>' % (x, y + 17, label))
    out.append('<text x="30" y="282" fill="#868e96" font-family="Helvetica,Arial" font-size="11">'
               'orange: a square grid as the lens draws it. teal dashed: the same grid with no distortion. '
               'k2 is not identified by these views; see the README.</text>')
    out.append("</svg>")
    os.makedirs(DOCS, exist_ok=True)
    with open(os.path.join(DOCS, "overview.svg"), "w") as fh:
        fh.write("\n".join(out))


def main():
    rep = load()
    fig_corners(rep)
    fig_accuracy(rep)
    fig_hero(rep)
    print("wrote results/corners.png, results/accuracy.png, docs/overview.svg")


if __name__ == "__main__":
    main()
