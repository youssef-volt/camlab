"""Command line: render a board, detect its corners, calibrate, or run the whole benchmark."""
import argparse
import json
import os

import numpy as np

from . import bench, calibrate as cb, detect as dt, pinhole, render as rd


def cmd_render(args):
    """Write a rendered view as a PNG, with the true corners drawn on it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    K = bench.TRUE_K
    dist = bench.TRUE_DIST
    views = rd.default_views(n=max(args.view + 1, 1))
    v = views[args.view]
    nx, ny, square = bench.BOARD
    img = rd.render(K, dist, v["R"], v["t"], nx, ny, square, bench.SIZE,
                    supersample=args.supersample)
    corners = rd.board_corners(nx, ny, square)
    px, _ = pinhole.project(corners, K, dist, v["R"], v["t"])
    os.makedirs(args.out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
    ax.plot(px[:, 0], px[:, 1], "r+", ms=6, mew=0.8)
    ax.set_axis_off()
    path = os.path.join(args.out, "view_%02d.png" % args.view)
    fig.tight_layout(pad=0.1)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("wrote %s, %d corners in view" % (path, len(px)))
    return path


def cmd_detect(args):
    """Detect and label the corners of one rendered view, and report the residual."""
    K = bench.TRUE_K
    dist = bench.TRUE_DIST
    nx, ny, square = bench.BOARD
    views = rd.default_views(n=max(args.view + 1, 1))
    v = views[args.view]
    img = rd.render(K, dist, v["R"], v["t"], nx, ny, square, bench.SIZE,
                    supersample=args.supersample)
    pts = dt.find_corners(img)
    grid, mask = dt.lattice(pts, nx, ny)
    if grid is None:
        print("the lattice step could not label this view")
        return None
    ref = np.array([dt.refine_symmetry(img, p[0], p[1]) for p in grid.reshape(-1, 2)])
    ref = np.where(np.isfinite(ref), ref, 0.0)
    truth, _ = pinhole.project(rd.board_corners(nx, ny, square), K, dist, v["R"], v["t"])
    err = np.linalg.norm(ref[mask.reshape(-1)] - truth[mask.reshape(-1)], axis=1)
    out = {"view": args.view, "detected": int(len(pts)), "labelled": int(mask.sum()),
           "median_err_px": float(np.median(err)), "max_err_px": float(err.max())}
    if args.json:
        print(json.dumps(out, indent=1))
        return out
    print("view %d: %d detections, %d labelled of %d" % (args.view, len(pts), mask.sum(),
                                                         nx * ny))
    print("corner error against the truth: median %.3f px, worst %.3f px"
          % (out["median_err_px"], out["max_err_px"]))
    return out


def cmd_calibrate(args):
    """Calibrate from rendered views and print the recovered camera next to the true one."""
    rep = bench.one(noise=args.noise, n_views=args.views, seed=args.seed,
                    bad_view=args.bad_view, bad_jitter_px=args.bad_jitter)
    if args.json:
        print(json.dumps(rep, indent=1))
        return rep
    if not rep.get("ok"):
        print("calibration failed: %s" % rep.get("error", "not enough usable views"))
        _print_unlabelled(rep)
        return rep
    K, dist = bench.TRUE_K, bench.TRUE_DIST
    print("views used        %d of %d rendered" % (rep["views_used"], args.views))
    print("reprojection rms  %.3f px" % rep["rms_px"])
    print("")
    print("        true      found     error")
    print("fx  %8.2f  %8.2f  %+7.2f px" % (K[0, 0], rep["fx"], rep["fx_err_px"]))
    print("fy  %8.2f  %8.2f  %+7.2f px" % (K[1, 1], rep["fy"], rep["fy_err_px"]))
    print("cx  %8.2f  %8.2f  %+7.2f px" % (K[0, 2], rep["cx"], rep["cx_err_px"]))
    print("cy  %8.2f  %8.2f  %+7.2f px" % (K[1, 2], rep["cy"], rep["cy_err_px"]))
    print("k1  %8.4f  %8.4f  %+7.4f" % (dist[0], rep["dist"][0], rep["dist"][0] - dist[0]))
    print("k2  %8.4f  %8.4f  %+7.4f" % (dist[1], rep["dist"][1], rep["dist"][1] - dist[1]))
    print("p1  %8.4f  %8.4f  %+7.4f" % (dist[2], rep["dist"][2], rep["dist"][2] - dist[2]))
    print("p2  %8.4f  %8.4f  %+7.4f" % (dist[3], rep["dist"][3], rep["dist"][3] - dist[3]))
    per = rep.get("view_rms_px") or []
    if per:
        worst = sorted(range(len(per)), key=lambda k: -per[k])[:3]
        print("")
        print("per-view reprojection rms, worst first")
        for k in worst:
            print("  view %-3d %6.3f px" % (rep["view_indices"][k], per[k]))
        print("  all %d views, median %.3f px, worst %.3f px"
              % (len(per), float(np.median(per)), max(per)))
    _print_unlabelled(rep)
    return rep


def _print_unlabelled(rep):
    if rep["views_unlabelled"]:
        print("views the lattice could not label: " + ", ".join(str(k) for k in rep["views_unlabelled"]))


#: every section `bench --only` accepts, in one place so a test can hold the report to it.
ONLY_CHOICES = ["noise", "views", "ridge", "render", "tilt", "tiltfail", "ca", "seeds", "k3", "wide", "widesmall", "widefield", "fisheye", "fisheye_model", "vignette", "vignette_margin", "prism", "rs", "rsfix", "exposure", "readout", "fpn", "dark", "defocus"]


def cmd_bench(args):
    """Every table in the README, written to results/ and printed."""
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "calibration.json")
    rep = {}
    if os.path.exists(path):
        with open(path) as fh:
            rep = json.load(fh)          # a run with --only keeps the sections it did not redo
    rep["settings"] = {"true_K": bench.TRUE_K.tolist(), "true_dist": list(bench.TRUE_DIST),
                       "size": list(bench.SIZE), "board": list(bench.BOARD)}
    seeds = tuple(range(args.seeds))
    if not args.only or "noise" in args.only:
        rep["noise"] = bench.noise_sweep(n_views=args.views, seeds=seeds)
        rep["noise_views"] = args.views
        rep["noise_seeds"] = len(seeds)
    if not args.only or "views" in args.only:
        rep["views"] = bench.views_sweep(seeds=seeds)
        rep["views_seeds"] = len(seeds)
    if not args.only or "render" in args.only:
        rep["render"] = bench.render_sweep()
    if not args.only or "readout" in args.only:
        rep["readout"] = bench.readout_sweep()
    if not args.only or "fpn" in args.only:
        rep["fpn"] = bench.fpn_sweep()
    if not args.only or "dark" in args.only:
        rep["dark"] = bench.dark_sweep()
    if not args.only or "tilt" in args.only:
        rep["tilt"] = bench.tilt_sweep()
    if not args.only or "tiltfail" in args.only:
        rep["tilt_fail"] = bench.tilt_failures()
    if not args.only or "ca" in args.only:
        rep["ca"] = bench.ca_sweep()
    if not args.only or "prism" in args.only:
        rep["prism"] = bench.prism_sweep()
    if not args.only or "vignette" in args.only:
        rep["vignette"] = bench.vignette_sweep()
    if not args.only or "vignette_margin" in args.only:
        rep["vignette_margin"] = bench.vignette_margin_sweep()
    if not args.only or "exposure" in args.only:
        rep["exposure"] = bench.exposure_sweep()
    if not args.only or "k3" in args.only:
        rep["k3"] = bench.k3_sweep()
    if not args.only or "widesmall" in args.only:
        rep["wide_small_board"] = bench.wide_small_board_sweep()
    if not args.only or "widefield" in args.only:
        rep["wide_field"] = bench.wide_field_rows()
    if not args.only or "wide" in args.only:
        rep["wide_k3"] = bench.wide_k3_sweep()
    if not args.only or "fisheye" in args.only:
        rep["fisheye"] = bench.fisheye_sweep()
    if not args.only or "fisheye_model" in args.only:
        rep["fisheye_model"] = bench.fisheye_model_rows()
    if not args.only or "seeds" in args.only:
        rep["render_seeds"] = bench.render_seed_sweep()
    if not args.only or "rs" in args.only:
        rep["rs"] = bench.rs_sweep(seeds=seeds)
    if not args.only or "rsfix" in args.only:
        rs_seeds = seeds[:2]
        rep["rs_fix"] = bench.rs_corrected_sweep(seeds=rs_seeds)
        rep["rs_motion"] = bench.rs_motion_error(seeds=rs_seeds)
    if not args.only or "defocus" in args.only:
        rep["defocus"] = bench.defocus_sweep()
        rep["defocus_optics"] = bench.defocus_optics()
        rep["defocus_focal"] = bench.defocus_focal()
    if not args.only or "ridge" in args.only:
        rep["ridge"] = bench.k1_k2_ridge(n_views=args.views, seeds=seeds)
    with open(path, "w") as fh:
        json.dump(rep, fh, indent=1)
    md = bench.to_markdown(rep)
    with open(os.path.join(args.out, "calibration.md"), "w") as fh:
        fh.write(md + "\n")
    # the file keeps every section; the print is the section this run re-ran, so a `--only` command
    # prints the table it measured rather than every table the cache is carrying
    print(bench.to_markdown(rep, only=args.only))
    return rep


def main():
    p = argparse.ArgumentParser(prog="camlab")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="render one view of the board to results/")
    r.add_argument("--view", type=int, default=0)
    r.add_argument("--supersample", type=int, default=4)
    r.add_argument("--out", default="results")
    r.set_defaults(func=cmd_render)

    d = sub.add_parser("detect", help="detect and label the corners of one view")
    d.add_argument("--view", type=int, default=0)
    d.add_argument("--supersample", type=int, default=4)
    d.add_argument("--json", action="store_true")
    d.set_defaults(func=cmd_detect)

    c = sub.add_parser("calibrate", help="calibrate from rendered views and score the result")
    c.add_argument("--views", type=int, default=12)
    c.add_argument("--noise", type=float, default=0.005)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--bad-view", type=int, default=None,
                   help="spoil one view on purpose: which one (0-based)")
    c.add_argument("--bad-jitter", type=float, default=2.0,
                   help="how far to scatter that view's corners, px rms (with --bad-view)")
    c.add_argument("--json", action="store_true")
    c.set_defaults(func=cmd_calibrate)

    b = sub.add_parser("bench", help="every table in the README, into results/")
    b.add_argument("--out", default="results")
    b.add_argument("--only", nargs="+", choices=ONLY_CHOICES)
    b.add_argument("--seeds", type=int, default=3, help="seeds per row, starting at 0")
    b.add_argument("--views", type=int, default=8, help="views per calibration in the sweeps")
    b.set_defaults(func=cmd_bench)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
