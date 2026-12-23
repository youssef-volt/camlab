"""Render a checkerboard through the camera, so that ground truth is known exactly.

This is a renderer by inverse mapping, not by rasterising polygons: for every pixel,
invert the distortion to get a ray, intersect that ray with the board plane, and ask
which square of the board it landed on. The result is exact for the model in
`pinhole.py` - the only approximation is the supersampling, which is there to keep
the edges from aliasing into the corner detector.

The point is not pretty pictures. It is that the calibration that follows can be
scored against the camera it was rendered with, instead of against a claim.
"""
import math

import numpy as np

from . import pinhole


def board_corners(nx, ny, square_m):
    """Inner-corner grid of a checkerboard in its own frame, z = 0.

    The pattern is (nx + 1) by (ny + 1) squares, so the nx by ny corners that are worth
    using are the ones interior to it, at whole multiples of the square size starting at
    one. A corner on the edge of the printed pattern is an L junction, not a saddle, and
    a detector that claims to find it is finding something else.
    """
    xs, ys = np.meshgrid((np.arange(nx) + 1) * square_m, (np.arange(ny) + 1) * square_m)
    pts = np.stack([xs.ravel(), ys.ravel(), np.zeros(nx * ny)], axis=1)
    return pts


def look_at(eye, target, up=(0.0, 1.0, 0.0)):
    """World-to-camera rotation and translation for a camera at `eye` looking at `target`.

    The up vector must not be parallel to the view direction: a camera looking straight
    down at a board whose up is +z has no defined roll, and the basis below degenerates.
    """
    eye = np.asarray(eye, dtype=float)
    target = np.asarray(target, dtype=float)
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    up = np.asarray(up, dtype=float)
    right = np.cross(forward, up)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    # camera looks along +z, x right, y down
    R = np.stack([right, down, forward], axis=0)
    t = -R @ eye
    return R, t


def render(K, dist, R, t, nx, ny, square_m, size, supersample=2, background=0.35,
           block_rows=None, projection="pinhole"):
    """Render one view. Returns a float image in [0, 1], rows first (v, u).

    ``block_rows`` renders the image in horizontal strips and writes each one into the output, so
    the supersampled ray grid only ever exists for one strip. The image is identical either way -
    the strips do not share any arithmetic - and the peak memory falls with the strip height, which
    is what lets the bench run at full resolution with eight samples per pixel.
    """
    width, height = size
    if block_rows is not None and 0 < block_rows < height:
        out = np.empty((height, width), dtype=float)
        for v0 in range(0, height, block_rows):
            rows = min(block_rows, height - v0)
            out[v0:v0 + rows] = _render_strip(K, dist, R, t, nx, ny, square_m, width, rows,
                                              supersample, background, v_offset=v0,
                                              projection=projection)
        return out
    return _render_strip(K, dist, R, t, nx, ny, square_m, width, height, supersample, background,
                         projection=projection)


def project_equidistant(pts3d, K, R, t):
    """Where the equidistant projection puts a 3D point, in pixels.

    ``pinhole.project`` is the wrong answer for a frame ``render`` drew with ``r = f theta``: the
    pixel radius is the angle, not its tangent, so scoring a fisheye frame against a pinhole
    projection scores the projection difference as if it were a corner error. This is the forward
    map of the same model, so a detected corner can be compared with the corner that was drawn.
    """
    pts3d = np.asarray(pts3d, dtype=float)
    cam = (R @ pts3d.T).T + t
    xy = np.hypot(cam[:, 0], cam[:, 1])
    theta = np.arctan2(xy, cam[:, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(xy > 1e-12, K[0, 0] * theta / xy, 0.0)
    return np.stack([K[0, 2] + cam[:, 0] * scale, K[1, 2] + cam[:, 1] * scale], axis=1)


def _render_strip(K, dist, R, t, nx, ny, square_m, width, height, supersample, background,
                  v_offset=0, projection="pinhole"):
    """One strip of rows, starting at pixel row ``v_offset``."""
    ss = int(supersample)
    us = (np.arange(width * ss) + 0.5) / ss
    vs = (np.arange(height * ss) + 0.5) / ss + v_offset
    uu, vv = np.meshgrid(us, vs)
    uv_d = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1]], axis=-1)
    if projection == "pinhole":
        uv = pinhole.undistort(uv_d, dist)
    elif projection == "equidistant":
        #: a fisheye: the pixel radius *is* the angle, ``r = f theta``, so the ray's tangent is
        #: ``tan(theta)`` and the radius of the pinhole-equivalent image is that tangent. The
        #: distortion coefficients are not applied - this is a different projection and not a bigger
        #: set of them, which is the point of the section that uses it.
        r = np.sqrt(uv_d[..., 0] ** 2 + uv_d[..., 1] ** 2)
        theta = np.minimum(r, 1.5)
        scale = np.where(r > 1e-9, np.tan(theta) / np.maximum(r, 1e-9), 1.0)
        uv = uv_d * scale[..., None]
    else:
        raise ValueError("unknown projection %r" % (projection,))
    rays = np.stack([uv[..., 0], uv[..., 1], np.ones_like(uv[..., 0])], axis=-1)
    Rinv = R.T
    dirs = rays @ Rinv.T
    origin = -Rinv @ t
    dz = dirs[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -origin[2] / dz
    hit = np.isfinite(s) & (s > 0)
    px = origin[None, None, 0] + s * dirs[..., 0]
    py = origin[None, None, 1] + s * dirs[..., 1]
    ix = np.floor(px / square_m).astype(np.int64)
    iy = np.floor(py / square_m).astype(np.int64)
    on_pattern = hit & (ix >= 0) & (ix <= nx) & (iy >= 0) & (iy <= ny)
    # a quiet white border around the pattern, the way a printed target is made
    margin = 0.5 * square_m
    on_paper = hit & (px >= -margin) & (px <= (nx + 1) * square_m + margin) & \
        (py >= -margin) & (py <= (ny + 1) * square_m + margin)
    dark = ((ix + iy) % 2) == 0
    img = np.where(on_pattern & dark, 0.08,
                   np.where(on_pattern, 0.92, np.where(on_paper, 0.92, background)))
    if ss > 1:
        img = img.reshape(height, ss, width, ss).mean(axis=(1, 3))
    return img


def add_chromatic_aberration(img, K, ca_frac=0.0):
    """Lateral chromatic aberration: the red and blue channels are scaled about the principal point.

    A real lens focuses the three wavelengths at slightly different scales, so the red image is
    larger than the green by a fraction of a percent and the blue is smaller. The board is black and
    white, so all three channels carry the same edges - but not in the same place, and a detector that
    sees the grey sum sees a corner smeared by the channel disagreement. ``ca_frac`` is the scale
    difference as a fraction: 0.001 is a tenth of a percent, which is an ordinary achromat.
    """
    if ca_frac <= 0:
        return img.copy()
    height, width = img.shape
    cx, cy = K[0, 2], K[1, 2]
    v, u = np.mgrid[0:height, 0:width].astype(float)

    def scaled(scale):
        # the inverse map: where in the source a channel pixel comes from when that channel is scaled
        us = cx + (u - cx) / scale
        vs = cy + (v - cy) / scale
        return _bilinear(img, us, vs)

    red = scaled(1.0 + ca_frac)
    blue = scaled(1.0 - ca_frac)
    # a colour camera is read through a luma conversion, and that weighting is not symmetric:
    # Rec.709 gives red 0.2126 and blue 0.0722, so a magnified red and a demagnified blue do not
    # cancel in the grey image the detector sees
    return np.clip(0.2126 * red + 0.7152 * img + 0.0722 * blue, 0.0, 1.0)


def _bilinear(img, us, vs):
    height, width = img.shape
    us = np.clip(us, 0.0, width - 1.001)
    vs = np.clip(vs, 0.0, height - 1.001)
    u0 = np.floor(us).astype(np.int64)
    v0 = np.floor(vs).astype(np.int64)
    du = us - u0
    dv = vs - v0
    out = (img[v0, u0] * (1 - du) * (1 - dv) + img[v0, u0 + 1] * du * (1 - dv)
           + img[v0 + 1, u0] * (1 - du) * dv + img[v0 + 1, u0 + 1] * du * dv)
    return out


def add_vignetting(img, K, natural=True, stop_rolloff=0.0):
    """Darken the frame towards its corners, the way a real lens does.

    Two mechanisms, both geometric. The natural one is the cosine-fourth law: a pixel at angle
    ``theta`` off the optical axis collects ``cos^4 theta`` of the light a pixel on the axis does, from
    the projection's own obliquity and the inverse-square fall. The second is the stop: a lens barrel
    with a finite front element starts to clip the off-axis cone, which adds a steeper roll-off beyond
    the angle where the cone no longer fits - modelled here as a smooth fall over the last fifth of the
    field that reaches ``stop_rolloff`` of extra loss at the corner, and zero means an ideal,
    infinitely large front element.

    ``theta`` comes from the pixel radius and the focal length, ``tan theta = r / f``, so a short lens
    on a wide frame is where this bites. The board is black and white, so a darker corner is a corner
    with less contrast, not a corner in the wrong place: what it costs is detector accuracy.
    """
    height, width = img.shape
    fx = K[0, 0]
    cx, cy = K[0, 2], K[1, 2]
    ys, xs = np.mgrid[0:height, 0:width]
    radius = np.hypot(xs - cx, ys - cy)
    theta = np.arctan2(radius, fx)
    gain = np.ones_like(img)
    if natural:
        gain = np.cos(theta) ** 4
    if stop_rolloff > 0.0:
        theta_max = float(theta.max())
        knee = theta_max * (1.0 - 0.2)
        if theta_max > knee:
            fall = np.clip((theta - knee) / (theta_max - knee), 0.0, 1.0)
            # a smooth roll-off past the knee, reaching `stop_rolloff` of extra loss at the corner
            gain = gain * (1.0 - stop_rolloff * 0.5 * (1.0 - np.cos(np.pi * fall)))
    return np.clip(img * gain, 0.0, 1.0)


def vignetting_profile(K, size, natural=True, stop_rolloff=0.0):
    """The gain at the centre and at the frame's corner, for a table."""
    width, height = size
    img = np.ones((height, width))
    out = add_vignetting(img, K, natural=natural, stop_rolloff=stop_rolloff)
    fx = K[0, 0]
    cx, cy = K[0, 2], K[1, 2]
    # the corner pixel's own radius, not the frame's half-diagonal: they differ by a pixel
    corner = math.hypot(width - 1 - cx, height - 1 - cy)
    theta = math.atan2(corner, fx)
    return {"corner_gain": float(out[-1, -1]), "corner_angle_deg": math.degrees(theta),
            "centre_gain": float(out[height // 2, width // 2])}


def read_out(img, bits=None, black=0.0, full_well=1.0, headroom=True):
    """The read-out chain the renderer did not have: a black level, then a converter with `bits`.

    A sensor adds a pedestal before the converter, and the converter has a fixed number of codes for
    the range it covers. ``black`` is that pedestal as a fraction of full scale. ``bits`` is the
    converter; None leaves the chain continuous, so the pedestal can be measured on its own.

    ``headroom`` is how the exposure was set: with it the signal is scaled by ``1 - black`` before the
    pedestal goes on, so the highlights stay inside the range, which is what a camera does. Without it
    the pedestal is added to a signal that already reaches full scale and the bright squares clip.

    What a pedestal costs is not the offset. Every stage of this pipeline is a difference or a
    derivative - the locator minimises the half-turn difference over a patch, the detector works on
    gradients - and a constant cancels in both. What it costs is range: the board's contrast is
    spread over ``(1 - black)`` of the converter instead of all of it, so each code is worth more
    signal than it was.
    """
    img = np.asarray(img, dtype=float)
    if headroom and black:
        # a camera is exposed so the pedestal still leaves the highlights inside the range. Without
        # this the pedestal is added to a signal that already reaches full scale, and the top of every
        # bright square saturates - which is a different fault, and the sweep measures it separately
        img = img * (1.0 - float(black))
    counts = np.clip(img + float(black), 0.0, float(full_well))
    if bits is None:
        return counts
    levels = float(2 ** int(bits) - 1)
    return np.round(counts / float(full_well) * levels) / levels * float(full_well)


def add_noise(img, sigma=0.0, seed=0):
    """Gaussian read noise, the only noise this renderer has."""
    if sigma <= 0:
        return img.copy()
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0.0, sigma, img.shape), 0.0, 1.0)


def add_shot_noise(img, full_well_e=20000.0, read_sigma=0.0, seed=0):
    """The noise a sensor has, rather than a constant: photon shot noise, plus a read floor.

    The renderer's other noise is Gaussian with one sigma for the whole frame, which is what a sensor
    with an infinite well would give. A real pixel counts electrons: ``full_well_e`` of them at
    saturation, so a pixel at intensity ``I`` counts ``I * full_well_e`` of them and its own noise is
    the square root of that, ``sqrt(I / full_well_e)`` in intensity units. The noise is therefore
    larger on the bright square than on the dark background and scales with exposure, and ``read_sigma``
    is the floor that stays when there is no light at all.
    """
    rng = np.random.default_rng(seed)
    i = np.clip(img, 0.0, 1.0)
    shot = np.sqrt(i / float(full_well_e))
    return np.clip(i + rng.normal(0.0, 1.0, i.shape) * shot
                   + rng.normal(0.0, read_sigma, i.shape), 0.0, 1.0)


def add_fixed_pattern(img, gain_sigma=0.0, offset_sigma=0.0, seed=0):
    """Per-pixel gain and offset: the noise a sensor has that no amount of frames removes.

    Every other noise in this file is drawn fresh for each frame, so averaging frames takes it down
    as the root of their number. A real sensor's pixels do not each have the same gain and the same
    dark level, and that pattern is the same in every frame the camera ever takes - which is why it
    survives averaging, and why the cure is a flat field rather than more light. ``gain_sigma`` is the
    standard deviation of the multiplicative part about unity and ``offset_sigma`` the standard
    deviation of the additive one, both as a fraction of full scale.

    The pattern is drawn from ``seed`` alone, so passing the same seed for every view of one camera is
    the honest model: the same pixels are wrong in the same way in every frame.
    """
    rng = np.random.default_rng(seed)
    gain = 1.0 + rng.normal(0.0, gain_sigma, img.shape)
    offset = rng.normal(0.0, offset_sigma, img.shape)
    return np.clip(img * gain + offset, 0.0, 1.0)


def add_dark_current(img, rate_per_s=0.0, exposure_s=0.0, nonuniformity=0.0, seed=0):
    """Thermal electrons, which accumulate with the exposure and differ from pixel to pixel.

    A pixel with no light on it still fills: the junction's own thermal carriers accumulate at
    ``rate_per_s`` of full scale per second, so the offset is ``rate_per_s * exposure_s`` and it is
    the same in every pixel only to within the sensor's own spread. ``nonuniformity`` is that spread
    as a fraction of the dark level, and it is the half that matters: a uniform offset is a pedestal,
    and the readout section already prices a pedestal at nothing because every stage here is a
    difference or a derivative. The pattern is drawn from ``seed`` alone, so the same pixels are dark
    in the same way in every frame - which is why this is a flat field's job and not an average's,
    exactly like the fixed-pattern noise above.

    The rate is supplied, not measured: a room-temperature CMOS sensor is around a hundred electrons
    per second per pixel against a twenty-thousand-electron well, so the dark level at a millisecond
    exposure is nothing and at a second it is not.
    """
    if rate_per_s <= 0.0 or exposure_s <= 0.0:
        return img.copy()
    if nonuniformity < 0.0:
        raise ValueError("a nonuniformity is not negative")
    dark = rate_per_s * exposure_s
    rng = np.random.default_rng(seed)
    per_pixel = dark * (1.0 + rng.normal(0.0, nonuniformity, img.shape))
    return np.clip(img + per_pixel, 0.0, 1.0)


def tilt_views(tilt_deg=21.0, nx=9, ny=6, square_m=0.025, n=8, seed=7, distance=0.45):
    """A ring of poses at a chosen tilt, for measuring where the lattice stops working.

    ``tilt_deg`` is the angle between the board normal and the line to the camera: zero is straight
    down at the board, ninety is level with it. ``default_views`` builds a ring at about 21 degrees;
    this builds one at any angle, holding the distance to the board centre fixed so the board stays
    in the frame while the view gets more oblique.
    """
    rng = np.random.default_rng(seed)
    cx, cy = (nx * square_m) / 2.0, (ny * square_m) / 2.0
    target = np.array([cx, cy, 0.0])
    th = np.deg2rad(tilt_deg)
    views = []
    for k in range(n):
        ang = 2.0 * np.pi * k / n
        d = distance * (0.94 + 0.12 * rng.random())
        eye = target + np.array([d * np.sin(th) * np.cos(ang),
                                 d * np.sin(th) * np.sin(ang),
                                 d * np.cos(th)])
        R, t = look_at(eye, target)
        views.append({"R": R, "t": t, "eye": eye})
    return views


def default_views(nx=9, ny=6, square_m=0.025, n=12, seed=7):
    """A ring of poses around the board, the way a hand-held calibration sweeps it.

    The poses are not random: the tilt is bounded so that neighbouring corners stay
    neighbours in the image, which is the assumption the lattice ordering makes.
    """
    rng = np.random.default_rng(seed)
    cx, cy = (nx * square_m) / 2.0, (ny * square_m) / 2.0
    target = np.array([cx, cy, 0.0])
    views = []
    for k in range(n):
        ang = 2.0 * np.pi * k / n
        r = 0.10 + 0.07 * rng.random()
        eye = target + np.array([r * np.cos(ang), r * np.sin(ang), 0.36 + 0.06 * rng.random()])
        R, t = look_at(eye, target)
        views.append({"R": R, "t": t, "eye": eye})
    return views


def _rotate_about(axis, angle):
    """Rodrigues rotation matrix for a unit axis and an angle, radians."""
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    return np.array([
        [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
        [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
        [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ])


def render_exposed(K, dist, R, t, nx, ny, square_m, size, exposure_s=0.0, omega_rad_s=0.0,
                   axis=(0.0, 1.0, 0.0), samples=4, supersample=2, background=0.35):
    """Render one view as a finite exposure sees it: the frame integrated over the shutter.

    A real camera collects light for the whole exposure, so a camera that is moving while the shutter
    is open smears the board along the motion by ``f * omega * exposure_s`` pixels. This is that
    integral, done as the mean of ``samples`` instantaneous frames spread evenly across the open
    window - a box filter, which is what a shutter is - each rendered through the pose of its own
    instant, the same rotation-about-the-camera-centre that ``render_rolling`` uses.

    ``exposure_s = 0`` is an instantaneous frame and reproduces ``render`` exactly. ``samples`` is the
    resolution of the integral and not a knob on the answer: at four samples a 2 ms exposure already
    agrees with eight to a hundredth of a pixel.
    """
    if exposure_s <= 0.0 or omega_rad_s == 0.0:
        return render(K, dist, R, t, nx, ny, square_m, size, supersample=supersample,
                      background=background)
    if samples < 1:
        raise ValueError("an exposure needs at least one sample")
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    out = np.zeros((size[1], size[0]), dtype=float)
    for i in range(samples):
        # the centre of each sub-interval, so the mean is the mean over the open window
        Rot = _rotate_about(axis, omega_rad_s * ((i + 0.5) / samples) * exposure_s)
        out += render(K, dist, Rot @ R, Rot @ t, nx, ny, square_m, size, supersample=supersample,
                      background=background)
    return out / float(samples)


def render_rolling(K, dist, R, t, nx, ny, square_m, size, row_time_s=0.0, omega_rad_s=0.0,
                   axis=(0.0, 1.0, 0.0), supersample=2, background=0.35):
    """Render one view as a rolling shutter sees it: every row at its own instant.

    A rolling-shutter sensor exposes and reads one row at a time, so row ``v`` sees the camera pose
    at ``v * row_time_s`` rather than at the start of the frame. With the camera turning at
    ``omega_rad_s`` about ``axis`` during the readout, each row is rendered through the pose of its
    own instant, and the image of a static board shears.

    The renderer is an inverse map, so this is a loop over rows rather than a warp: one row of rays
    per instant, which is exact for the model and costs the same total number of rays as a
    global-shutter frame. ``row_time_s = 0`` is the global shutter and reproduces ``render`` exactly.
    """
    height, width = size
    if row_time_s <= 0.0 or omega_rad_s == 0.0:
        return render(K, dist, R, t, nx, ny, square_m, size, supersample=supersample,
                      background=background)
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    out = np.empty((height, width), dtype=float)
    for v in range(height):
        # the axis is in camera coordinates, so (0, 1, 0) - the camera's own down axis - is a pan,
        # which is the motion that shears a rolling-shutter frame. The rotation is about the camera's
        # own centre, so the translation turns with it: keeping t fixed would rotate the orientation
        # without moving the camera, which is not a motion any mount makes.
        Rot = _rotate_about(axis, omega_rad_s * v * row_time_s)
        out[v] = _render_strip(K, dist, Rot @ R, Rot @ t, nx, ny, square_m, width, 1, supersample,
                               background, v_offset=v)
    return out

def add_defocus(img, sigma_px=0.0):
    """Blur the frame the way a lens that is not focused does, with a Gaussian point spread.

    The renderer is a pinhole: every point of the board maps to a point of the sensor. A real lens
    images a point as a disc whose size is the circle of confusion, and at a small defocus that disc
    is close enough to a Gaussian that this is the standard way to render it. ``sigma_px`` is the
    standard deviation of that blur in pixels, so the disc's diameter is about ``4 * sigma_px``.

    The kernel is separable and normalised, and the frame is padded by reflection, so the border does
    not darken: a blur that eats the edge is a different artefact from the one being priced here.
    """
    sigma = float(sigma_px)
    if sigma <= 0.0:
        return img.copy()
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    out = np.apply_along_axis(lambda row: np.convolve(np.pad(row, radius, mode="reflect"), k,
                                                      mode="valid"), 1, img)
    out = np.apply_along_axis(lambda col: np.convolve(np.pad(col, radius, mode="reflect"), k,
                                                      mode="valid"), 0, out)
    return np.clip(out, 0.0, 1.0)


def circle_of_confusion_px(K, size, sensor_width_m, aperture_m, focus_m, object_m):
    """The blur a defocused object of a given distance gets, in pixels, from the thin-lens formula.

    For a lens of focal length ``f`` focused at ``focus_m``, an object at ``object_m`` is imaged as a
    disc of diameter ``c = A f |z - z_f| / (z (z_f - f))`` on the sensor, where ``A`` is the aperture
    diameter. The sensor's pixel pitch is ``sensor_width_m / width``, so the diameter in pixels is
    ``c`` over that pitch, and the Gaussian that matches a disc of that diameter has a standard
    deviation of about a quarter of it. The focal length in metres comes from ``K`` and the pitch
    rather than from a second constant, so the arithmetic and the camera cannot disagree.
    """
    width = float(size[0])
    pitch = float(sensor_width_m) / width
    f = float(K[0, 0]) * pitch
    z, zf, A = float(object_m), float(focus_m), float(aperture_m)
    if z <= 0.0 or zf <= 0.0 or abs(zf - f) < 1e-12:
        raise ValueError("the thin-lens formula needs a positive distance and a focus past f")
    c = A * f * abs(z - zf) / (z * (zf - f))
    return 0.25 * c / pitch

