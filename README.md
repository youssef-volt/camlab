# camlab

<p align="center">
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-0b7285?style=flat-square">
  <img alt="deps" src="https://img.shields.io/badge/deps-numpy%20%C2%B7%20matplotlib-0b7285?style=flat-square">
  <img alt="calibration" src="https://img.shields.io/badge/calibration-ground%20truth-1f6f43?style=flat-square">
  <img alt="code licence" src="https://img.shields.io/badge/code%20licence-MIT-1f6f43?style=flat-square">
  <img alt="ci" src="https://github.com/youssef-volt/camlab/actions/workflows/ci.yml/badge.svg">
</p>

Calibrate a camera from checkerboard views, then score the answer against the camera the images were
rendered with. Every number here is measured against a known ground truth, not against a claim.

<p align="center">
  <a href="docs/index.html"><b>Demo page</b></a>
</p>

<p align="center">
  <img src="docs/overview.svg" alt="a square grid as the lens draws it in orange with the pinhole version dashed behind it, the barrel bow visible at the edges, beside the measured focal error, reprojection rms and the k2 spread" width="880">
</p>

A checkerboard, a pinhole model with two radial and two tangential distortion terms, a corner detector
that works to a tenth of a pixel, and the standard two-stage calibration: Zhang's closed form for the
intrinsics, then one Gauss-Newton over everything. The camera is synthetic, so the truth is known
exactly, which is the only way to say what a calibration is worth.

## Run it

```bash
pip install numpy matplotlib
python3 -m camlab calibrate --views 8 --noise 0.005      # one calibration printed beside the true camera it was rendered with
python3 tests/test_camlab.py
```

## What it measures

| stage | what it does |
| --- | --- |
| render | the board is drawn by inverse mapping: for every pixel, invert the distortion, take the ray, intersect the board plane, ask which square it landed on. Supersampled, with a quiet white border |
| detect | Harris response, non-maximum suppression, a saddle fit for the whole-pixel answer, then a symmetry refinement for the subpixel one |
| label | the corner set is ordered into an (i, j) grid by a local basis and growth that follows the perspective, so a view that misses a corner still contributes the ones it has |
| calibrate | a homography per view by DLT, Zhang's closed form, then one Gauss-Newton over four intrinsics, four distortion terms and six pose numbers per view |

## Results

| views | focal error | principal point error | k1 error | k2 error |
| --- | --- | --- | --- | --- |
| 4 | 0.88 px | 2.18 px | 0.0061 | 0.0327 |
| 8 | 0.72 px | 0.45 px | 0.0021 | 0.0530 |
| 12 | 0.74 px | 1.03 px | 0.0048 | 0.0309 |

The true camera is fx = fy = 700, cx = 320, cy = 240, k1 = 0.12, k2 = -0.04, p1 = 0.0008,
p2 = -0.0006, on a 640 by 480 image with a 9 by 6 board of 25 mm squares. Each row is three seeds,
median of the three, 8 views unless the row says otherwise.

<p align="center">
  <img src="results/accuracy.png" alt="left: focal length and principal point error against read noise; right: k2 against k1 for three seeds, with the truth marked" width="960">
</p>

Two things worth reading off that. The intrinsics barely move with noise: the focal length is within
0.70 px with a clean image and 0.85 px at 0.02 grey levels of read noise, which is a noisy sensor for
an 8-bit image. And the principal point is not simply better with more views: four views give 2.18 px,
eight give 0.45 px, twelve give 1.03 px, because the views are drawn from the same ring and the extra
ones do not add new directions. More views of the same place is not more information.

### Corners first

Everything downstream is only as good as the corner positions, so the detector is measured on its own:

<p align="center">
  <img src="results/corners.png" alt="left: every corner the detector finds in one rendered view; right: the 54 board corners labelled, median error 0.085 px against the truth" width="960">
</p>

The left panel is what the detector returns before it knows anything about the board: the 54 real
corners plus the corners of the printed pattern's outer edge, which are real corners of the image but
not of the board. The lattice step keeps the 54 and drops the rest. The right panel is those 54 corners
against the truth: 0.085 px median, 0.18 px worst.

The subpixel step is not the usual quadratic fit. A checkerboard corner is a sharp X, and a quadratic
cannot represent it: fitted to the patch it is pulled towards the flat quadrants, which costs about
0.2 px. What the corner does have is a symmetry, so the refinement looks for the point the patch is
symmetric about, which is exact for this pattern and cheap to search.

That 0.085 px is not the detector's floor, and the way to know is to render more sharply. The renderer
supersamples, so an edge lands on a 1/n pixel grid; if the corners were limited by that grid the error
should fall as n rises:

| samples per pixel | median corner error | p90 | worst |
| --- | --- | --- | --- |
| 2 | 0.128 px | 0.245 px | 0.281 px |
| 4 | 0.085 px | 0.133 px | 0.184 px |
| 8 | 0.076 px | 0.126 px | 0.162 px |

It falls, and then it flattens: 0.128 px at two samples, 0.085 at four and 0.076 at eight. The
headline number is therefore a property of the whole pipeline at four samples per pixel, and about
0.076 px is the detector's own floor at this resolution rather than a limit of the renderer. This
runs at the full 640 by 480: the renderer draws the image in horizontal strips, so eight samples per
pixel no longer has to exist as one array.

### Why k2 wanders, and what that means

Look at the k1 and k2 columns again. k1 comes back within 0.0061 of the truth in every row. k2 does
not: it lands anywhere from -0.037 to -0.130 against a true -0.04, and the three seeds disagree with
each other as much as with the truth.

That is not noise, it is identifiability. For a distortion as mild as this one, over the radius the
board actually covers, k1 and k2 trade against each other almost exactly: increasing k1 and decreasing
k2 leaves the predicted pixel positions nearly unchanged. The fit has no way to separate them, so it
picks whichever combination its starting point leads to, and the reprojection rms is the same for all
three answers (0.094, 0.097, 0.105 px). A calibration that reports k2 without reporting this is
reporting a number the data does not contain.

The practical consequences, which is what the section is for:

- If you only need to undistort an image taken with this lens, any point on the ridge works. The
  pixels move by less than a tenth of a pixel between the three answers.
- If you need k2 itself, for a wider lens or for a lens model you intend to reuse, you need board
  coverage the model can tell apart: corners further into the image, or a stronger distortion. This
  board reaches a corner radius of 195 to 257 px against an image half-diagonal of 400 px, so the
  distortion is only sampled over the middle of the field, which is where the ridge comes from.
- A bigger board is not a one-line experiment. Swapping the pattern for 12 by 9 squares at this
  camera distance pushes it out of the frame: the fit diverges to a 4.8 px rms instead of 0.1, and
  `bench.one(board=...)` now uses the coordinates of the board it actually rendered (it used to fit
  one pattern against another's coordinates). Settling k2 needs the views rebuilt for the bigger
  board, which is its own bench.
- A single calibration run cannot tell you which case you are in. The ridge needs more than one seed,
  which is why `bench.k1_k2_ridge` runs several and prints the rms beside each answer.

### Which view is the bad one

A calibration is usually spoiled by one image, and the overall rms cannot tell you which. `calibrate`
prints the per-view reprojection rms beside the fit, worst first. To see it work, spoil one view on
purpose:

```bash
python3 -m camlab calibrate --views 8 --noise 0.005 --bad-view 5 --bad-jitter 2.0
```
```
per-view reprojection rms, worst first
  view 5    1.897 px
  view 4    0.128 px
  view 6    0.126 px
  all 8 views, median 0.122 px, worst 1.897 px
```

The bad view is fifteen times the next worst, and it is the one that was scattered. The fit pays for
it: k2 goes from -0.037 to -0.142 against a true -0.04, so one bad image is enough to make the
distortion coefficient meaningless while the focal length barely moves.

View numbers are the original zero-based render indices, even if an earlier view failed to label.
The command lists unlabelled view IDs separately; they did not go into the fit. JSON callers can
pair `view_rms_px` with `view_indices` and read dropped IDs from `views_unlabelled`.

Two details worth knowing. The jitter is scatter and not a shift, because a whole-board shift is
absorbed by that view's pose and leaves no residual at all: a shifted board is a different pose, not a
bad image, and no per-view number will catch it. And the per-view numbers are the same residuals the
fit minimises, so the right next step is to drop the worst view and refit, which `calibrate` does not
do for you.

### Where the lattice stops working

The detector finds corners; the lattice decides which corner of the board each one is. It grows the
grid outwards from a seed, so it assumes a corner's neighbours in the image are its neighbours on the
board, and a steeply tilted view is where that stops being true. Every view above is at about 20
degrees off straight down, which is the tilt a hand-held sweep naturally uses. `bench.tilt_sweep`
walks the tilt instead, holding the distance to the board fixed:

```bash
python3 -m camlab bench --only tilt
python3 -m camlab bench --only fisheye
```
```
| tilt from straight down | views labelled | corners found | corners used | corner error |
| --- | --- | --- | --- | --- |
| 20 deg | 16 of 16 | 54 of 54 | 54 | 0.114 px |
| 30 deg | 14 of 16 | 54 of 54 | 54 | 0.086 px |
| 35 deg | 11 of 16 | 53 of 54 | 52 | 0.104 px |
| 40 deg | 5 of 16 | 52 of 54 | 53 | 0.106 px |
| 45 deg | 7 of 16 | 50 of 54 | 48 | 0.089 px |
| 50 deg | 4 of 16 | 49 of 54 | 50 | 0.133 px |
```

Two things are worth reading off it. The detector keeps finding almost the whole board at 50 degrees,
49 of the 54 corners, and the error of the ones it finds barely moves: 0.114 px at 20 degrees and
0.133 at 50. What fails is the ordering, and it fails much earlier than this table said until 20
December: the views that come back labelled fall from sixteen of sixteen at 20 degrees to five at 40,
seven at 45 and four at 50. The ceiling belongs to the lattice rather than to the detector, and it is
not gradual - but it is not a cliff at 45 degrees either, and the previous version of this table
(16 of 16 at 45, 9 of 16 at 50) was counting views the lattice labelled and the homography assignment
then refused. The count that matters is the one that reaches a calibration.

The practical answer is about 40 degrees. Past that, take more views at a gentler tilt. The corners
used column also shows the milder version of the same thing: from 30 degrees on, the lattice drops a
few corners even in the views it does label, 48 to 53 of 54.

### A fifth distortion term, and why this bench cannot show it

The Limits say the model has four distortion terms and "a wide-angle lens needs a different model and
this one would fit it badly". The first half is true; the second is not measured here, and measuring
it says why. The views are rendered with a k3 in the truth - the renderer accepts a fifth term even
though the fit does not - and then calibrated with the four terms the package has:

```
| true k3 | views used | rms reprojection | focal error | principal point error |
| ---: | ---: | ---: | ---: | ---: |
| 0.000 | 12 | 0.097 px | 0.23 px | 1.34 px |
| 0.010 | 12 | 0.097 px | 0.20 px | 1.33 px |
| 0.030 | 12 | 0.097 px | 0.29 px | 1.39 px |
| 0.060 | 12 | 0.097 px | 0.34 px | 1.26 px |
```

Nothing happens. A k3 of 0.06 - a strongly wide-angle lens - moves the rms reprojection by less than
a thousandth of a pixel, and the focal length by less than a tenth of one, because the board only
reaches about 230 px from the principal point in a 640 by 480 image. The k3 term is multiplied by
`r^6` in normalised coordinates, and at r = 0.33 that is a factor of a thousand smaller than the k1
term. The distortion this model cannot represent lives at the corners of the frame, and this bench
never goes there.

It is not for want of trying: a board wide enough to reach the corners of this sensor puts corners
outside the image, where the detector cannot find them, and the calibration degrades for that reason
rather than for the distortion - 3.6 px rms and a focal length 109 px wrong with the board reaching
384 px, at both k3 values. So the honest statement, which is what the Limits now says, is that the
four-term model is adequate at this framing and untested at the framing where a wide lens would show
its fifth term: that needs a bigger sensor or a shorter lens, not a bigger board.

### What one seed cannot say

The renderer's quantisation is quoted as three numbers - 0.128 px at two samples per pixel, 0.085 at
four, 0.076 at eight - and they came from one view at one seed each. Three numbers with no spread
cannot say whether the ordering is the renderer's or the seed's, so `bench.render_seed_sweep` runs
twelve seeds of the same measurement at all three settings:

```
| supersamples | seeds | mean corner error | 95% interval | min | max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 12 | 0.138 px | +/- 0.007 px | 0.122 px | 0.158 px |
| 4 | 12 | 0.087 px | +/- 0.004 px | 0.078 px | 0.102 px |
| 8 | 12 | 0.072 px | +/- 0.005 px | 0.061 px | 0.093 px |
```

The ordering survives on the mean, and each step is several times its own interval: two to four
samples is worth 0.051 px and four to eight 0.015 px, both far outside the +/- 0.004 and +/- 0.005
around them. What does not survive is the claim read as a property of any single image. The seed to
seed spread at four samples is 0.010 px, two thirds of the whole four-to-eight gain, and a paired
comparison over the twelve seeds puts eight samples ahead on average (-0.015 px) but not in every
seed. So "it flattens after four" is a statement about the mean over twelve draws, and the number
worth quoting for this pipeline is 0.087 +/- 0.004 px at four samples rather than 0.085 from one.

This is the one place in the repository where a claim had a distribution behind it and was quoted as a
point. The other tables are still three seeds per row and still medians, and the Limits say so.

### Which gate the steep views fail at

Counting lost views says where the lattice stops, not why. The labelling can report the stage it
reached - too few detections to start, no affine seed set of twelve points, growth that stopped short
of three quarters of the board, or a transposed return, which is not a failure - so the same views can
be attributed instead of counted:

```bash
python3 -m camlab bench --only tiltfail
```
```
| tilt from straight down | views | labelled | transposed | growth stopped short | too few detections | no affine seed | assignment short of corners | assignment residual over |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 deg | 16 | 16 | 7 | 0 | 0 | 0 | 0 | 0 |
| 45 deg | 16 | 7 | 4 | 0 | 0 | 0 | 2 | 7 |
| 50 deg | 16 | 4 | 3 | 6 | 1 | 0 | 1 | 4 |
```

The assignment column is the one this table was missing, and it was missing in the direction that
flatters the pipeline. It is now two columns, because the assignment refuses a view for two different
reasons and only one of them is a missing corner: at 45 degrees seven of the nine refusals are views
that had their corners and lost them to a residual, and two ran out of corners to place. At 45 degrees
the growth step finishes on all sixteen views and the homography assignment then refuses nine of them,
so seven reach a calibration; at 50 degrees twelve views are
lost in three ways: six stopped inside the growth step, one never had enough detections to start, and
five were refused by the assignment after the lattice had returned a grid. Counting only the stages
the lattice reports put 16 of 16 at 45 and 9 of 16 at 50, and both of those numbers were wrong in the
same way: a grid that the assignment then threw away is not a labelled view.

The affine seed never fails at any tilt here: on the views it does label at 50 degrees it still finds a
median of 39 points sitting on an affine grid, well past the twelve it needs. Nor is the detector what
loses them in the growth cases: the views that stopped inside growth had most of the 54 corners in
hand when growth began. Inside growth the only rejection is the half-step radius: it predicts the next corner
by extrapolating the last step along a row, and on a steeply tilted board that extrapolation overshoots
the next corner by more than half a step near the far edge, where the rows are compressed hardest. A
fix would have to change that radius, not the seed, and it would have to survive the corners the
lattice already drops at 45 degrees.

The assignment column also says where a fix is cheapest. Nine of the sixteen views at 45 degrees and
five at 50 are refused after the lattice produced a full grid, which is a residual test against a
homography, not a growth failure: the tolerance is the thing to look at there, and the honest way to
look at it is a view whose labelling is right and whose residual is large anyway, which this bench
does not construct.

The transposed column is the part the labelled column hides: at 20 degrees seven of sixteen views come
back with the board turned a quarter turn, and the retry that transposes the grid is what keeps them.
Without it they would count as lost views at every tilt and the ceiling would look worse than it is.

### What a real lens's colour error costs

The renderer has no lens, and lateral chromatic aberration is the one of that bullet's omissions
that is cheap to put back and worth pricing, because it moves a corner rather than blurring it. A
real lens focuses red and blue at slightly different scales; a colour camera reads the three channels
through a luma conversion whose weights are not symmetric - Rec.709 gives red 0.2126 and blue 0.0722
- so a magnified red and a demagnified blue do not cancel in the grey image the detector sees.
`add_chromatic_aberration` scales the red and blue channels about the principal point by that
fraction, and `bench --only ca` measures the radial bias that survives:

```bash
python3 -m camlab bench --only ca
```
```
| lateral CA | radial bias | corner error | corners found |
| ---: | ---: | ---: | ---: |
| 0.00% | +0.006 px | 0.106 px | 54 |
| 0.05% | +0.007 px | 0.105 px | 54 |
| 0.10% | +0.009 px | 0.104 px | 54 |
| 0.20% | +0.023 px | 0.107 px | 54 |
| 0.40% | +0.049 px | 0.109 px | 54 |
```

The bias is radial, so a calibration absorbs it as a slightly wrong focal length rather than as an
error, and at the aberration of an ordinary achromat, a tenth of a percent, it is 0.009 px - an order
of magnitude below the 0.085 px the renderer's own quantisation costs. A cheap wide lens at 0.4%
reaches 0.049 px, still under that floor. What makes the omission safe here and not in general is the
radius: the bias grows with it, and this 640 by 480 board only reaches about 300 px from the centre,
while the corner of a 12 megapixel frame is 1800 px away, where the same 0.4% lens would be worth
0.3 px. So "no real lens" is a Limits entry that costs nothing at this resolution and would cost a
third of a pixel at a bigger one.

The detector does not lose corners to it at any setting: 54 found in every row, because a symmetric
channel shift is a mild blur rather than a displaced edge. That is the difference between this
omission and the tilt one above, where the loss was whole views.

## A decentred element, and why the residual cannot see it

A lens whose elements do not sit on one axis shifts the image along an axis by an amount that grows
with the square of the radius - Conrady's thin prism. The package's model has four terms and none of
them is that one, so render with the term and calibrate with the model that lacks it:

```bash
python3 -m camlab bench --only prism
```

<!-- prism:start -->
| thin prism | rms reprojection | focal error | principal point error | fitted k1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.000 | 0.097 px | 0.23 px | 1.34 px | 0.1248 |
| 0.002 | 0.098 px | 0.79 px | 1.79 px | 0.1237 |
| 0.005 | 0.098 px | 0.78 px | 6.97 px | 0.1213 |
| 0.020 | 0.095 px | 1.66 px | 27.91 px | 0.1312 |
<!-- prism:end -->

The reprojection error does not move: 0.097 px with no prism, 0.095 px with the largest one, which is
inside the renderer's own floor. The principal point error goes from 1.3 px to 27.9. That
is the whole finding, and it is the one a calibration report cannot show: the fit covers the prism with
a shifted principal point and a slightly different k1, the residuals stay flat because the fitted model
still passes through the corners, and the intrinsics that come out are wrong by tens of pixels in the
one parameter nobody checks when the residual looks good.

So a low reprojection error does not mean the lens was modelled. It means the model had enough freedom
to cover whatever the lens did, and the check that catches a decentred element is the principal point
against an independent measurement - not the residual.

## Vignetting, and why it costs the corner position nothing

The Limits said there is no vignetting in the renderer. A real lens darkens towards the edge twice
over: the cosine-fourth law, because an off-axis pixel sees the aperture obliquely and further away,
and the stop's own roll-off once the front element stops fitting the off-axis cone. `add_vignetting`
does both, with `tan theta = r / f` for the angle, and the measurement is paired: the same corner is
located twice, once in the image as rendered and once with the fall-off applied, so the renderer's
quantisation and the read noise cancel and what is left is the fall-off's doing.

```bash
python3 -m camlab bench --only vignette
```

<!-- vignette:start -->
| lens fall-off at the frame corner | corner gain | corner shift, centre 120 px | 120-200 px | 200 px out |
| ---: | ---: | ---: | ---: | ---: |
| natural only | 0.57 | 0.002 px | 0.003 px | 0.004 px |
| natural + 20% stop | 0.46 | 0.002 px | 0.003 px | 0.004 px |
| natural + 50% stop | 0.29 | 0.002 px | 0.003 px | 0.004 px |
<!-- vignette:end -->

The frame corner sits 30 degrees off axis here, so the natural law alone takes it to 57% of the centre
and a 50% stop takes it to 29%. That is a factor of three and a half in contrast, and the corner moves
by less than a hundredth of a pixel - below the renderer's own 0.085 px floor, and identical to three
decimals across the three fall-offs. The reason is in the locator: `refine_symmetry` finds a corner
from the symmetry of the neighbourhood, which a smooth gain ramp does not disturb, and across a
corner's five-pixel support the ramp is under a percent per pixel.

So vignetting is a photometric effect and not a geometric one, and this bench cannot see it. What it
would cost is detection margin rather than position - an edge dark enough to fall under the threshold -
and this board at this exposure never gets there. That is a statement about this board, not about
every board, and the Limits say so. The section below turns the light down until the margin does end,
and finds that the fall-off is not what spends it.

## Where the detection margin ends, and why the fall-off does not spend it

The section above says the fall-off is photometric, and that what it would cost is detection margin
rather than position. That is testable: raise the read noise until the pipeline stops placing views
and watch whether the fall-off gets there first. Three arms, the same six views and the same seeds,
scored by the same gate every other table here passes through - the detector finds the board, the
lattice labels it, the homography assignment accepts it. The arms are the frame as rendered, the frame
with a 50% stop on (the corner at 29% of the centre), and a control that dims the whole frame by that
same 0.29, which is the fall-off's brightness loss without its gradient. The gain goes on before the
noise, the way a lens attenuates the light before the sensor adds its own read noise, so the dark
corner really does lose signal to noise rather than scaling its noise down with its signal.

```bash
python3 -m camlab bench --only vignette_margin
```

<!-- vignette-margin:start -->
| read noise (rms) | arm | corner gain | corners found | views placed | corner error |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0.020 | flat | 1.00 | 54 | 6 of 6 | 0.107 px |
| 0.020 | fall-off | 0.29 | 54 | 6 of 6 | 0.101 px |
| 0.020 | dimmed | 0.29 | 53 | 6 of 6 | 0.119 px |
| 0.050 | flat | 1.00 | 54 | 6 of 6 | 0.119 px |
| 0.050 | fall-off | 0.29 | 54 | 6 of 6 | 0.128 px |
| 0.050 | dimmed | 0.29 | 82 | 0 of 6 | none |
| 0.100 | flat | 1.00 | 53 | 6 of 6 | 0.133 px |
| 0.100 | fall-off | 0.29 | 53 | 6 of 6 | 0.133 px |
| 0.100 | dimmed | 0.29 | 700 | 0 of 6 | none |
| 0.150 | flat | 1.00 | 59 | 2 of 6 | 0.169 px |
| 0.150 | fall-off | 0.29 | 60 | 2 of 6 | 0.174 px |
| 0.150 | dimmed | 0.29 | 1051 | 0 of 6 | none |
| 0.200 | flat | 1.00 | 130 | 0 of 6 | none |
| 0.200 | fall-off | 0.29 | 131 | 0 of 6 | none |
| 0.200 | dimmed | 0.29 | 1219 | 0 of 6 | none |
<!-- vignette-margin:end -->

The fall-off does not spend the margin, and the control says why. At every noise level the fall-off
arm places exactly the views the flat arm places - 6 of 6 at 0.020, 0.050 and 0.100, 2 of 6 at 0.150,
none at 0.200 - and the corner error agrees with it to within a hundredth of a pixel. The same 0.29 applied to the
whole frame instead of to the corner costs every view at 0.050, a tenth of the noise the margin
survives. So what the margin is a property of is the contrast across the board as a whole, not the
contrast at one corner of it: a fall-off leaves the centre at full brightness, and the corners it does
dark still sit above the floor the whole frame falls through together. The Limits' sentence is right,
and it now has a boundary - on this board, at this framing and this exposure, the margin ends between
0.100 and 0.150 rms read noise, twenty to thirty times the 0.005 every other table in this file runs
at, and a 50% stop at the frame corner does not move that boundary at all.

What ends it is not the board's corners. At 0.100 the detector still finds 53 to 54 of them and at
0.150 it finds 59, more than the board has; what fails is the placement, and the extra detections are
noise peaks the detector now admits because its floor is relative - 2% of the strongest response - and
the noise has reached it. At 0.200 the flat frame returns 130 detections and places none of the six
views. That is the same mechanism the noise section priced at the low end: this pipeline's read noise
budget is spent on spurious detections long after the real corners have stopped caring.

## A wide lens, and what actually breaks first

The Limits say the four-term model has no k3 and that a wide-angle lens is untested rather than shown
to fit badly, because at this bench's framing the board only reaches 230 px from the centre. That is a
statement about the *framing*, so the honest thing to do is change it: `wide_k3_sweep` brings the
camera closer and shortens the focal length by the same factor, which leaves the board in the same
pixels and multiplies the normalised image radius, so the `r^6` term grows by the sixth power of the
zoom. The true camera keeps its own k1 and k2 and gains a k3 that the four-term fit cannot represent.

```bash
python3 -m camlab bench --only wide
```
```
| lens | focal | board reach | r / f | true k3 | views used | rms reprojection | focal error | principal point error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00x | 700 px | 254 px | 0.36 | 0.00 | 12 | 0.097 px | 0.23 px | 1.34 px |
| 1.00x | 700 px | 254 px | 0.36 | 0.06 | 12 | 0.097 px | 0.34 px | 1.26 px |
| 1.00x | 700 px | 254 px | 0.36 | 0.15 | 12 | 0.097 px | 0.17 px | 1.21 px |
| 0.50x | 350 px | 291 px | 0.83 | 0.00 | 4 | 0.081 px | 0.89 px | 0.56 px |
| 0.50x | 350 px | 291 px | 0.83 | 0.06 | 4 | 0.084 px | 0.87 px | 0.26 px |
| 0.50x | 350 px | 291 px | 0.83 | 0.15 | 4 | 0.083 px | 0.93 px | 0.62 px |
| 0.35x | 245 px | 341 px | 1.39 | 0.00 | 2 | calibration failed | - | - |
| 0.35x | 245 px | 341 px | 1.39 | 0.06 | 2 | calibration failed | - | - |
| 0.35x | 245 px | 341 px | 1.39 | 0.15 | 1 | calibration failed | - | - |
```

The k3 column is still not the story, but the reason changed when the labeller was fixed. At 0.50x
with k3 = 0, where the four-term model is *exactly* right, this pipeline used to read 5.5 px of
residual and a focal length 416 px out; it now reads 0.081 px and 0.9 px, on four views. And k3 stops
mattering the way the Limits always said it would: 0.15 moves the rms from 0.081 to 0.083 px at 0.50x
and leaves 0.097 px at 1.00x, because the board reaches r/f = 0.83 and `r^6` is still small beside
k1's `r^2` there.

What the table shows now is a pipeline that either places a view or refuses it. At 0.50x four of the
twelve views can be assigned to the board, and the calibration is as good as it is at 1.00x; at 0.35x
only one or two can, and the calibration declines rather than returning a camera it cannot justify.
That is the honest shape of the answer for a lens this wide on this board: at 0.35x the board's own
corners reach r/f = 1.39, and the corners that would constrain the fit are the ones outside the board.

The reason the old table read the way it did was the labeller, not the model and not the solver.
`lattice` returns a labelling defined only up to the grid's symmetries, which is sound if every view
rolls the same way - and at a wide framing the growth sometimes starts at the far corner, and
sometimes doubles back and takes the same corner twice. The calibration was then asked to reconcile
correspondences that disagree between views, and it did the best it could with them. Fixing only the
correspondence, with the truth in hand, moved the focal error from 434.7 px to 6.2 px: that is what
said where the fault was. `assign_by_homography` is the same idea without the truth - it fits the
homography the confident labels define, projects the whole board through it, attaches each detection
to the board corner it lands nearest one to one, and refuses the view when the residuals say that
assignment is not a lattice. That is what turns 434.7 px into 0.9 px.

The corner error could not see any of this, which is why it was read as exoneration: it measures how
good a corner is, never whether it is attached to the right one.

## Estimating the rate from the images, instead of being given it

The Limits say the correction "tolerates a pan rate wrong by a fifth" and that "what is not modelled
is estimating that rate from the images". The shear is a horizontal displacement linear in the row,
so after a calibration that assumed a global shutter the residual of each view against its own fitted
pose is a line in `v`, and its slope is the rate: `dx = f omega (v - v_c) t_row`. Fitting that line
per view and taking the median, with the sign the view's sweep direction gives it, is the estimate.
Only the images and the calibration are used - no true pose, no true rate.

```bash
python3 -c "from camlab import bench; print(bench.rs_estimate_markdown(bench.rs_estimate_sweep()))"
```
```
| Readout | Rate estimated | Reprojection rms: none / true rate / estimated | Focal error: none / true rate / estimated |
| ---: | ---: | ---: | ---: |
| 2.4 ms | 0.23 rad/s | 0.131 / 0.098 / 0.107 px | 0.9 / 1.2 / 1.0 px |
| 7.2 ms | 0.21 rad/s | 0.270 / 0.099 / 0.142 px | 6.4 / 0.5 / 1.5 px |
| 14.4 ms | 0.21 rad/s | 0.513 / 0.100 / 0.244 px | 21.6 / 1.0 / 2.8 px |
```

The rate comes back as 0.21 rad/s against the 1.00 the frames were rendered with, and that is the
finding rather than a failure of the arithmetic: the calibration is free to move its poses, and a pose
rotation absorbs most of a shear, so the residual left for the estimate is a fifth of the motion.
Against the true poses the same estimator returns 1.02 rad/s, which is the check that it is the free
pose and not the estimator.

What saves the pipeline is that the correction does not need the rate to be right. Built on 0.21 rad/s
it still takes the 14.4 ms readout from 21.6 px of focal error to 2.8, against 1.0 for the true rate,
and the reprojection rms from 0.513 to 0.244 against 0.100. So a pipeline can estimate the rate from
its own residual, be wrong by a factor of five, and still recover most of what the correction is
worth. That is a much weaker requirement than knowing the motion in advance, and it is the answer to
the Limits entry: the estimation is not the hard part, and being wrong about it is not fatal either.

## The locator's patch radius, which was chosen rather than measured

The pipeline refines every labelled corner with `detect.refine_symmetry`, and that function compares
a patch against its own half turn. The patch is 4 pixels in radius, and the Limits' claim that "a
better detector would [buy more]" leaves the question of whether this locator is already the one it
is - the radius was a number somebody typed. Each view is rendered once and every radius is measured
on the same image and the same detected lattice, so this is about the radius and nothing else.

```bash
python3 -c "from camlab import bench; print(bench.symmetry_radius_markdown(bench.symmetry_radius_sweep(radii=(4,6,8,10,12), supersample=4)))"
```
```
| patch radius | views | median corner error |
| ---: | ---: | ---: |
| 4 px | 4 | 0.0864 px |
| 6 px | 4 | 0.0796 px |
| 8 px | 4 | 0.0703 px |
| 10 px | 4 | 0.0698 px |
| 12 px | 4 | 0.0730 px |
```

And at the renderer's two-samples-per-pixel setting, where the corner error is larger and the floor is
further away:

```bash
python3 -c "from camlab import bench; print(bench.symmetry_radius_markdown(bench.symmetry_radius_sweep(radii=(4,6,8,10,12), supersample=2)))"
```
```
| patch radius | views | median corner error |
| ---: | ---: | ---: |
| 4 px | 4 | 0.1571 px |
| 6 px | 4 | 0.1582 px |
| 8 px | 4 | 0.1444 px |
| 10 px | 4 | 0.1448 px |
| 12 px | 4 | 0.1399 px |
```

The default is not the best radius. At four samples per pixel the median corner error falls from
0.0864 px at the shipped 4 to 0.0698 px at 10, then turns back up at 12 - 0.0730 px - which is the
patch reaching into the neighbouring corners, where a half turn does not map the board onto itself.
So there is an interior optimum, it is not where the default sits, and the gain from moving is 19% of
the corner error, which is larger than the gap between the four-sample renderer and the detector's
floor that the Limits quote. At two samples the same shape appears with a shallower slope.

This window does not change the default, on purpose: the radius feeds every corner in every table in
this file, so switching it means regenerating the whole bench and re-reading every number, which is
its own window's work. What is measured here is that the switch is worth making and where it should
land.

## The noise a sensor has, against the noise this renderer has

The Limits say there is no sensor here, and the renderer's noise is one of the places that shows: a
Gaussian sigma for the whole frame, which is what a pixel with an infinite well would give. A real
pixel counts electrons, so its noise is the square root of what it counts - larger on the bright
square than on the dark background, and smaller as the light falls.

```bash
python3 -c "from camlab import bench; print(bench.shot_noise_markdown(bench.shot_noise_sweep()))"
```
```
<!-- shot-noise:start -->
| noise sigma | exposure | noise model | median corner error | focal length error |
| ---: | ---: | --- | ---: | ---: |
| 0.005 | 1.00x | constant sigma | 0.123 px | 0.85 px |
| 0.005 | 1.00x | shot noise | 0.127 px | 0.80 px |
| 0.005 | 0.50x | constant sigma | 0.123 px | 0.66 px |
| 0.005 | 0.50x | shot noise | 0.129 px | 0.79 px |
| 0.005 | 0.25x | constant sigma | 0.125 px | 0.96 px |
| 0.005 | 0.25x | shot noise | 0.126 px | 0.78 px |
| 0.020 | 1.00x | constant sigma | 0.125 px | 0.96 px |
| 0.020 | 1.00x | shot noise | 0.127 px | 0.80 px |
| 0.020 | 0.50x | constant sigma | 0.118 px | 1.10 px |
| 0.020 | 0.50x | shot noise | 0.129 px | 0.79 px |
| 0.020 | 0.25x | constant sigma | 0.139 px | 1.38 px |
| 0.020 | 0.25x | shot noise | 0.126 px | 0.78 px |
<!-- shot-noise:end -->
```

At the low sigma the two models agree to 0.006 px at every exposure, so on this board the noise model
is not what decides the corner error - the renderer's own quarter-pixel grid is, at 0.085 px, and both
of these sit a little above it. Where they part is the strong-noise row at a quarter exposure: the
constant sigma goes to 0.139 px and the shot model stays at 0.126, because the constant one keeps its
sigma while the board it is riding on gets fainter, and the shot one fades with it. So a constant sigma
at a matched mean is the pessimistic model for a dim frame and the optimistic one for a bright one, and
the error it causes is 0.013 px - a tenth of the corner error, on the worst row, at four times the
renderer's floor.

The focal column is not a finding: it moves by more than the effect does, on two seeds per row, so
what is here is the corner error and the noise model's own closed form (a flat patch at half intensity
measures 0.00501 against the predicted 0.005). Separating the intrinsics would need more seeds than a
window has.

## What happens if the fit is given the fifth term it does not have

The section above renders a lens with a k3 in it and fits the four-term model, and nothing happens:
the residual cannot see a fifth term at this board's field. That is the argument for leaving k3 out,
and it is only half the argument. The other half is what happens when the term is put in - which the
fit could not do until now, because `calibrate` took a fixed four. It takes a term count now, so the
same frames can be fitted both ways.

```bash
python3 -c "from camlab import bench; print(bench.k3_fit_markdown(bench.k3_fit_rows()))"
```
```
| camera distance | k3 the frame was drawn with | terms in the fit | field it spans | residual | k1 | k2 | k3 it returned | focal length error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0x | +0.000 | 4 | 20.6 deg | 0.099 px | +0.1322 | -0.0907 | no term | 0.55 px |
| 1.0x | +0.000 | 5 | 20.6 deg | 0.099 px | +0.1449 | -0.3418 | +1.4175 | 0.52 px |
| 1.0x | -0.050 | 4 | 20.6 deg | 0.098 px | +0.1311 | -0.0799 | no term | 0.40 px |
| 1.0x | -0.050 | 5 | 20.6 deg | 0.098 px | +0.1429 | -0.3145 | +1.3232 | 0.37 px |
| 1.4x | +0.000 | 4 | 16.8 deg | 0.102 px | +0.0855 | +0.1859 | no term | 1.08 px |
| 1.4x | +0.000 | 5 | 16.8 deg | 0.102 px | +0.1435 | -1.4152 | +12.2875 | 1.06 px |
| 1.4x | -0.050 | 4 | 16.8 deg | 0.102 px | +0.0821 | +0.2185 | no term | 1.13 px |
| 1.4x | -0.050 | 5 | 16.8 deg | 0.102 px | +0.1441 | -1.4879 | +13.0766 | 1.09 px |
```

The answer is worse than "it does not help". At this board's 20 degrees of field the fifth term is
unidentifiable: a frame drawn with no k3 at all comes back with k3 = +1.42, and one drawn with -0.05
comes back with +1.32, both at the four-term fit's own residual to three decimals. The coefficients
trade against each other - k1 moves from 0.132 to 0.145 and k2 from -0.09 to -0.34 - so what the fit
has done is not find the lens, it has found a direction in which the model does not change the image.
The wider rows are the surprise, and they are the reason the sweep has two distances: moving the
camera back does not widen the field, it narrows it (16.8 degrees against 20.6), and the returned k3
runs to +12 and +13. So the honest statement is stronger than the one the Limits made: a term the
field cannot see is not merely useless, it is a confident nonsense coefficient that moves every other
one with it, and the reason to leave k3 out of a narrow-field fit is that it makes the coefficients a
reader would use worse.

## Limits

- **No real lens.** The camera is a model. There is no lens that was measured and no sensor: the
  renderer produces a clean image with optional Gaussian noise, which is one sigma for the whole
  frame. Shot noise - the square root of what a pixel counts, so larger on the bright square and
  smaller as the light falls - is a switch now (`add_shot_noise`, the section above), and at the same
  mean sigma it moves the corner error by at most 0.013 px on this board, at a quarter exposure where
  the two models disagree most. Exposure time is modelled now (`render_exposed`, the section below the
  rolling shutter) and it is the most expensive of the missing sensor properties by a wide margin: at
  a 1 rad/s pan a 2 ms exposure moves the corners it keeps by 0.74 px against a 0.085 px floor, and by
  10 ms - a 7 px smear - the detector finds none of the 54. A black level and a converter are modelled now (`render.read_out`, `bench --only readout`) and
  priced at the end of this file: a pedestal the exposure leaves room for costs nothing at all -
  0.079 px with it and 0.079 without - because every stage here is a difference or a derivative
  and a constant cancels in both; a pedestal added to a full-scale signal clips the bright
  squares and costs 0.027 px, a third again; and a four-bit converter costs 0.011 px while eight
  bits and two bits cost nothing, which is not monotone in the number of codes. It is still a
  renderer: no dark current. It has one now (`add_dark_current`, the section above): a uniform dark level is a pedestal and this pipeline is blind to it - 0.106 px with none and 0.109 at a fifth of full scale - while a spread of half that level costs 0.156 px without moving the corner count at all, which is the fixed-pattern section's ten per cent offset sigma reached by another road. Fixed-pattern noise is in now (`render.add_fixed_pattern`,
  `bench.fpn_sweep`, the section below): a per-pixel gain of 10% costs nothing to this locator
  (0.133 px against 0.146), 20% starts adding false detections past the 54 corners that are there, and
  40% breaks the detector at 9.3 px - while a per-pixel offset bites at 10%, at 0.154 px. Twelve views
  do no better than four against it, which is what separates it from every other noise in this file. Rolling shutter is now a switch
  rather than an absence (`render_rolling`, `bench --only rs`): a 14.4 ms readout under a 1 rad/s
  pan shears the frame 4.09 px bottom to top against a predicted 3.77, takes the reprojection error
  from 0.097 to 0.513 px and the focal length 21.6 px out, and no correction is in the pipeline the tables come from, but the section above measures
  what one would be worth with the motion known: the shear taken back out returns the 14.4 ms case to
  0.102 px of residual and 1.2 px of focal error, against 0.101 and 0.9 with a global shutter, and it
  tolerates a pan rate wrong by a fifth. Estimating that rate from the images is modelled now
  (`bench.rs_estimate_sweep`, the section above): the shear is linear in the row, so the residual of
  a free-pose fit is a line whose slope is the rate - except that the pose absorbs most of the shear
  and the estimate comes back at 0.21 rad/s against a true 1.00, which is the estimator being honest
  about a fit that is free to move. Built on that wrong rate the correction still takes the 14.4 ms
  readout from 21.6 px of focal error to 2.8, against 1.0 for the true rate, so being wrong about
  the motion by a factor of five costs 1.8 px and not the correction.
  Vignetting can be switched on (`add_vignetting`, `bench --only vignette`) and is priced there: the
  cosine-fourth law takes the frame corner to 57% of the centre at 30 degrees off axis and a 50%
  stop to 29%, and the corner's position moves by under a hundredth of a pixel at all three
  fall-offs, because the locator is intensity-scale invariant. Vignetting here is a photometric
  effect, so what it would cost is detection margin, and the section below raises the read noise
  until the margin does end: between 0.100 and 0.150 rms, twenty to thirty times the 0.005 the other
  tables run at. A 50% stop at the frame corner places exactly the views the flat frame places at
  every noise level, while the same 0.29 applied to the whole frame costs every view at 0.050, so it
  is the board's contrast as a whole that the margin belongs to and not one corner's. Lateral
  chromatic aberration can be switched on (`add_chromatic_aberration`, `bench --only ca`) and is
  priced there: 0.009 px of radial bias at a tenth of a percent on this board, 0.049 px at four
  tenths, both below the renderer's own floor, but the bias grows with image radius and this board
  only reaches 300 px - at the corner of a 12 MP frame it would be 0.3 px.
- **The renderer is quantised, and at four samples it is where most of the accuracy goes.** It
  supersamples four samples per pixel by default, so an edge lands on a quarter-pixel grid. Measured
  at the full 640 by 480, the median corner error is 0.128 px at two samples per pixel, 0.085 at four
  and 0.076 at eight: it flattens after four, so 0.085 px is what this pipeline does at that setting
  and about 0.076 px is the detector's floor here. Sharpening the renderer further would buy little;
  a better detector would.
- **Mild tilt by design.** The views are a ring around the board with the camera 36 to 42 cm above it.
  Strongly tilted views are what make the focal length well conditioned, and the lattice growth here
  assumes neighbouring corners stay neighbours in the image, which a very oblique view breaks. The
  break is measured in the table above: 7 of 16 views reach a calibration at 45 degrees off straight
  down and 4 of 16 at 50, while the detector still finds 49 of the 54 corners there. The stage the
  labelling reaches locates it: at 45 degrees every view gets through the growth step and the
  homography assignment refuses nine of them, seven because the residuals say the assignment is not a
  lattice and two because it placed fewer than the forty corners a board needs; at 50 six views stop
  inside growth, one starts with too few detections and five are refused by the assignment, four of
  those on the residual. So what limits a steep view is the correspondence the labeller hands the
  assignment rather than the number of corners the detector finds: at 45 degrees the detector still
  finds 50 of 54, and seven of the nine refusals are views that had the corners and lost them in the
  assignment. The affine seed never fails.
- **Four distortion terms, and the wide lens is limited by the board rather than by the fifth term.**
  k1, k2, p1, p2 and nothing else: no k3, and no fisheye term in the fit. The renderer can now draw a
  fisheye frame (`render(..., projection="equidistant")`, which is `r = f theta`), and the section on
  that frame is the honest statement of what the fit does with one: the residual stays at the floor
  and k1 comes back at -0.33 for a frame drawn with no distortion at all, so the fit absorbs a
  projection it does not have and the residual cannot tell. A fisheye term is in the model now
  (`pinhole.distort_fisheye`, `calibrate(..., model="fisheye")`, the section below): on a frame drawn
  as a fisheye the pinhole fit returns `k1 = -0.31` to `-0.33` and the fisheye fit returns `-0.002` to
  `+0.004` where the truth is 0, at the same residual - so the coefficient the old model was absorbing
  is one the new one names. The two coefficient sets are not comparable: the same rectilinear lens
  comes back at `+0.123` through the pinhole model and `+0.456` through the fisheye one, so a fisheye
  `k1` off a rectilinear frame means nothing on its own. What is still missing is any field past 57
  degrees, where the labeller places no view. The section above
  changes the framing to
  one where the board reaches r/f = 0.83 and then 1.39, and the finding is that the four-term model is
  not what stops it: at 0.50x, where the model is exactly right, the calibration returns the focal
  length to 0.9 px on four views, and a true k3 of 0.15 moves the residual by 0.002 px. What limits a
  wider lens here is the board - at 0.35x only one or two of the twelve views can be placed, so the
  calibration declines instead of answering. Getting to that answer needed the labeller fixed first:
  the correspondence between detected corners and board corners was inconsistent between views, which
  was worth 434.7 px of focal error and had been mistaken for the solver's path. A thin prism can be
  rendered with (`bench.prism_sweep`, `bench --only prism`) and is priced above: it leaves the
  reprojection error flat - 0.095 px at the largest one against 0.097 without - while the principal
  point error grows from 1.3 px to 27.9 px, so a decentred element is invisible to the residual and
  shows up only in the intrinsics. A board that reaches the corners of a 12 MP sensor is still not
  something this bench has, and the section above shrinks the board to get as far as it can: at
  r/f = 0.89, with seven of eight views placed, a true k3 of 0.15 costs 0.009 px of residual against
  0.002 at the old framing. So the term does grow with the radius, and even there it is below the
  pipeline's own corner floor. A real wide-angle lens, at r/f of 1.5 and beyond, is still untested, and the section above now says
  why it stays that way: at 0.25x the frame reaches r/f 1.32 and a five-by-four board places five of
  six views there, returning the focal length to 0.1 px, while a four-by-three board places one and a
  three-by-three places none - so the limit is the board's size in pixels, not the four-term model,
  and the nought-to-one this paragraph used to report was the small board. At 0.20x the frame reaches
  r/f 1.86 and three of six views place, so the wall sits between those two framings; and at 0.25x a
  true k3 of 0.15 takes the placement from five views to three, which is why the term is not quoted
  there. The section below measures all of it.

## The wide framing, with a board small enough to fit in it

The Limits say a wide-angle lens is untested here rather than shown to fit badly, because at 0.35x the
nine-by-six board runs off the frame and only one or two of twelve views can be placed. The board is
the thing that does not fit, so this shrinks the board rather than the framing: a five-by-four board at
0.35x reaches r/f = 0.89 with seven of eight views placed, against 0.57 at 0.50x, and asks the k3
question where it was never asked.

<!-- wide_small:start -->
| framing | board | r/f | true k3 | views used | rms | focal error | principal point error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.50x | 5x4 | 0.57 | 0.00 | 8 | 0.088 px | 1.0 px | 1.2 px |
| 0.50x | 5x4 | 0.57 | 0.15 | 8 | 0.087 px | 1.1 px | 1.4 px |
| 0.50x | 7x6 | 0.64 | 0.00 | 8 | 0.095 px | 0.4 px | 0.8 px |
| 0.50x | 7x6 | 0.64 | 0.15 | 8 | 0.096 px | 0.4 px | 0.5 px |
| 0.50x | 9x8 | 0.68 | 0.00 | 7 | 0.101 px | 0.5 px | 1.3 px |
| 0.50x | 9x8 | 0.68 | 0.15 | 7 | 0.102 px | 0.1 px | 1.4 px |
| 0.35x | 5x4 | 0.89 | 0.00 | 7 | 0.079 px | 1.5 px | 0.3 px |
| 0.35x | 5x4 | 0.89 | 0.15 | 7 | 0.088 px | 0.6 px | 0.3 px |
| 0.35x | 7x6 | 1.00 | 0.00 | 6 | 0.084 px | 0.9 px | 0.5 px |
| 0.35x | 7x6 | 1.00 | 0.15 | 6 | 0.111 px | 1.4 px | 1.0 px |
| 0.35x | 9x8 | 1.07 | 0.00 | 6 | 0.095 px | 0.4 px | 0.4 px |
| 0.35x | 9x8 | 1.07 | 0.15 | 4 | 0.091 px | 0.1 px | 0.7 px |
<!-- wide_small:end -->

The table is a density sweep as well as a framing one: three boards with the same 125 mm footprint and
five, seven and nine squares across. Density is the variable the earlier version of this section did
not have, and it turns out to be the one that matters. At 0.35x the five-square board reaches r/f = 0.89
with seven of eight views placed; the nine-square board reaches 1.07, past where this file used to say
the bench stopped, and still places six of eight - and its focal error is 0.4 px against 1.5. More
corners at a smaller step make the fit better conditioned even though each corner is a smaller feature,
so what limited the wide framing was the number of correspondences the labeller had, not the physical
size of the board.

The k3 term still does not show. The residual moves 0.002 px at the old framing and 0.009 px here, and a
true k3 of 0.15 costs less than a hundredth of a pixel even at r/f = 1.07 - the density that buys the
reach does not buy enough of it to see the fifth term. So the honest answer to the Limits' open
question is narrower than "untested": where a real wide-angle lens lives, at r/f of 1.5 and beyond,
this bench has not been, and the little that can be reached shows the term is still below the noise.
The four-term model is not what limits this bench; the board is, and its density is what sets how far
the board can go.

### Pushing it further, and where it stops

The same sweep run wider - 0.25x, with a four-by-three board and then a three-by-two, six views -
puts the frame corners at r/f = 1.32, past the 0.89 the five-by-four board reaches, and the
calibration does not follow: one view of six is placed with the four-by-three board and none with the
three-by-two, so there is nothing to fit and both k3 values come back empty for the same reason. The
fifth distortion term is not what fails. What fails is the placement stage that has to put the board's
corners in correspondence before a calibration exists, and a smaller board at a wider framing is a
smaller image of the board: its corners sit further out in normalised radius and there are fewer of
them to grow a lattice from.

So the Limits' open question is closed in the direction it can be closed, with one qualification the
density sweep added: r/f 1.5 is still not reachable here, but the distance to it is a question of how
many corners the frame holds rather than only how big the board is - nine squares across reached 1.07
where five reached 0.89, and a board denser still, at a framing wide enough to hold it, is the way the
rest of that gap closes. What it would cost is a detector that holds a corner as the squares shrink
towards the pipeline's own 0.076 px floor.

## The field this bench can reach, and what stops it

The Limits end the wide-angle question with a sentence that named the wrong board. At 0.25x the frame
reaches r/f 1.32 and, with a five-by-four board, five of the six views place and the fit returns the
focal length to 0.1 px - not the nought or one the paragraph reports. That number was measured with a
four-by-three board, which is what the older check in this file still uses; at a short lens a board
that small is a few pixels of square, so the labeller has nothing to grow from and the views are lost
before any fit sees them. The board's size in pixels is what the placement stage needs, and it is a
different thing from the board fitting inside the frame.

So the framing walks out from the published 0.35x row, and the row that has to agree with the table
above is the control.

```bash
python3 -m camlab bench --only widefield
```
```
<!-- wide_field:start -->
| framing | board | r/f | true k3 | views placed | rms | focal error | principal point error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.35x | 5x4 | 0.89 | 0.00 | 7 of 8 | 0.079 px | 1.5 px | 0.3 px |
| 0.25x | 5x4 | 1.32 | 0.00 | 5 of 6 | 0.081 px | 0.1 px | 0.4 px |
| 0.25x | 5x4 | 1.32 | 0.15 | 3 of 6 | n/a | n/a | n/a |
| 0.20x | 5x4 | 1.86 | 0.00 | 3 of 6 | n/a | n/a | n/a |
<!-- wide_field:end -->
```

Two things come out of it. The control holds: 0.35x with the same board returns 0.89, seven of eight
views, 0.079 px of rms and 1.5 px of focal error, which is the row the table above publishes, so the
two tables are measuring the same thing. And r/f 1.86 is where it stops: at 0.20x the five-by-four
board places three of six views and no calibration comes out of it, while at 0.25x the same board
places five and returns the focal length to 0.1 px. The wall is between those two framings, and it is
the placement stage that puts it there.

The k3 question is answerable at 0.25x and the answer is that it cannot be asked there either. With a
true fifth-order term of 0.15 the same framing places three of six views instead of five, because the
distortion moves the corners the labeller was following, so the wide field loses its views to a real
k3 before the four-term fit is asked to absorb one. That is why the section above reports k3 at r/f
0.89 and not here: not because the term is small, but because a frame drawn with one cannot be placed.

## A fisheye frame, and the number the residual cannot see

The Limits said the renderer could not make a fisheye frame at all: `pinhole.project` inverts
`r = f tan(theta)`, and a lens that puts 180 degrees into a frame does not follow that. `render` now
takes `projection="equidistant"`, which draws `r = f theta` into the pixels instead, so a frame from
a lens this pipeline has no model for can be rendered and handed to the four-term fit as if it were
an ordinary one. Everything else about the frame is the same - same board, same poses, same locator,
same noise, same focal length - and the one thing that changes is the field angle the board spans,
which only the camera's distance sets: the board is a fixed size and the frame is fixed, so bringing
the camera in is what widens it.

The first run of this was wrong in a way worth keeping, because it read as a finding. The corner
error is measured against the truth, and the truth was still being projected with `pinhole.project`
for both frames, so the fisheye rows came back at 0.97, 2.16 and 8.29 px of corner error and the
obvious conclusion was that the locator falls apart on a fisheye frame. It was the comparison that
fell apart: those numbers were the difference between the two projections, not a locator's error.
The forward map of the drawn model is now `render.project_equidistant`, `observe` picks the truth
projection from the one the frame was drawn with, and the suite holds a fisheye frame's corners to
the pipeline's floor against the drawn model - so a truth projected the wrong way cannot pass as a
locator failure again. The two projections are not alike at this field either: the outermost
corners land several pixels apart, which is the size of the numbers the first run was reading as the
locator's error.

| camera distance, against the ring | projection | the field the board spans | corners, median error | views placed | residual | focal length error | k1 | k2 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00x | equidistant | 20 deg | 0.122 px | 12 | 0.099 px | 0.17 px (0.0%) | -0.33 | 0.18 |
| 1.00x | pinhole | 21 deg | 0.112 px | 12 | 0.095 px | 0.58 px (0.1%) | 0.12 | -0.04 |
| 0.80x | equidistant | 30 deg | 0.113 px | 12 | 0.093 px | 0.14 px (0.0%) | -0.33 | 0.15 |
| 0.80x | pinhole | 31 deg | 0.110 px | 9 | 0.096 px | 0.69 px (0.2%) | 0.12 | -0.05 |
| 0.60x | equidistant | 57 deg | 0.120 px | 4 | 0.101 px | 0.06 px (0.0%) | -0.31 | 0.10 |
| 0.60x | pinhole | 57 deg | 0.106 px | 7 | 0.096 px | 1.15 px (0.3%) | 0.12 | -0.04 |
| 0.45x | equidistant | - | - | 0 | the fit declined | - | - | - |
| 0.45x | pinhole | 57 deg | 0.100 px | 4 | 0.084 px | 1.84 px (0.5%) | 0.12 | -0.04 |

The pinhole rows are the control, and they land where every other table does: corners at
0.10 to 0.11 px, k1 within 0.003 of the true 0.12, focal length to 1.8 px. Through the
fisheye projection the corners are just as good - 0.11 to 0.12 px - so the locator does not
care that the frame is a different projection, and the number that does move is the
distortion: k1 comes back -0.33 at 20 degrees, -0.33 at 30 and -0.31 at 57, where the frame
was drawn with no distortion terms at all, and the residual does not move with it - 0.093 to
0.101 px against the pinhole's 0.084 to 0.096. The fit is not merely blind to the wrong
projection; it is fractionally better under it, which is the part that would bite: a reader
would take that k1 as the lens's, and a rectification built on it puts the frame's own
corner at 0.80 of the radius the frame actually has. The field is where the question stops
being answerable: 57 degrees is the frame's own corner at this focal length, and one step
closer in the labeller places no view at all, so a lens that really puts 180 degrees in the
frame is still past the point where this bench can price its absence.

The control is what makes the k1 column readable: on frames drawn through the pinhole projection the
fit returns the camera's own distortion, at every distance, to three decimals. On frames drawn
through the fisheye projection it returns a distortion the frame does not have, and returns it
consistently - which is the shape of a number a reader would believe. A reprojection residual cannot
be the check that catches this, because here the wrong projection scored better than the right one.
The consequence is specific: k1 is the number a reader takes as the glass's, and on a fisheye frame
this pipeline would hand them a believable camera, a floor-level residual and a k1 belonging to the
polynomial. What would settle the question is a fisheye term in the model, or a field wide enough
that the polynomial visibly fails; the bench can reach neither, because the labeller stops at the
frame's own corner before the polynomial does.

## The fisheye term, which is what the residual could not see

The section above ends with a model that is wrong and a residual that is at the floor: the four-term
pinhole fit absorbs a fisheye projection it does not have, and reports `k1 = -0.33` for a frame drawn
with no distortion at all. The Limits said a fisheye term was missing from the model. It is in now -
`pinhole.distort_fisheye`, where `theta = atan(r)` and the image radius is
`theta_d = theta (1 + k1 theta^2 + k2 theta^4)` - and the calibration takes `model="fisheye"`, so the
same frames can be fitted both ways.

```bash
python3 -m camlab bench --only fisheye_model
```

<!-- fisheye_model:start -->
| camera distance | frame | model | the field it spans | views placed | residual | focal length error | k1 | k2 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.00x | equidistant | pinhole | 20 deg | 12 | 0.099 px | 0.17 px | -0.333 | +0.181 |
| 1.00x | equidistant | fisheye | 20 deg | 12 | 0.099 px | 0.19 px | -0.002 | +0.010 |
| 1.00x | pinhole | pinhole | 21 deg | 12 | 0.095 px | 0.58 px | +0.123 | -0.043 |
| 1.00x | pinhole | fisheye | 21 deg | 12 | 0.095 px | 0.58 px | +0.456 | +0.224 |
| 0.80x | equidistant | pinhole | 30 deg | 12 | 0.093 px | 0.14 px | -0.327 | +0.148 |
| 0.80x | equidistant | fisheye | 30 deg | 12 | 0.093 px | 0.07 px | +0.000 | +0.000 |
| 0.80x | pinhole | pinhole | 31 deg | 9 | 0.096 px | 0.69 px | +0.123 | -0.051 |
| 0.80x | pinhole | fisheye | 31 deg | 9 | 0.096 px | 0.68 px | +0.455 | +0.224 |
| 0.60x | equidistant | pinhole | 57 deg | 4 | 0.101 px | 0.06 px | -0.307 | +0.105 |
| 0.60x | equidistant | fisheye | 57 deg | 4 | 0.095 px | 0.12 px | +0.004 | -0.001 |
| 0.60x | pinhole | pinhole | 57 deg | 7 | 0.096 px | 1.15 px | +0.120 | -0.040 |
| 0.60x | pinhole | fisheye | 57 deg | 7 | 0.097 px | 0.92 px | +0.444 | +0.259 |

The fisheye model returns k1 = +0.004 on the fisheye frame where the pinhole model returns
-0.307, and the truth is 0 - so the projection the four-term model was absorbing is a term
it can name now, and the number it names is the right one at every distance in the table.
The residual does not move: 0.101 px for the pinhole fit and 0.095 for the fisheye one on
the same frame, which is the section above's finding restated from the other side. A
residual cannot tell you a model is wrong; only a model that is right can. The control is
the pinhole frame: there the pinhole model returns k1 = +0.123, which is the truth this
package rendered with, at all three distances - so the new code path did not disturb the fit
that was already right. The fisheye model on that same frame returns +0.456 with the same
residual, and that number is not a mistake: the two coefficient sets are not comparable,
because the same lens written as a theta-polynomial is a different number from the same lens
written as a radius-polynomial. So a fisheye k1 read off a rectilinear frame means nothing
on its own, and the only row where the fisheye coefficient can be checked against a truth is
the frame drawn as a fisheye, where the truth is zero.
<!-- fisheye_model:end -->


## What a finite exposure does, which is not the same thing

The Limits say the renderer has no exposure time. A camera collects light while the shutter is open,
so a pan smears the board along the motion by `f * omega * exposure` pixels. `render_exposed` renders
that integral - the mean of four instantaneous frames across the open window, a box filter, each
through the pose of its own instant - and `bench --only exposure` measures what it costs, at the same
1 rad/s pan the rolling-shutter section uses, so the two sections are one movement seen two ways: the
readout shears the frame row by row, the exposure smears every row at once.

<!-- exposure:start -->
| exposure | smear, predicted | corners found | corner shift, median | shift, worst |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 ms | 0.0 px | 54 of 54 | - | - |
| 2.0 ms | 1.4 px | 53 of 54 | 0.738 px | 1.294 px |
| 5.0 ms | 3.5 px | 28 of 54 | 1.770 px | 2.248 px |
| 10.0 ms | 7.0 px | 0 of 54 | - | - |
<!-- exposure:end -->

This is not the vignetting result with a different name. Vignetting darkened the corner and moved it
by under a hundredth of a pixel, because the locator is intensity-scale invariant. A smear of a
pixel and a half is not a scale: it moves the corners it keeps by 0.74 px on the median, nine times
the 0.085 px the renderer and the detector cost at this setting, and it starts losing them - 53 of
54 at 2 ms, 28 of 54 at 5 ms, none at all at 10 ms, where the smear is the width of the square's own
image and the gradient the detector looks for is gone. So a hand pan slow enough to look like a
still frame - 1 rad/s, about 57 degrees a second - puts a 10 ms exposure past the point where this
pipeline sees the board. The smear is a length and the answer is a length: the pipeline survives
roughly a pixel of it and nothing more.

That is a statement about this detector and this board, not a shutter-speed rule for a real camera: a
detector with a coarser smoothing kernel, or a board with larger squares, would survive more. What
transfers is the shape - the failure arrives over a factor of five in exposure, not gradually, and it
arrives as lost corners before it arrives as wrong ones.

## What a lens that is not focused does, which is the same smear with no motion

The Limits' first sentence is that there is no real lens. Exposure time and the rolling shutter are
both against that now, and both are motion: the frame is smeared because the camera moved while it was
open. A lens that is focused somewhere other than the board smears it with the camera standing still,
which is the same length of smear and a different way to arrive at it. `render.add_defocus` blurs the
frame with a Gaussian of a given sigma in pixels, and `render.circle_of_confusion_px` gives that sigma
a physical origin: the thin-lens circle of confusion `c = A f |z - z_f| / (z (z_f - f))` for an object
at `z` and a lens focused at `z_f`, over the pixel pitch the camera matrix implies. With 640 px across
a 5.76 mm sensor, `fx = 700` is a 9.0 um pitch and a 6.3 mm lens, so the optics and the camera cannot
disagree about which lens this is.

The sweep runs the same six tilted views at each blur:

```bash
python3 -m camlab bench --only defocus
```
<!-- defocus:start -->
| defocus, px rms | corners found | views placed | corner error, median | reprojection rms | focal error | principal point error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 54 of 54 | 6 of 6 | 0.106 px | 0.090 px | 0.9 px | 1.7 px |
| 0.25 | 54 of 54 | 6 of 6 | 0.106 px | 0.090 px | 0.9 px | 1.7 px |
| 0.50 | 54 of 54 | 6 of 6 | 0.089 px | 0.088 px | 0.3 px | 0.8 px |
| 0.70 | 54 of 54 | 3 of 6 | 0.123 px | no fit | no fit | no fit |
| 1.00 | 16 of 54 | 0 of 6 | - | no fit | no fit | no fit |
<!-- defocus:end -->

Half a pixel of blur costs nothing at all: 0.089 px of median corner error at 0.50 against 0.106 with
no blur, a reprojection rms of 0.088 against 0.090, and a focal error that moves from 0.9 px to 0.3 -
the fit moving, not degrading, and every one of them inside the 0.085 px the renderer and detector
already cost at this setting. That is the opposite of the exposure table, where 2 ms of a 1 rad/s pan
- 1.4 px of smear - already moves the corners it keeps by 0.74 px. The difference is where the blur
lands: a smear along one direction displaces an edge, while an isotropic blur leaves the corner where
it was and only softens what the sub-pixel step has to work with.

Between 0.70 and 1.00 px it stops being a soft image. At 0.70 the detector still finds all 54 corners
in every view, and the sub-pixel step does not: three of the six views come back with a corner the
saddle fit cannot centre, because its 7 by 7 window is smaller than the blur it is looking through, so
the calibration is offered three views and declines instead of answering. Found is not measured, and
this is the section where the two come apart. At 1.00 px the detector itself gives up on most of the
board - 16 corners of 54 - because `harris` already smooths at sigma 0.8 px, so a blur of the same size
roughly doubles the smoothing the corner response is built from and the non-max threshold keeps only
what survives it. That cliff is a property of this detector and this board, not a law: a coarser
detector would survive more blur and find the corners less precisely.

What makes the half-pixel tolerance actable is where a real lens sits against it. The same thin-lens
formula, for this camera's 6.3 mm lens with the board 0.40 m away:

<!-- defocus_optics:start -->
| aperture | f-number | 2 cm | 5 cm | 10 cm | 20 cm | 40 cm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4.5 mm | f/1.4 | 0.10 px | 0.22 px | 0.40 px | 0.66 px | 0.99 px |
| 3.1 mm | f/2.0 | 0.07 px | 0.15 px | 0.27 px | 0.46 px | 0.68 px |
| 1.6 mm | f/3.9 | 0.03 px | 0.08 px | 0.14 px | 0.24 px | 0.35 px |
| 0.8 mm | f/7.9 | 0.02 px | 0.04 px | 0.07 px | 0.12 px | 0.18 px |
<!-- defocus_optics:end -->

At this working distance the short lens cannot blur this board. f/1.4 needs the focus 40 cm out to
reach 0.99 px, which is past the point where the sub-pixel step gives up; f/2.0 reaches 0.68 px at the
same error, right on it; f/3.9 tops out at 0.35 px and f/7.9 at 0.18 px, both inside the half pixel the
pipeline does not care about. Depth of field is the reason, and it is a property of a 6.3 mm lens at
0.40 m rather than of the bench: a fixed-focus camera of this focal length is safe at any ordinary
aperture, which is the opposite of what a 10 ms exposure does to the same frames.

The tolerance follows the lens, not the bench. At a fixed f-number the aperture diameter is the focal
length over that number, so the circle of confusion goes as the focal length squared - to within the
`z_f - f` in its denominator, which is 1% between the two shorter lenses here - and the same formula
on two longer lenses at f/4 says how much of the 0.40 m survives:

<!-- defocus_focal:start -->
| focal length | 1 cm | 2 cm | 5 cm | 10 cm | 40 cm |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6.3 mm | 0.02 px | 0.03 px | 0.08 px | 0.14 px | 0.35 px |
| 12.5 mm | 0.07 px | 0.13 px | 0.31 px | 0.56 px | 1.38 px |
| 25.0 mm | 0.28 px | 0.55 px | 1.28 px | 2.28 px | 5.60 px |
<!-- defocus_focal:end -->

A 12.5 mm lens at f/4 is still inside the half pixel with the focus 10 cm out and past the cliff at 40;
a 25 mm lens is past it at 5 cm - 1.28 px - and finds only part of the board at 40 cm. So "half a
pixel" is the tolerance of this camera at this distance, and the lens is what sets it: the same board,
the same detector and a longer lens turn a focus error a person would not notice into a calibration
that will not run.

## What a rolling shutter does to the frame

The first sentence of the Limits is that there is no rolling shutter. A rolling-shutter sensor exposes
and reads one row at a time, so row `v` sees the camera at `v * row_time`, and a camera panning during
the readout shears the image: the shift between the bottom and the top of the frame is
`f * omega * rows * row_time`. `render_rolling` renders exactly that - one row of rays per instant -
and `bench --only rs` measures what it does to the calibration.

<!-- rs:start -->
| Row time | Readout | Shear, bottom minus top | Predicted | Reprojection rms | Focal error | Principal point error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (global) | 0.0 ms | 0.10 px | 0.00 px | 0.097 px | 0.7 px | 0.4 px |
| 5 us | 2.4 ms | 0.56 px | 0.63 px | 0.131 px | 0.9 px | 1.1 px |
| 15 us | 7.2 ms | 2.01 px | 1.89 px | 0.270 px | 6.4 px | 2.5 px |
| 30 us | 14.4 ms | 4.09 px | 3.77 px | 0.513 px | 21.6 px | 1.1 px |
<!-- rs:end -->

The measured shear tracks the closed form at all three readouts, within about a tenth: 0.56 px
against 0.63 at 2.4 ms of readout, 2.01 against 1.89 at 7.2 ms, 4.09 against 3.77 at 14.4 ms. So the
renderer is producing the shear the arithmetic asks for, which is what makes the rest of the table
worth reading.

The rest of the table is the opposite of what the decentred element does. A thin prism leaves the
reprojection error flat and shows up only in the intrinsics; a rolling shutter shows in both. At a
14.4 ms readout - a 1 rad/s pan, which is a slow hand sweep - the residual goes from 0.097 px to
0.513 px, five times the noise floor, and the focal length comes back 21.6 px out, about 3%. A
calibration that reports a good rms on a rolling-shutter camera is not safe: the residual does move,
and the intrinsics move with it, which means the number that looks acceptable is still a wrong
camera.

None of the tables above are affected: every one of them renders with the global shutter, and the
renderer is exact for that model. What the section above could not say is what the correction is
worth - a per-row timestamp and a motion model, which is what a real pipeline uses to take the shear
back out. `_correct_rolling` is that correction, applied to the detections before the fit: a row
exposed at `v * row_time` sees the camera turned by `omega * v * row_time`, so the shear is
`f * omega * (v - v_c) * row_time` against the frame's middle row and undoing it is one shear per
view, with the direction alternating because the sweep does.

<!-- rs_fix:start -->
| Row time | Readout | Reprojection rms, uncorrected | corrected | Focal error, uncorrected | corrected |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (global) | 0.0 ms | 0.101 px | 0.101 px | 0.9 px | 0.9 px |
| 5 us | 2.4 ms | 0.133 px | 0.099 px | 2.3 px | 1.3 px |
| 15 us | 7.2 ms | 0.271 px | 0.101 px | 7.5 px | 0.3 px |
| 30 us | 14.4 ms | 0.518 px | 0.102 px | 26.4 px | 1.2 px |
<!-- rs_fix:end -->

It takes the whole error back. At a 14.4 ms readout the residual falls from 0.518 px to 0.102 px,
against 0.101 px with a global shutter, and the focal length from 26.4 px out to 1.2, against 0.9. The
correction is not partial and it is not a fit: it is the model the renderer was built from, inverted,
which is why it lands on the global-shutter number rather than merely near it. The sign and direction
were measured rather than assumed - with the wrong one the residual doubles to 0.94 px and the focal
error goes to 94 px.

The motion is handed to the correction exactly, so what is left is what a real system would have to
estimate. That is worth pricing too, since the pan rate is the one number a pipeline would get wrong:

<!-- rs_motion:start -->
| Motion assumed | Reprojection rms | Focal error |
| ---: | ---: | ---: |
| 0.8x the true rate | 0.158 px | 1.9 px |
| 0.9x the true rate | 0.124 px | 1.6 px |
| 1.0x the true rate | 0.102 px | 1.2 px |
| 1.1x the true rate | 0.101 px | 0.9 px |
| 1.2x the true rate | 0.123 px | 1.6 px |
<!-- rs_motion:end -->

A 20% error in the pan rate costs 0.056 px of residual and under a kelvin of focal length - 1.9 px
against 1.2 at the true rate - which is a much softer requirement than it looks. The reason is that
the shear is only about four pixels across the frame, so a fifth of it is 0.8 px of shear, and a
shear is close to a projective distortion that each view's own pose absorbs; what survives lands in
the focal length, which is why that column moves while the residual barely does. So the correction
needs the direction of the sweep and a rate within about a fifth, not an accurate gyro.

## The read-out chain, and which of its two faults is the one that costs

The Limits say the renderer has no read-out chain and no black level. A sensor adds a pedestal before
its converter, and the converter has a fixed number of codes for the range it covers, so
`render.read_out` does both, and `bench --only readout` prices them one at a time on the same eight
rendered views: every chain is measured on the same image, so the sweep is about the chain and
nothing else.

<!-- readout:start -->
| read-out chain | codes across the board's contrast | corners found | median corner error |
| --- | ---: | ---: | ---: |
| continuous, no black | - | 54 | 0.079 px |
| continuous, 0.25 black, exposed to fit | - | 54 | 0.079 px |
| continuous, 0.25 black, highlights clipped | - | 54 | 0.106 px |
| 12 bit, 0.25 black | 2580 | 54 | 0.079 px |
| 8 bit, no black | 214 | 54 | 0.079 px |
| 8 bit, 0.25 black | 161 | 54 | 0.080 px |
| 4 bit, no black | 13 | 54 | 0.090 px |
| 4 bit, 0.50 black | 6 | 54 | 0.082 px |
| 2 bit, no black | 3 | 55 | 0.078 px |
<!-- readout:end -->

The pedestal on its own costs nothing, and not approximately: 0.079 px with it and 0.079 px without,
because every stage of this pipeline is a difference or a derivative. The locator minimises the
half-turn difference over a patch, and a constant cancels in that difference; the detector works on
gradients, and a constant has none. So a black level the pipeline is handed is a black level the
pipeline subtracts, whether or not anybody wrote the subtraction.

What costs is the pedestal that is added to a signal already reaching full scale. Then the top of
every bright square saturates, the corner is no longer the same shape on both sides of its own
centre, and the error goes from 0.079 to 0.106 px - a third again, and more than every converter in the
table costs together. A camera is exposed so that this does not happen; a bench that adds a pedestal
without setting the exposure first is measuring clipping and calling it a black level.

The converter is nearly free too, and not in an obvious way. At eight bits the code is 214 levels
across the board's own contrast, a quarter of the read noise, and the error sits on the floor at
0.079 px. At four bits it is 13 levels and the error is 0.090 px, eleven thousandths above the
floor. At two bits it is back on the floor at 0.078 px. That is not monotone in the number of codes,
and the reading that fits it is that quantisation does two things at once: it coarsens every sample,
and it sharpens the edge the locator is looking for. At four bits the antialiased ramp across a
corner is rounded to a handful of levels that are not symmetric about the corner's own centre, so the
half-turn difference no longer cancels to zero. At two bits the ramp collapses to one step between
two levels, and a single step is symmetric about its own middle. The coarse converter measures better
than the middling one because it has stopped being a ramp.

What is still missing is the rest of the chain, and it is not this: per-pixel gain, which multiplies
the signal rather than adding to it, and temperature, which this model has no notion of at all. The two
pedestals this paragraph used to list as missing are modelled now, each in its own section further down:
the dark current, which grows with exposure time, and the fixed pattern, which is a pedestal per pixel
rather than per frame. A pedestal that is the same everywhere is exactly the thing this sweep shows the
pipeline cannot see; the ones that are not the same everywhere are the ones that cost, and both of
those sections price them.

## The dark current, which is a pedestal until its spread is large

The Limits end the sensor list with "it is still a renderer: no dark current". It has one now
(`render.add_dark_current`): the thermal carriers a pixel collects with no light on it, `rate *
exposure` of full scale, uniform to within the sensor's own spread. The rate is derived from the level
and the exposure, so a level here means a level whatever the exposure, and the spread is carried as a
fraction of the level - the number a dark-current specification actually gives. Everything below this
paragraph is the command's own output rather than prose typed into this file, and the test compares it
line for line, so the page and the README cannot drift apart again.

```bash
python3 -c "from camlab import bench; print(bench.dark_markdown(bench.dark_sweep()))"
```
```
| dark level | pixel spread 0% | pixel spread 10% | pixel spread 50% | corners found, no spread | corners found, 50% spread |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 0.106 px | 0.106 px | 0.106 px | 54 | 54 |
| 1% | 0.106 px | 0.105 px | 0.103 px | 54 | 54 |
| 5% | 0.106 px | 0.103 px | 0.102 px | 54 | 54 |
| 10% | 0.099 px | 0.106 px | 0.113 px | 54 | 54 |
| 20% | 0.109 px | 0.116 px | 0.156 px | 54 | 55 |

A dark current is a pedestal before it is anything else, and this pipeline is blind to
pedestals: uniform, the corner error is 0.106 px with no dark at all and 0.109 at 20% of
full scale, which is the same number - every stage here is a difference or a derivative, so
a constant cancels. The spread is the half that could survive, because it is the same
pattern in every frame and no number of frames removes it, and at 50% of the level the 20%
row costs 0.156 px and finds 55 corners where the board has 54. That is the fixed-pattern
section's ten per cent offset sigma reached by another road, and it is the only part of a
dark current a flat field would take out.
```

## Reproduce it

```bash
# 1. the two tables, one section at a time (each takes about a minute)
python3 -m camlab bench --only noise
python3 -m camlab bench --only views
python3 -m camlab bench --only ridge
python3 -m camlab bench --only vignette
python3 -m camlab bench --only vignette_margin
python3 -m camlab bench --only render
python3 -m camlab bench --only tilt

# 2. one calibration, printed next to the true camera, with the per-view residuals
python3 -m camlab calibrate --views 8 --noise 0.005
#    and the same with one view spoiled, to see the per-view table find it
python3 -m camlab calibrate --views 8 --noise 0.005 --bad-view 5 --bad-jitter 2.0

# 3. one view: what the detector finds, and how far it is from the truth
python3 -m camlab detect --view 3

# 4. every figure in this README, from results/ and one render
python3 tools/make_figures.py

# 4b. rebuild the demo page from the same commands this README quotes. Its sections are separate
#     sweeps and together they run past one command window, so each is built on its own and the
#     last one assembles the page. results/page/ is scratch (it is not committed), so clearing it
#     first means every section is a command that was run again, not a stored copy of itself.
#     There is one line per section: `tools/make_page.py --help` says how many there are now, and a
#     check in the suite holds this list to the sections the builder carries, because this list said
#     seven for three sections after the builder had grown to ten and following it raised
#     "section(s) [7, 8, 9] have not been built yet"
rm -rf results/page
python3 tools/make_page.py --only 1
python3 tools/make_page.py --only 2
python3 tools/make_page.py --only 3
python3 tools/make_page.py --only 4
python3 tools/make_page.py --only 5
python3 tools/make_page.py --only 6
python3 tools/make_page.py --only 7
python3 tools/make_page.py --only 8
python3 tools/make_page.py --only 9
python3 tools/make_page.py --only 10
python3 tools/make_page.py --only 11

# 5. tests, no pytest needed
python3 tests/test_camlab.py
```

The check that these are the numbers the current code produces: clone the repository, run the
generator above, and require `git status` empty. Nothing here is cached, so that re-simulates
every number rather than replaying a saved file.

The workflow in `.github/workflows/ci.yml` runs the eleven page commands and the checks on every push,
and requires the README and the page back byte for byte. The badge above is that run, not a claim about
it.

Sections 1a to 1c merge into `results/calibration.json`, so they can be run in any order and any
number of times. Nothing here needs a network connection or anything outside numpy and matplotlib.

## The fixed pattern, which no number of frames removes

The Limits say the renderer has no fixed-pattern noise: one sigma for the whole frame, drawn fresh for
each image. A real sensor's pixels each have their own gain and their own dark level, and they have the
same ones in every frame the camera ever takes. That is why the cure is a flat field and not more
light, and it is the one noise in this file that averaging cannot touch.

`render.add_fixed_pattern` draws a per-pixel gain and offset from one seed, so passing the same seed
for every view is the honest model - the same pixels are wrong in the same way in every frame. The
sweep renders the board through one such pattern per camera and measures what the locator reports.

```bash
python3 -c "from camlab import bench; print(bench.fpn_markdown(bench.fpn_sweep()))"
```
```
| per-pixel gain sigma | views | median corner error | corners found |
| ---: | ---: | ---: | ---: |
| 0.00 | 4 | 0.146 px | 54 |
| 0.00 | 12 | 0.108 px | 54 |
| 0.05 | 4 | 0.140 px | 54 |
| 0.05 | 12 | 0.114 px | 54 |
| 0.10 | 4 | 0.133 px | 54 |
| 0.10 | 12 | 0.119 px | 53 |
| 0.20 | 4 | 0.177 px | 59 |
| 0.20 | 12 | 0.164 px | 61 |
| 0.40 | 4 | 9.321 px | 220 |
| 0.40 | 12 | 13.413 px | 235 |

| per-pixel offset sigma | views | median corner error | corners found |
| ---: | ---: | ---: | ---: |
| 0.000 | 6 | 0.106 px | 54 |
| 0.005 | 6 | 0.102 px | 54 |
| 0.020 | 6 | 0.103 px | 54 |
| 0.050 | 6 | 0.110 px | 54 |
| 0.100 | 6 | 0.154 px | 52 |

A multiplicative fixed pattern is invisible to this pipeline for as long as it is a pattern
at all: at 0.05 of per-pixel gain the corner error is 0.140 px on four views against 0.146
with none, which is the same number, because the locator is a symmetry fit on a patch and a
per-pixel gain inside a patch changes the weights it uses rather than where its centre is.
The first thing that moves is not the error but the count - at 0.20 the detector starts
finding more than the 54 corners that are there (59 of them), which is false detections
rather than bias, and at 0.40 it is finding 220 and the error is 9.3 px, which is the
detector failing rather than the locator being wrong. The additive half is the same story
one regime lower: 0.050 of per-pixel offset costs nothing, 0.100 costs 0.154 px and two
corners.

The reason this section exists at all is the second column: twelve views do not do better
than four against a fixed pattern - 0.164 against 0.177 at 0.20 of gain - where temporal
noise falls by the root of their number. A fixed pattern is not an average to be beaten
down. What beats it is a flat field, and what that would be worth is not measurable here:
the locator does not see the gain error to begin with, so a flat field would be for the
calibration's intrinsics rather than for the corner finder.
```

The answer has three regimes and only the last one is about accuracy. A per-pixel gain of 5% and even
10% costs nothing at all - 0.140 and 0.133 px against 0.146 with no pattern - because the locator is a
symmetry fit on a patch and a per-pixel gain inside a patch moves the weights it uses, not its centre.
At 20% the error is still small (0.177 px) but the corner *count* has gone past the 54 that are there,
which is false detections rather than bias. At 40% the detector has stopped working - 220 detections
and 9.3 px - and that is a different failure from a wrong number.

The additive half is the same story one regime lower: 5% of per-pixel offset costs nothing, 10% costs
0.154 px and two corners.

The column that carries the argument is the view count. Twelve views do not beat four against a fixed
pattern - 0.164 px against 0.177 at 20% of gain - where temporal noise falls by the root of their
number. What beats it is a flat field, and this pipeline cannot measure what that would buy, because
the locator does not see the gain error in the first place: a flat field here would be for the
calibration's intrinsics, not for the corner finder.

## Layout

```
camlab/pinhole.py     the camera model, its inverse, and the projection
camlab/render.py      the board, the poses, and the renderer that knows the truth
camlab/detect.py      corners: Harris, saddle, symmetry, and the lattice labelling
camlab/calibrate.py   homographies, Zhang's closed form, and the joint refinement
camlab/bench.py       the experiments that produce every number in the README
camlab/__main__.py    render, detect, calibrate, bench
tests/test_camlab.py  172 checks, no pytest (about five minutes in one run)
tests/parts.py        the same checks in eighteen parts, each inside one command window. A part
                      that re-simulates a sweep is the slow kind: part 9 sweeps the locator's patch
                      radius, part 10 estimates the pan rate from the images, part 11 re-runs the
                      tilt rows and the wide framing, part 13 the margin sweep, part 15 the read-out
                      chain and part 16 the dark sweep. A range that does not fit one window is split
                      again rather than run on trust: part 13 also used to carry the page checks and
                      the read-out chain, and stopped finishing inside its own window, which the
                      runner reports as unverified rather than green
tools/make_figures.py every figure, rebuilt from results/
```
