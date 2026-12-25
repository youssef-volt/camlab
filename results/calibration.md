Calibrated from rendered views, scored against the camera they were rendered with.
True camera: fx = 700, fy = 700, cx = 320, cy = 240, k1 = 0.12, k2 = -0.04.

| read noise (rms) | views | rms reprojection | focal error | principal point error | k1 | k2 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.000 | 8 | 0.095 px | 0.70 px | 0.44 px | 0.1227 | -0.1006 |
| 0.005 | 8 | 0.097 px | 0.72 px | 0.45 px | 0.1221 | -0.0930 |
| 0.020 | 8 | 0.098 px | 0.85 px | 0.51 px | 0.1203 | -0.0805 |

| views | focal error | principal point error | k1 error | k2 error |
| --- | --- | --- | --- | --- |
| 4 | 0.88 px | 2.18 px | 0.0061 | 0.0327 |
| 8 | 0.72 px | 0.45 px | 0.0021 | 0.0530 |
| 12 | 0.74 px | 1.03 px | 0.0048 | 0.0309 |

| seed | k1 | k2 | rms reprojection | focal error |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.1221 | -0.0369 | 0.105 px | 0.98 px |
| 1 | 0.1220 | -0.0930 | 0.097 px | 0.72 px |
| 2 | 0.1329 | -0.1299 | 0.094 px | 0.32 px |

| supersamples | corners labelled | median corner error | 90th percentile | worst |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 54 | 0.128 px | 0.245 px | 0.281 px |
| 4 | 54 | 0.085 px | 0.133 px | 0.184 px |
| 8 | 54 | 0.076 px | 0.126 px | 0.162 px |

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

| tilt from straight down | views labelled | corners found | corners used | corner error |
| --- | --- | --- | --- | --- |
| 20 deg | 16 of 16 | 54 of 54 | 54 | 0.114 px |
| 30 deg | 14 of 16 | 54 of 54 | 54 | 0.086 px |
| 35 deg | 11 of 16 | 53 of 54 | 52 | 0.104 px |
| 40 deg | 5 of 16 | 52 of 54 | 53 | 0.106 px |
| 45 deg | 7 of 16 | 50 of 54 | 48 | 0.089 px |
| 50 deg | 4 of 16 | 49 of 54 | 50 | 0.133 px |

| tilt from straight down | views | labelled | transposed | growth stopped short | too few detections | no affine seed | assignment short of corners | assignment residual over |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 deg | 16 | 16 | 7 | 0 | 0 | 0 | 0 | 0 |
| 45 deg | 16 | 7 | 4 | 0 | 0 | 0 | 2 | 7 |
| 50 deg | 16 | 4 | 3 | 6 | 1 | 0 | 1 | 4 |

| lateral CA | radial bias | corner error | corners found |
| ---: | ---: | ---: | ---: |
| 0.00% | +0.006 px | 0.106 px | 54 |
| 0.05% | +0.007 px | 0.105 px | 54 |
| 0.10% | +0.009 px | 0.104 px | 54 |
| 0.20% | +0.023 px | 0.107 px | 54 |
| 0.40% | +0.049 px | 0.109 px | 54 |

| thin prism | rms reprojection | focal error | principal point error | fitted k1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.000 | 0.097 px | 0.23 px | 1.34 px | 0.1248 |
| 0.002 | 0.098 px | 0.79 px | 1.79 px | 0.1237 |
| 0.005 | 0.098 px | 0.78 px | 6.97 px | 0.1213 |
| 0.020 | 0.095 px | 1.66 px | 27.91 px | 0.1312 |

| lens fall-off at the frame corner | corner gain | corner shift, centre 120 px | 120-200 px | 200 px out |
| ---: | ---: | ---: | ---: | ---: |
| natural only | 0.57 | 0.002 px | 0.003 px | 0.004 px |
| natural + 20% stop | 0.46 | 0.002 px | 0.003 px | 0.004 px |
| natural + 50% stop | 0.29 | 0.002 px | 0.003 px | 0.004 px |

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

<!-- exposure:start -->
| exposure | smear, predicted | corners found | corner shift, median | shift, worst |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 ms | 0.0 px | 54 of 54 | - | - |
| 2.0 ms | 1.4 px | 53 of 54 | 0.738 px | 1.294 px |
| 5.0 ms | 3.5 px | 28 of 54 | 1.770 px | 2.248 px |
| 10.0 ms | 7.0 px | 0 of 54 | - | - |
<!-- exposure:end -->

| true k3 | views used | rms reprojection | focal error | principal point error |
| ---: | ---: | ---: | ---: | ---: |
| 0.000 | 12 | 0.097 px | 0.23 px | 1.34 px |
| 0.010 | 12 | 0.097 px | 0.20 px | 1.33 px |
| 0.030 | 12 | 0.097 px | 0.29 px | 1.39 px |
| 0.060 | 12 | 0.097 px | 0.34 px | 1.26 px |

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

<!-- wide_field:start -->
| framing | board | r/f | true k3 | views placed | rms | focal error | principal point error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.35x | 5x4 | 0.89 | 0.00 | 7 of 8 | 0.079 px | 1.5 px | 0.3 px |
| 0.25x | 5x4 | 1.32 | 0.00 | 5 of 6 | 0.081 px | 0.1 px | 0.4 px |
| 0.25x | 5x4 | 1.32 | 0.15 | 3 of 6 | n/a | n/a | n/a |
| 0.20x | 5x4 | 1.86 | 0.00 | 3 of 6 | n/a | n/a | n/a |
<!-- wide_field:end -->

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

| supersamples | seeds | mean corner error | 95% interval | min | max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 12 | 0.138 px | +/- 0.007 px | 0.122 px | 0.158 px |
| 4 | 12 | 0.087 px | +/- 0.004 px | 0.078 px | 0.102 px |
| 8 | 12 | 0.072 px | +/- 0.005 px | 0.061 px | 0.093 px |

| Row time | Readout | Shear, bottom minus top | Predicted | Reprojection rms | Focal error | Principal point error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (global) | 0.0 ms | 0.10 px | 0.00 px | 0.097 px | 0.7 px | 0.4 px |
| 5 us | 2.4 ms | 0.56 px | 0.63 px | 0.131 px | 0.9 px | 1.1 px |
| 15 us | 7.2 ms | 2.01 px | 1.89 px | 0.270 px | 6.4 px | 2.5 px |
| 30 us | 14.4 ms | 4.09 px | 3.77 px | 0.513 px | 21.6 px | 1.1 px |

<!-- rs_fix:start -->
| Row time | Readout | Reprojection rms, uncorrected | corrected | Focal error, uncorrected | corrected |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 (global) | 0.0 ms | 0.101 px | 0.101 px | 0.9 px | 0.9 px |
| 5 us | 2.4 ms | 0.133 px | 0.099 px | 2.3 px | 1.3 px |
| 15 us | 7.2 ms | 0.271 px | 0.101 px | 7.5 px | 0.3 px |
| 30 us | 14.4 ms | 0.518 px | 0.102 px | 26.4 px | 1.2 px |
<!-- rs_fix:end -->

<!-- rs_motion:start -->
| Motion assumed | Reprojection rms | Focal error |
| ---: | ---: | ---: |
| 0.8x the true rate | 0.158 px | 1.9 px |
| 0.9x the true rate | 0.124 px | 1.6 px |
| 1.0x the true rate | 0.102 px | 1.2 px |
| 1.1x the true rate | 0.101 px | 0.9 px |
| 1.2x the true rate | 0.123 px | 1.6 px |
<!-- rs_motion:end -->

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

<!-- defocus:start -->
| defocus, px rms | corners found | views placed | corner error, median | reprojection rms | focal error | principal point error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 54 of 54 | 6 of 6 | 0.106 px | 0.090 px | 0.9 px | 1.7 px |
| 0.25 | 54 of 54 | 6 of 6 | 0.106 px | 0.090 px | 0.9 px | 1.7 px |
| 0.50 | 54 of 54 | 6 of 6 | 0.089 px | 0.088 px | 0.3 px | 0.8 px |
| 0.70 | 54 of 54 | 3 of 6 | 0.123 px | no fit | no fit | no fit |
| 1.00 | 16 of 54 | 0 of 6 | - | no fit | no fit | no fit |
<!-- defocus:end -->

<!-- defocus_optics:start -->
| aperture | f-number | 2 cm | 5 cm | 10 cm | 20 cm | 40 cm |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4.5 mm | f/1.4 | 0.10 px | 0.22 px | 0.40 px | 0.66 px | 0.99 px |
| 3.1 mm | f/2.0 | 0.07 px | 0.15 px | 0.27 px | 0.46 px | 0.68 px |
| 1.6 mm | f/3.9 | 0.03 px | 0.08 px | 0.14 px | 0.24 px | 0.35 px |
| 0.8 mm | f/7.9 | 0.02 px | 0.04 px | 0.07 px | 0.12 px | 0.18 px |
<!-- defocus_optics:end -->

<!-- defocus_focal:start -->
| focal length | 1 cm | 2 cm | 5 cm | 10 cm | 40 cm |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6.3 mm | 0.02 px | 0.03 px | 0.08 px | 0.14 px | 0.35 px |
| 12.5 mm | 0.07 px | 0.13 px | 0.31 px | 0.56 px | 1.38 px |
| 25.0 mm | 0.28 px | 0.55 px | 1.28 px | 2.28 px | 5.60 px |
<!-- defocus_focal:end -->

