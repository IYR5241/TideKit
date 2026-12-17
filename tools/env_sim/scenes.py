"""Procedural, labelled diagnostic scenes, not game frames. Masks at 640x360."""

from pathlib import Path
import cv2 as cv
import numpy as np
from optics import array, blend, phase

ROOT = Path(__file__).resolve().parents[2]
MODULES = ["coastal", "river", "beach"]


def u8(x):
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


Y, X = np.indices((360, 640))


def render(
    o,
    mod,
    h,
    w,
    state,
    seed,
    *,
    positive=True,
    weight=1.0,
    out=False,
    particles=True,
    surface_glints=True,
    particle_seed=None
):
    rng = np.random.default_rng(seed)
    rgb, m = o.predict(h, w, state, weight, out)
    colors = {k: u8(v[::-1]).tolist() for k, v in rgb.items()}

    def grad(sz):
        return cv.resize(
            rng.normal(size=(sz, sz * 2)).astype("f"),
            (640, 360),
            interpolation=cv.INTER_CUBIC,
        )

    edge = (
        290
        + int(rng.integers(-54, 53))
        + np.sin(Y * 0.019 + rng.random() * 5) * 30
        + (Y - 180) * rng.uniform(-0.2, 0.2)
    )
    im = np.empty((360, 640, 3), np.uint8)
    gt = {}
    if mod == "coastal":
        sea = X < edge
        land = X >= edge + 77
        im[:] = colors["shoal"]
        im[sea] = colors["sea"]
        im[land] = colors["sand"]
        gt.update(water=sea, bank=land)
        for i in range(28):
            x, y = rng.integers([15, 10], [225, 350])
            cv.line(
                im,
                (int(x), int(y)),
                (int(x + 12), int(y - 2)),
                colors["crest"],
                1,
                cv.LINE_AA,
            )
    elif mod == "river":
        water = X < edge
        bank = X >= edge
        im[:] = colors["grass"]
        im[water] = colors["river"]
        ribbon = abs(X - 45 - 0.09 * Y) < 5
        im[X < 45 + 0.09 * Y] = u8(rgb["river"][::-1] * 0.59)
        im[ribbon] = colors["foam"]
        for x, y in [(479, 255), (466, 230), (494, 228), (423, 197)]:
            cv.circle(im, (x, y), int(rng.integers(32, 54)), colors["tree"], -1)
        if state == "snow_cover":
            noise = cv.resize(o.mask.astype("f"), (640, 360))
            spot = (noise > 0.47) & bank
            im[spot] = colors["ice"]
        gt.update(water=water & (X > 85), bank=bank, foam=ribbon)
    else:
        sea = X < edge - 175
        sand = X >= edge + 126
        im[:] = colors["shoal"]
        im[sea] = colors["sea"]
        im[sand] = colors["sand"]
        gt.update(water=~(sea | sand), bank=sand)
        rx = int(rng.integers(196, 246))
        ry = int(rng.integers(174, 245))
        cv.ellipse(im, (rx, ry - 43), (51, 45), 0, 0, 360, colors["rock"], -1)
        cv.ellipse(
            im,
            (rx - 4, ry - 63),
            (31, 14),
            0,
            0,
            360,
            u8(rgb["rock"][::-1] * 1.25).tolist(),
            -1,
        )
        if positive:
            cv.ellipse(im, (rx, ry - 15), (14, 7), 0, 0, 360, colors["opening"], -1)
        gt.update(reef=(rx, ry, 102, 88), hole=(rx, ry - 15) if positive else None)
        gt["water"][ry - 92 : ry + 3, rx - 53 : rx + 54] = False
    if mod != "beach":
        k = "sea" if mod == "coastal" else "river"
        fx, fy = int(rng.integers(139, 205)), int(rng.integers(81, 204))
        if positive:
            col = colors[k + "_fish"]
            cv.ellipse(im, (fx, fy), (17, 7), -18, 0, 360, col, -1)
            cv.fillConvexPoly(
                im,
                np.int32([[fx + 11, fy - 4], [fx + 23, fy - 13], [fx + 22, fy + 1]]),
                col,
            )
        gt["fish"] = [(fx * 2, fy * 2)] if positive else []
    wet = state == "rain_wet"
    for _ in range(15 if wet or state == "snow_cover" else 1):
        x, y = map(int, rng.integers([367, 13], [636, 348]))
        sx = int(rng.integers(2, 13))
        if surface_glints:
            cv.ellipse(im, (x, y), (sx, 2), -5, 0, 360, colors["specular"], -1)
    im = u8(
        im.astype("f") * (1 + 0.046 * grad(6) + 0.02 * grad(40))[:, :, None]
        + rng.normal(0, 1.6, im.shape).astype("f")
    )
    # Select visible counts for a stress test. Asset particle counts are not screen densities.
    fixed_rng = rng
    if particle_seed is not None:
        rng = np.random.default_rng(particle_seed)
    for _ in range(round(55 * m["splash"])):
        x, y = map(int, rng.integers([86, 36], [410, 285]))
        if not particles:
            continue
        cv.ellipse(im, (x, y), (9, 4), 0, 0, 360, colors["splash_dark"], -1)
        cv.ellipse(
            im, (x, y), (10, 5), 0, 185, 345, colors["splash_light"], 2, cv.LINE_AA
        )
    for _ in range(round(rng.uniform(80, 185) * m["rain"])):
        x, y = map(int, rng.integers([5, 2], [636, 346]))
        color = u8(0.55 * im[y, x] + 0.45 * array(colors["foam"])).tolist()
        length = int(rng.integers(6, 14))
        if particles:
            cv.line(im, (x, y), (x - 2, y + length), color, 1, cv.LINE_AA)
    for _ in range(round(rng.uniform(75, 170) * m["snow"])):
        x, y = map(int, rng.integers([2, 3], [636, 354]))
        rad = int(rng.integers(1, 4))
        if particles:
            cv.circle(im, (x, y), rad, colors["flake"], -1, cv.LINE_AA)
    rng = fixed_rng
    if rng.random() < 0.5:
        im = cv.flip(im, 1)
        for k in ["water", "bank", "foam"]:
            if k in gt:
                gt[k] = gt[k][:, ::-1]
        if mod != "beach":
            gt["fish"] = [(1278 - x, y) for x, y in gt["fish"]]
        else:
            gt["reef"] = (639 - rx, ry, 102, 88)
            if positive:
                gt["hole"] = (639 - rx, ry - 15)
    a = cv.resize(im, (1280, 720))
    if mod == "coastal":
        seg = (609, 402, 946, 201)
        gt["red"] = seg if positive else None
        if positive:
            col = u8(array(colors["red_line"]) * rng.uniform(0.72, 1.04)).tolist()
            cv.line(a, seg[:2], seg[2:], col, int(rng.integers(1, 3)), cv.LINE_AA)
            cv.circle(a, seg[2:], 6, colors["float"], -1)
        elif phase(h) == "dusk":
            cv.line(a, (700, 260), (970, 220), (62, 104, 191), 9, cv.LINE_AA)
    if mod == "beach":
        gt["prompt"] = positive
        if positive:
            icon = cv.imdecode(
                np.fromfile(
                    ROOT / "resource/image/exploration/tongs_catch_icon.png", np.uint8
                ),
                -1,
            )
            if icon is None:
                raise RuntimeError("catch icon missing")
            hh, ww = icon.shape[:2]
            patch = a[125 : 125 + hh, 580 : 580 + ww]
            patch[:] = u8(
                blend(
                    patch.astype(float),
                    icon[:, :, :3].astype(float),
                    icon[:, :, 3:] / 255,
                )
            )
    gt["positive"] = positive
    return a, gt
