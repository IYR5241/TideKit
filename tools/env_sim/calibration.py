"""Regularized RGB log-gain fit on condition-by-material medians."""

import collections
import numpy as np
from optics import REGIONS, array, safe_log, inverse, rounded, hsv


def parse_samples(samples):
    if not isinstance(samples, list) or not samples:
        raise ValueError("Expected a non-empty sample list")
    for i, s in enumerate(samples):
        condition = (float(s["hour"]), s["weather"], s.get("state", "normal"))
        materials = s["materials"]
        if not materials:
            raise ValueError("Missing materials")
        for k, values in materials.items():
            data = array(values)
            if (
                k not in REGIONS
                or k == "tree"
                or data.ndim != 2
                or data.shape[1] != 3
                or not data.size
                or not np.isfinite(data).all()
                or data.min() < 0
                or data.max() > 255
            ):
                raise ValueError(f"Invalid sample {i}, {k}")
        yield i, condition, materials


def fit(o, rows):
    # A condition and material contribute once. Three common log gains + rank-one warm correction.
    cells = collections.defaultdict(list)
    for i, g, objects in rows:
        for k, p in objects.items():
            if k in ("scene", "tree"):
                continue
            cells[g, k].append(np.median(p, axis=0))
    data = []
    for (g, k), samples in cells.items():
        x, m = o.radiance(*g)
        y = np.clip(
            safe_log(inverse(np.median(samples, axis=0))) - safe_log(x[k]), -2, 2
        )
        data.append((g, k, y, m["warmth"]))
    axis = array([1, 0, -1])
    mean = np.median([r[2] for r in data], axis=0)
    bias = {}
    for it in range(6):
        for k in sorted({r[1] for r in data}):
            items = [
                v - mean - (beta if it else 0) * a * axis
                for _, j, v, a in data
                if j == k
            ]
            bias[k] = np.clip(np.sum(items, axis=0) / (len(items) + 0.65), -1.6, 1.6)
        mean = np.clip(np.mean([v - bias[k] for _, k, v, a in data], axis=0), -1.2, 1.2)
        beta = float(
            np.clip(
                sum(a * np.dot(axis, v - bias[k] - mean) for _, k, v, a in data)
                / (0.35 + sum(2 * a * a for _, _, _, a in data)),
                -1.3,
                1.3,
            )
        )
    return dict(
        global_=rounded(mean),
        material={k: rounded(x) for k, x in bias.items()},
        warm_axis=beta,
        cells=len(data),
    )


def trained(o, rows):
    f = fit(o, rows)
    f["global"] = f.pop("global_")
    return f


def stats(k, x):
    H, S, V = hsv(x).T
    R, G, B = x.T
    if k == "scene":
        return dict(mean_V=V.mean(), mean_S=S.mean(), R_B=(R - B).mean())
    if k == "opening":
        return {"opening_V": V.mean()}
    if k == "grass":
        return dict(
            grass_green_pct=100
            * np.mean((H >= 34) & (H <= 88) & (S > 55) & (G >= R - 8)),
            grass_snow_pct=100 * np.mean((S <= 45) & (V >= 185)),
        )
    if k == "shoal":
        return dict(
            shoal_green_pct=100
            * np.mean((H >= 38) & (H <= 101) & (V >= 46) & (S >= 42))
        )
    if k == "sand":
        return {"sand_V": V.mean()}
    if k not in ("sea", "river"):
        return {}
    result = {k + "_" + a: np.median(v) for a, v in zip("HSV", (H, S, V))}
    if k == "river":
        result.update(B_G=np.median(B - G), B_R=np.median(B - R))
    return result


def metrics(rows):
    out = {}
    for key in sorted({k for r in rows for k in r["errors"]}):
        v = array([r["errors"][key] for r in rows if key in r["errors"]])
        out[key] = dict(
            n=len(v),
            MAE=round(np.abs(v).mean(), 4),
            RMSE=round(np.sqrt(np.mean(v * v)), 4),
        )
    return out
