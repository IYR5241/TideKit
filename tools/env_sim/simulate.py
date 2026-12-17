"""Generate diagnostic frames in memory and evaluate optical features locally."""

import argparse
import collections
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

from calibration import parse_samples, trained
from classifier import classify, features, target
from tidekit.vision.env_optical_features import extract_optical_features, weather_particle_evidence
from optics import Optics, WEATHER, default_state
from scenes import MODULES, render


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, help="JSON array of RGB measurements")
    parser.add_argument("--hour", type=float, action="append")
    parser.add_argument("--module", choices=MODULES, action="append")
    parser.add_argument("--weather", choices=WEATHER, action="append")
    parser.add_argument("--seed", type=int, default=531)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    fit = None
    if args.samples:
        samples = json.loads(args.samples.read_text(encoding="utf-8-sig"))
        fit = trained(Optics(), parse_samples(samples))
    model = Optics(fit)
    cases = itertools.product(
        args.module or MODULES, args.hour or [3, 5.25, 12, 18], args.weather or WEATHER
    )
    counts = collections.Counter()
    for i, (module, hour, weather) in enumerate(cases):
        state = "snow_cover" if weather.endswith("Snow") else default_state(weather)
        image, _ = render(model, module, hour, weather, state, args.seed + i)
        live = extract_optical_features(image)
        if live is None or image.shape != (720, 1280, 3):
            raise RuntimeError((module, hour, weather))
        observed = classify(module, features(image), None)
        counts[module] += 1
        if args.details:
            print(
                json.dumps(
                    dict(
                        module=module,
                        hour=hour,
                        weather=weather,
                        expected=target(module, hour, weather),
                        diagnostic=observed,
                        particles=weather_particle_evidence(live),
                    ),
                    allow_nan=False,
                )
            )
    print(
        json.dumps(
            dict(frames=sum(counts.values()), modules=counts, fit=fit), allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
