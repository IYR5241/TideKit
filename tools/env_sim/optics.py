"""Regional reflectance surrogate in RGB. All distances/BRDF scales below are priors."""

import numpy as np
import cv2 as cv

WEATHER = "Clear Sunny Cloudy LightRain HeavyRain LightSnow HeavySnow".split()
STATES = ["normal", "rain_wet", "snow_cover"]


def group(w):
    return ["clear", "clear", "cloud", "rain", "rain", "snow", "snow"][WEATHER.index(w)]


def phase(h):
    if 7 <= h < 17:
        return "day"
    if 5.5 <= h < 7 or 17 <= h < 19:
        return "dusk"
    if 5 <= h < 5.5 or 19 <= h < 19.5:
        return "twilight"
    return "night"


def default_state(w):
    return "rain_wet" if "Rain" in w else "normal"


def array(x):
    return np.asarray(x, float)


def rgb(d):
    return array([d[k] for k in "rgb"])


def blend(a, b, w):
    return a + (b - a) * w


def hsv(x):
    return (
        cv.cvtColor(
            np.uint8(np.clip(np.rint(x), 0, 255)).reshape(-1, 1, 3), cv.COLOR_RGB2HSV
        )
        .reshape(-1, 3)
        .astype(float)
    )


def tone(x):
    return 255 * (np.maximum(0, x) / (1 + np.maximum(0, x))) ** (1 / 2.2)


def inverse(c):
    y = np.clip(array(c) / 255, 0.01, 0.98) ** 2.2
    return y / (1 - y)


def rounded(x):
    return np.round(x, 5).tolist()


def safe_log(x):
    return np.log(np.maximum(x, 1e-5))


REGIONS = "sea river grass sand shoal rock opening foam tree".split()


class Optics:
    def __init__(self, fit=None):
        """Analytic priors replace proprietary curves, textures and material tables."""
        self.fit = fit

        def color(values):
            return dict(zip("rgb", values))

        def water(murk, scatter):
            floats = {
                "_AbsorptionMurkiness": murk,
                "_OvercastAbsorptionMurkiness": 1.4 * murk,
                "_AmbientScatterStrength": 1.0,
                "_OvercastAmbientScatterStrength": 0.8,
                "_WaterColorOverrideByGlobal": 0.55,
                "_ReflectionPower": 5,
                "_UseTODReflectionColor": 1,
                "_FoamStrength": 1.2,
            }
            colors = {
                "_AbsorptionCoeff": color([1.3, 0.64, 0.39]),
                "_OvercastAbsorptionCoeff": color([1.1, 0.73, 0.51]),
                "_ScatteringCoeff": color(scatter),
                "_OvercastScatteringCoeff": color(0.75 * array(scatter) + 0.05),
            }
            return {"m_Floats": floats, "m_Colors": colors}

        self.mat = [water(1.3, [0.04, 0.62, 1.3]), water(0.85, [0.05, 0.61, 0.39])]
        self.surf = {
            "_BeachGlobalTintColor": color([1.35, 1.19, 0.51]),
            "_BeachBaseRoughness": 0.82,
            "_BeachBaseRoughness2": 0.36,
            "_SnowColor1": color([0.91, 0.94, 1]),
        }
        self.snow = dict(
            snowCoverage=0.89,
            grassSnowCoverage=0.85,
            snowSpecular=0.16,
            snowRoughness=0.5,
        )
        self.rain = dict(enableSplash=1, splashLifeTime=0.5)
        depth = np.linspace(0.0, 1.0, 256)[:, None]
        self.ab = np.exp(-depth * array([1, 0.36, 0.21]))
        self.sc = 0.45 + depth * array([0.18, 0.51, 0.85])
        self.gt = np.tile([0.49, 0.78, 0.32], (256, 1))
        self.mask = np.random.default_rng(1234).random((96, 192))

    def light(self, h, w, weight=1.0, out=False):
        """Local solar time, 0..1 weather strength, smooth outgoing transitions."""
        if not 0 <= h < 24 or w not in WEATHER or not 0 <= weight <= 1:
            raise ValueError((h, w, weight))
        if out:
            weight = weight * weight * (3 - 2 * weight)
        density = weight * (1 if w.startswith("Heavy") else 0.46)
        rain = density if "Rain" in w else 0.0
        snow = density if "Snow" in w else 0.0
        cloud = weight * dict(clear=0.0, cloud=0.72, rain=0.94, snow=0.85)[group(w)]
        elev = 65 * np.cos(np.pi * (h - 12) / 12)
        daylight = np.clip((elev + 11) / 23, 0, 1)
        warmth = np.exp(-(((elev - 1) / 13) ** 2)) * (1 - 0.68 * cloud)
        sky = blend(array([0.32, 0.46, 0.83]), array([0.74, 0.88, 1.0]), daylight)
        sky = blend(sky, array([1.0, 0.53, 0.27]), warmth)
        sun = blend(array([1.0, 0.99, 0.96]), array([1.0, 0.42, 0.18]), warmth)
        return dict(
            elevation=elev,
            riverWaterOvercast=cloud,
            rainDropDensity=rain,
            snowDensity=snow,
            cloudLayer2AreaMultiply=cloud,
            cloudLayer2DarkCloudIntensity=1.0,
            lightColor=sun,
            lightIntensity=(7.8 if w == "Sunny" else 7.0)
            * daylight
            * (1 - 0.69 * cloud),
            skyColor=sky,
            equatorColor=sky * 0.92,
            groundColor=sky * 0.65,
            skySHIntensity=0.88 + 0.26 * daylight,
            deepFogGradient0=np.r_[sky, 0.44],
            deepFogDistance0=21.0,
            deepFogDistance1=44.0,
            deepFogDistance2=87.0,
            deepFogDensity=0.25 + 1.3 * cloud,
            deepFogDensityFadeDistance=17.0,
            ColorAdjustmentsPostExposure=0.1,
            ColorAdjustmentsColorFilter=array([1, 1, 1]),
            ColorAdjustmentsContrast=4,
            waterScatterMainLightColor=array([0.06, 0.53, 0.99]),
            waterScatterSkyColor=array([0.05, 0.45, 1.0]),
            waterSpecularColor=sky,
            rainWetness=rain,
        )

    def radiance(self, h, w, state="normal", weight=1.0, out=False):
        if state not in STATES:
            raise ValueError(state)
        p = self.light(h, w, weight, out)
        q = self.surf

        def c(k):
            return p[k][:3]

        def sf(k):
            return float(p[k])

        a = sf("riverWaterOvercast")
        rain = sf("rainDropDensity")
        snow = sf("snowDensity")
        wet = float(state == "rain_wet")
        cover = float(state == "snow_cover") * self.snow["snowCoverage"]
        sun = max(0, np.sin(np.deg2rad(p["elevation"])))
        day = np.clip((p["elevation"] + 13) / 24, 0, 1)
        cloud = sf("cloudLayer2AreaMultiply") * sf("cloudLayer2DarkCloudIntensity")
        key = (
            c("lightColor") ** 1.65
            * sf("lightIntensity")
            / 7
            * (0.14 + 0.86 * sun**0.55)
            * (1 - 0.18 * cloud)
        )
        gi = (
            (0.6 * c("skyColor") + 0.25 * c("equatorColor") + 0.15 * c("groundColor"))
            ** 1.65
            * sf("skySHIntensity")
            * (0.24 + 0.76 * day)
        )
        light = 0.69 * key + 0.55 * gi
        fog = c("deepFogGradient0")
        distances = array([sf("deepFogDistance" + str(i)) for i in range(3)])
        density = sf("deepFogDensity") * p["deepFogGradient0"][3]

        def post(x, dist=8):
            tau = (
                density
                * (dist / (sf("deepFogDensityFadeDistance") + dist))
                * np.mean(dist / (distances + dist))
            )
            x = (
                blend(x, fog * gi, 1 - np.exp(-tau))
                * 2 ** sf("ColorAdjustmentsPostExposure")
                * c("ColorAdjustmentsColorFilter")
            )
            return 0.18 * (np.maximum(x, 0.00001) / 0.18) ** (
                1 + sf("ColorAdjustmentsContrast") / 100
            )

        def water(idx, depth):
            mat = self.mat[idx]
            F = mat["m_Floats"]
            C = mat["m_Colors"]

            def coeff(k):
                src = F if "_" + k in F else C

                def read(name):
                    return src[name] if src == F else rgb(src[name])

                return blend(read("_" + k), read("_Overcast" + k), a)

            m = coeff("AbsorptionMurkiness")
            t = np.exp(-depth * m * coeff("AbsorptionCoeff"))
            strength = coeff("AmbientScatterStrength")
            scat = coeff("ScatteringCoeff")
            if idx == 0:
                k = min(255, int(255 * (1 - np.exp(-depth * m))))
                t = t * self.ab[k]
                scatter = self.sc[k] * (
                    0.50 * scat * light
                    + 0.12 * c("waterScatterMainLightColor") * key
                    + 0.24 * c("waterScatterSkyColor") * gi
                )
                bed = array([0.20, 0.65, 0.36]) * light
            else:
                global_color = array([0.095, 0.38, 0.29]) * light
                scatter = (
                    scat * (0.8 * key + 0.42 * gi * strength)
                    + 0.24 * global_color * F["_WaterColorOverrideByGlobal"]
                )
                bed = array([0.23, 0.40, 0.22]) * light
            reflection = (
                (0.017 + 0.32 * 0.67 ** F["_ReflectionPower"])
                * gi
                * F["_UseTODReflectionColor"]
            )
            bulk = t * bed + (1 - t) * scatter
            shade = np.exp(-0.12 * m * depth) * (0.47 - 0.18 * rain - 0.06 * snow)
            return (
                bulk + reflection,
                bulk * (1 - array([0.65, 1, 0.57]) * shade) + reflection,
                m,
            )

        ocean, fish, om = water(0, 1.3)
        river, rf, rm = water(1, 0.28)
        shoal = water(0, 0.25)[0]
        glint = c("waterSpecularColor") * (0.08 + 0.28 * sun) * (0.21 * key + 0.22 * gi)
        grass = self.gt[round(255 * h / 24)] ** 1.6 * light
        sand = rgb(q["_BeachGlobalTintColor"]) * light * array([1, 0.63, 0.84])
        rough = blend(q["_BeachBaseRoughness"], q["_BeachBaseRoughness2"], wet)
        sand = sand * (1 - 0.43 * wet) + 0.052 * wet * gi * (1 - rough)
        ice = (
            rgb(q["_SnowColor1"]) * (0.55 * gi + 0.42 * key)
            + self.snow["snowSpecular"] * (1 - self.snow["snowRoughness"]) * gi
        )
        mask = cover * self.snow["grassSnowCoverage"] * self.mask.mean()
        tree = grass * 0.34 + 0.032 * gi
        grass = blend(grass, ice, mask)
        sand = blend(sand, ice, cover)
        rock = array([0.08, 0.12, 0.69]) * (0.16 * key + 0.85 * gi) + array(
            [0.004, 0.01, 0.115]
        ) * (1 - day)
        opening = array([0.048, 0.056, 0.105]) * gi + array([0.002, 0.005, 0.024]) * (
            1 - day
        )
        foam = self.mat[1]["m_Floats"]["_FoamStrength"] * (
            0.61 * light + 0.22 * gi
        ) + array([0.004, 0.095, 0.27]) * (1 - day)
        x = dict(
            sea=ocean,
            river=river,
            shoal=shoal,
            sea_fish=fish,
            river_fish=rf,
            crest=ocean + glint,
            grass=grass,
            tree=tree,
            sand=sand,
            specular=sand + glint * (1 - rough),
            ice=ice,
            rock=rock,
            opening=opening,
            foam=foam,
        )
        z = {
            k: post(v, 14 if k in ("sea", "sea_fish", "crest") else 8)
            for k, v in x.items()
        }
        meta = dict(
            elevation=p["elevation"],
            main=c("lightColor"),
            intensity=sf("lightIntensity"),
            GI=c("skyColor"),
            fog=fog,
            distances=distances,
            EV=sf("ColorAdjustmentsPostExposure"),
            contrast=sf("ColorAdjustmentsContrast"),
            filter=c("ColorAdjustmentsColorFilter"),
            scatter=c("waterScatterMainLightColor"),
            river_overcast=a,
            sea_murk=om,
            river_murk=rm,
            wet_asset=sf("rainWetness"),
            roughness=rough,
            grass_snow_mask=mask,
            splash=rain * self.rain["enableSplash"] * self.rain["splashLifeTime"],
            rain=rain,
            snow=snow,
            cloud=cloud,
            warmth=(light[0] - light[2]) / (light[0] + light[2] + 1e-6),
        )
        return z, meta

    def predict(self, h, w, state="normal", weight=1.0, out=False):
        z, m = self.radiance(h, w, state, weight, out)
        colors = {}
        for k, x in z.items():
            base = {
                "sea_fish": "sea",
                "river_fish": "river",
                "crest": "sea",
                "specular": "sand",
                "tree": "grass",
            }.get(k, k)
            correction = 1
            if self.fit and base != "ice":
                f = self.fit
                corr = (
                    array(f["global"])
                    + array(f["material"].get(base, [0] * 3))
                    + f["warm_axis"] * m["warmth"] * array([1, 0, -1])
                )
                correction = np.exp(np.clip(corr, -2, 2))
                if state == "snow_cover" and base in ["grass", "sand"]:
                    correction = blend(correction, 1, 0.65 if base == "grass" else 0.95)
            colors[k] = tone(x * correction)
        colors["opening"] *= min(1, 0.84 * max(colors["rock"]) / max(colors["opening"]))
        line = blend(array([240, 61, 66]), colors["sea"], 0.13)
        colors["red_line"] = line * (0.62 + 0.38 * min(1, colors["sea"].max() / 165))
        colors["float"] = blend(colors["red_line"], colors["crest"], 0.19)
        colors["splash_light"] = blend(colors["crest"], colors["foam"], 0.6)
        colors["splash_dark"] = colors["sea"] * (1 - 0.48 * m["rain"])
        colors["flake"] = 0.72 * colors["ice"] + 65
        return colors, m


def diagnostics(c):
    out = {}
    for k in ("sea", "river"):
        x, y = c[k], c[k + "_fish"]
        a, b = hsv([x, y])
        out[k] = dict(
            hsv=a,
            B_G=x[2] - x[1],
            B_R=x[2] - x[0],
            dV=a[2] - b[2],
            dG=x[1] - y[1],
            dS=b[1] - a[1],
            rb=y[0] / y[2],
            dlog_bg=np.log(y[2] / y[1]) - np.log(x[2] / x[1]),
        )
    for k in ["red_line", "float"]:
        x = c[k]
        out[k] = dict(hsv=hsv(x)[0], redness=x[0] - max(x[1:]))
    for k in [
        "shoal",
        "sand",
        "grass",
        "foam",
        "rock",
        "opening",
        "tree",
        "crest",
        "specular",
        "splash_light",
        "splash_dark",
        "flake",
    ]:
        out[k] = hsv(c[k])[0]
    return out
