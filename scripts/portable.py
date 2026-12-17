"""Build a portable distribution solely from release inputs."""
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = "config/suite_config.example.json"
SUITE = "TideKit"
EXCLUDED = {"bin", "obj", "publish", "debug", "logs", "cache", "on_error",
            "__pycache__", ".pytest_cache", ".git", "dist", "fishing_stats"}
SOURCES = ("tidekit/**/*.py", "desktop_clone/**/*.cs", "desktop_clone/*.csproj",
           "desktop_clone/*.manifest", "desktop_clone/*.ico", "desktop_clone/Web/*",
           "desktop_clone/auto_enter_game.py",
           "tools/env_sim/*.py", "scripts/*.ps1", "scripts/*.py", "tests/*.py",
           "licenses/*.md", "licenses/*.txt", "docs/*.md")
REQUIRED = (
    "LICENSE", "README.md", "README.en.md", "CONTRIBUTING.md", "THIRD_PARTY_NOTICES.md",
    "TideKit.exe", "tests/requirements.txt", ".github/workflows/ci.yml",
    "一键后台钓海鱼.bat", "一键后台钓河鱼.bat", "一键后台赶海.bat", "查看今日产物日报.bat",
    "config/coastal_env_profiles.json", "config/river_env_profiles.json", TEMPLATE,
    "tidekit/runner.py", "desktop_clone/auto_enter_game.py", "scripts/assets.json",
    "python/python.exe", "maafw/MaaFramework.dll",
)


def release_files():
    entries = set(REQUIRED)
    for pattern in SOURCES:
        entries.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern))
    for folder in ("python", "maafw"):
        for p in (ROOT / folder).rglob("*"):
            if p.is_file() and p.suffix.lower() not in (".tmp", ".pdb", ".pyc", ".pyo", ".log", ".flag"):
                entries.add(p.relative_to(ROOT).as_posix())
    assets = json.loads((ROOT / "scripts/assets.json").read_text(encoding="utf-8"))
    for name, digest in assets.items():
        if not name.startswith("resource/") or ".." in Path(name).parts:
            raise ValueError(name)
        if digest and sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Model digest mismatch: {name}")
        entries.add(name)
    for name in sorted(entries):
        p = ROOT / name
        if EXCLUDED.intersection(part.lower() for part in Path(name).parts):
            continue
        if p.resolve(strict=True) != p or not p.is_file():
            raise ValueError(f"Invalid release path: {name}")
        yield p, name
    yield ROOT / TEMPLATE, "config/suite_config.json"


def main():
    out = ROOT / "dist" / f"{SUITE}-win-x64.zip"
    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with ZipFile(tmp, "w", ZIP_DEFLATED, compresslevel=4) as bundle:
        for path, name in release_files():
            bundle.write(path, f"{SUITE}/{name}")
    with ZipFile(tmp) as bundle:
        bad = bundle.testzip()
        if bad:
            raise ValueError(f"CRC failure in {bad}")
        print(f"{len(bundle.infolist())} files")
    tmp.replace(out)
    print(out)


if __name__ == "__main__":
    main()
