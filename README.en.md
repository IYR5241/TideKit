<h1 align="center">TideKit</h1>

<p align="center">A Windows Child Session host and computer vision toolkit for coastal fishing, river fishing and beachcombing in Petit Planet.</p>

<p align="center">
  <a href="README.md">简体中文</a> · <a href="README.en.md">English</a>
</p>

<p align="center">
  <img alt=".NET 10" src="https://img.shields.io/badge/.NET-10-512BD4?logo=dotnet">
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&amp;logoColor=white">
  <img alt="MaaFramework 5.14.2" src="https://img.shields.io/badge/MaaFramework-5.14.2-146C72">
  <img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX-Runtime-34495E?logo=onnx">
  <img alt="Windows x64" src="https://img.shields.io/badge/Windows-x64-0078D4">
  <a href="LICENSE"><img alt="AGPL-3.0" src="https://img.shields.io/badge/license-AGPL--3.0-8D4D34"></a>
</p>

[Architecture](docs/ARCHITECTURE.md) · [Environment calibration](docs/ENV_CALIBRATION_GUIDE.md) · [Coastal parameters](docs/COASTAL_ENV_PROFILES.md) · [Contributing](CONTRIBUTING.md) (guides in Chinese)

**A source checkout supports desktop builds, standard-library tests and offline simulation.** Live tasks and the full self-check also require the local runtime and seven ONNX models. The [asset manifest](scripts/assets.json) lists paths and model digests. Executables, weights and personal settings are excluded from Git.

## Features

| Component | Behavior |
| --- | --- |
| Desktop isolation | A WinForms host embeds a local Windows Child Session over RDP. RawMouse forwards relative motion over loopback. Lock input to keep using the main desktop during a task. |
| Coastal fishing | Follow the shoreline, verify fish shadows, align the casting reticle and monitor line tension. Pier recovery attempts to rejoin the coast after an obstacle. |
| River fishing | A patrol state machine coordinates sprinting, stationary rescans, casting and bank recovery on a top-down ring farm. Limit casts at each stop. |
| Beachcombing | Separate ONNX detection and state classification models work with shoal colors, rock openings, map checks and interaction prompts. |
| Lighting and weather | Each task has its own optical profiles. Render synthetic rain, snow, dusk and night scenes to compare diagnostic labels with runtime features. |
| Reports and scheduling | A shared local ledger tracks items, counts and estimated value by game day. An optional tray utility checks AC power at 06:30 local time before starting coastal fishing. |

## Quick start

### Verify a source checkout

Run these PowerShell commands from the repository root with 64-bit Python 3.12. The core tests run before NumPy and headless OpenCV are installed for image processing.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m compileall -q tidekit tools tests scripts desktop_clone/auto_enter_game.py
.\.venv\Scripts\python.exe -S tests/test_runner_and_cli.py
.\.venv\Scripts\python.exe -S tests/test_options_schema.py
.\.venv\Scripts\python.exe -S tests/test_env_profiles.py
.\.venv\Scripts\python.exe -S tests/test_harvest_ledger.py
.\.venv\Scripts\python.exe tidekit/runner.py --list-tasks
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r tests/requirements.txt
.\.venv\Scripts\python.exe tests/test_optics_sim.py
.\.venv\Scripts\python.exe tools/env_sim/simulate.py
```

The simulator renders 84 frames in memory, 28 per module. Add `--details` to inspect each frame. A `null` diagnostic means the evidence was inconclusive. These checks exercise rendering, feature extraction and classification. They cannot predict in-game catch rates.

### Run on Windows x64

1. Extract a trusted, complete portable bundle into a writable directory. For a source build, supply matching `python/` and `maafw/` directories and the model files. The bundle uses CPython 3.12.10, MaaFramework 5.14.2, its Python bindings and [runtime dependencies](THIRD_PARTY_NOTICES.md). The test dependencies alone are insufficient for live tasks.
2. Run the self-check first. Wait for the final JSON event to report `state` equal to `ok` before launching the host. The check loads models, templates, maps, the pier atlas and profiles. It exercises Tasker callbacks with synthetic frames, without enumerating game windows or sending input.

```powershell
.\python\python.exe -B -X utf8 tidekit/runner.py --self-check
.\TideKit.exe
```

3. The host requires administrator privileges, Remote Desktop Services and Windows support for Child Sessions. Startup enables child sessions, sets rendering and GPU policies, and strictly isolates the child-session game to **1280×720 lowest graphics + integrated GPU (power-saving)** while backing up and automatically restoring the main desktop's original high graphics, native resolution and discrete GPU preference (`config/main_desktop_graphics_backup.json`). Automatic Restart Sign-On settings are preserved by default.
4. Run the game in only one session. Complete sign-in and updates inside the child session. Position the character at the coast, ring farm or tidal flats and launch via any launcher, tray menu or the Web dashboard. To enable daily 06:30 auto-wake and auto-launch with persistent task memory (coastal / river / beachcombing), run `.\TideKit.exe --morning-guardian --install-tasks`.

| Launcher | Host flag | Runner task |
| --- | --- | --- |
| 一键后台钓海鱼.bat | `--auto-coastal-fish` or `--auto-fish` | `fishing_coastal` |
| 一键后台钓河鱼.bat | `--auto-river-fish` | `fishing_river` |
| 一键后台赶海.bat | `--auto-beachcombing` | `beachcombing` |
| 查看今日产物日报.bat | `--show-report` / `--open-web` | Open the local Web dashboard (overview, config & fishing diary) |
| Morning 06:30 Guardian | `--morning-guardian --install-tasks` / `--daemon` | Wake PC at 06:30 and launch remembered task |

Alt or right Ctrl releases the pointer. Ctrl+Alt+S switches between the child desktop and game, Ctrl+Alt+L toggles the input lock, and Ctrl+Alt+M hides or restores the window. **Ctrl+Alt+K requests a graceful stop.** Tray shutdown actions execute immediately without extra confirmation prompts.

## Architecture

```mermaid
flowchart TB
    H["WinForms Host"] <--> P["Named pipe"]
    P <--> A["Child Session Agent"]
    H <-->|RDP| A
    H -->|RawMouse · UDP loopback| A
    A <-->|Process control · JSON events| R["Standalone MaaFramework Runner"]
    R --> C["Coastal fishing"]
    R --> F["River fishing"]
    R --> B["Beachcombing"]
    C --> L[("Local harvest ledger")]
    F --> L
    B --> L
    L -->|Daily report| H
```

The host sends a task name and request ID over a named pipe. The child agent owns at most one active Runner. The Runner registers actions, loads resources and executes Tasker in one Python process. It emits newline-delimited JSON and atomically replaces `cache/runner-<sid>.json`. See [process boundaries and cancellation](docs/ARCHITECTURE.md).

| Directory | Contents |
| --- | --- |
| `desktop_clone/` | .NET 10 WinForms, RDP, RawMouse, session agent, reports and scheduler |
| `tidekit/` | Layered Python engine: `core/`, `vision/`, `navigation/`, `coastal/`, `river/`, `beach/`, `tasks/`, and `runner.py` |
| `config/` | Configuration template, coastal and river profiles |
| `resource/` | Pipelines, templates, maps, pier atlas, prices, beach profiles and model metadata |
| `tools/env_sim/` | Synthetic scenes, optical model, diagnostic classifier and RGB fitting |
| `tests/` · `scripts/` | Offline regression tests, build scripts, smoke tests, asset manifest and packaging |

## Configuration and optical profiles

The [template](config/suite_config.example.json) defines the complete schema. The host and publish script create `config/suite_config.json` when missing. Choose **完整配置** (Edit configuration), save, then select **重载** (Reload). Changes take effect on the next task. The Runner rejects missing and extra fields, incorrect types, duplicate movement bindings and out-of-range values.

| Scope | Fields and units |
| --- | --- |
| General | `selected_task` sets the panel selection. `start_game` runs the entry action on an attached window. `start_timeout` accepts 30–900 seconds. `game_keys` maps actions to keys. |
| `runtime` | `focus_lost` accepts `pause / return / background`. Inside a child session the default pause policy attempts to refocus the game. `display_profile` accepts `Windowed16x9 / Fullscreen16x10`. `network_reconnect` controls retries and wait time in seconds. |
| `tasks.<name>` | `max_catches` accepts 0–500, with 0 for unlimited. When `custom_stop` is on, at least one of `custom_target_catches` and `custom_max_duration_minutes` must be positive. The first limit reached ends the task. Focus pauses are excluded. |
| Task switches | `auto_eat` and `record_harvest` control auto-eating and harvest persistence (both enabled by default). Counts remain in memory if recording is off. |
| Fishing | `target_quality` accepts `all / gold_priority / gold_only`. `bite_timeout` is 8–40 seconds. `reel_timeout` is 15–60 seconds for coastal fishing and 6–30 for river fishing. |
| Patrol | Coastal `coast_offset_px` ranges from −40 to 260. `allow_start_map_return` enables initial coast recovery. River `bank_offset_px` ranges from 32 to 85, with `max_spot_casts` from 1 to 16. |
| Beachcombing | `strategy` accepts `efficiency / balanced / thorough` and `view` accepts `top_down / angled`. |

Each task defaults to `env_mode=profile`, which inherits the module setting. `active` applies optical classification. `shadow` keeps legacy routing and logs the proposed label. Classification uses image brightness, color and particle evidence independently of the system clock.

| Module | Profiles |
| --- | --- |
| [Coastal](config/coastal_env_profiles.json) | 7 profiles. Bright and overcast daylight are locked. Tune daytime rain and snow, warm light, bright night and dark night. |
| [River](config/river_env_profiles.json) | 11 profiles. Tune overcast daylight, rain, dusk and twilight. Sunny daylight, daytime snow, night and four snow-covered bank profiles are built in. |
| [Beach](resource/model/beach/beach_env_profiles.json) | 6 profiles. Clear daylight and daytime snow are locked. Tune overcast daylight, rain, dusk and night. |

## Direct execution and graceful shutdown

The CLI attaches to exactly one matching window in the **current session** and uses Seize input. Use the child-session launchers to keep the main desktop available. This example prints a unique stop path for each invocation.

```powershell
$id = [guid]::NewGuid().ToString("N")
Write-Output "cache/$id.flag"
.\python\python.exe -B -X utf8 -u tidekit/runner.py --task fishing_river `
  --config config/suite_config.json --status-file "cache/$id.json" --stop-file "cache/$id.flag"
```

From a second terminal in the same directory, create the printed file with `New-Item -ItemType File -Path <printed-path>`, or press Ctrl+C in the first terminal. A pre-existing stop file prevents startup. Force stop terminates only the process owned by the agent and can lose the latest records.

The game day starts at 06:00 UTC+8. A session crossing that boundary belongs to its starting day. The shared ledger lives in `config/fishing_stats/` and text reports in `钓鱼产物记录/`. Reports use first-tier prices, list unpriced items separately and exclude duplicate beach detail records. Logs, caches and diagnostics can contain local data. Keep them private.

Run `.\TideKit.exe --morning-guardian` for the tray scheduler. Subcommands include `--scheduled-run` and `--dry-run-battery 8`. Wake timers depend on hardware and power policy. If AC power stays unavailable, the default is to skip the task. Adding `--shutdown-on-battery` forces shutdown at the end of the countdown and may discard unsaved work. Building or extracting the bundle does not schedule morning runs.

## Build and package

Use the .NET 10 SDK on Windows x64. The first two commands work from a source checkout. Smoke tests and packaging require the complete runtime and weights.

```powershell
dotnet build desktop_clone/TideKit.csproj -c Release -warnaserror
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/smoke.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/package_portable.ps1 -Rebuild
Get-FileHash dist/TideKit-win-x64.zip -Algorithm SHA256
```

`build.ps1` publishes a self-contained executable to the root. Smoke tests cover configuration recovery, the RawMouse codec, an isolated pipe, a synthetic report, Python tests, simulation and full self-check. Packaging verifies model SHA-256 digests, creates the bundled configuration from the template and checks ZIP CRCs before replacing the destination. GitHub Actions covers source builds and offline tests.

## Responsible use and acknowledgments

This independent project supports local computer vision and desktop automation research. Use it only where authorized, follow the game's rules and consider the risks of automated input, system changes and account restrictions. Offline tests cannot verify session behavior, sign-in or long-running gameplay.

Project code is licensed under [AGPL-3.0-only](LICENSE). Thanks to MaaPetit, MaaFramework, MaaCommonAssets, XXB, PaddleOCR, ONNX Runtime and .NET. Third-party code, assets and models retain their respective rights. Review the [third-party notices](THIRD_PARTY_NOTICES.md) before redistribution.
