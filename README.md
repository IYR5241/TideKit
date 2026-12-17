<h1 align="center">TideKit</h1>

<p align="center">《星布谷地》Windows 桌面分身与视觉自动化套件，支持海钓、河钓和赶海。</p>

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

[系统架构](docs/ARCHITECTURE.md) · [环境标定](docs/ENV_CALIBRATION_GUIDE.md) · [海钓参数](docs/COASTAL_ENV_PROFILES.md) · [参与开发](CONTRIBUTING.md)

**源码检出后即可构建桌面端、运行标准库测试和离线仿真。** 游戏任务与完整自检另需本地运行时和 7 份 ONNX 权重。仓库提供[资源路径与权重摘要](scripts/assets.json)，不含可执行文件、模型权重或个人配置。

## 核心特性

| 能力 | 工作方式 |
| --- | --- |
| 桌面分身 | WinForms 嵌入本机 Windows Child Session。RDP 显示分身，RawMouse 通过本机回环转发相对位移。锁定输入后可在主桌面继续操作。 |
| 海岸巡逻钓海鱼 | 沿海岸轮廓巡逻，结合海面分割、鱼影复核、抛竿准星和红线检测，遇码头时尝试绕行归岸。 |
| 河鱼渔场高速巡逻 | 面向俯视环形渔场。巡逻状态机协调冲刺、停步复扫、定点抛竿和恢复跟岸，支持限制每个停点的抛竿数。 |
| 双 ONNX 赶海 | 目标检测与状态分类协同判断候选，结合潮滩颜色、岩洞、地图和交互提示决定是否接近与采集。 |
| 日照与天气标定 | 海钓、河钓和赶海分别维护光照参数。离线渲染器可生成雨雪、晨昏与夜间场景，比较诊断分类和运行时特征。 |
| 产物日报与早起守护 | 共用本地账本，按游戏日汇总品种、数量和估值。可选托盘守护在本机时间 06:30 检查供电并启动海钓。 |

## 快速开始

### 用源码离线验证

在仓库根目录打开 PowerShell，确认 `python` 指向 64 位 Python 3.12。标准库测试先运行，随后为光学测试和仿真安装 NumPy 与无界面 OpenCV。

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

默认仿真在内存中生成 84 帧，三个模块各 28 帧。`--details` 可查看逐帧候选。诊断值 `null` 表示证据不足。仿真检查渲染、提取和分类逻辑，不能据此推算实机产量。

### 在 Windows x64 运行

1. 将可信的完整便携包解压到可写目录，或在源码构建后补齐匹配的 `python/`、`maafw/` 与模型文件。需 CPython 3.12.10、MaaFramework 5.14.2 及其绑定和[配套依赖](THIRD_PARTY_NOTICES.md)。仅安装测试依赖无法运行游戏任务。
2. 先执行下方自检。看到最后一条 JSON 的 `state` 为 `ok` 后，再启动主程序。自检使用合成帧验证 Tasker 回调，加载模板、地图、图集、环境配置和模型，不搜索游戏窗口或发送实际输入。

```powershell
.\python\python.exe -B -X utf8 tidekit/runner.py --self-check
.\TideKit.exe
```

3. 桌面分身需要管理员权限、远程桌面服务及支持 Child Session 的系统。启动会启用子会话、配置最小化持续渲染和 GPU 策略；分身内游戏强制以 **1280×720 最低画质 + 核显（节能 GPU）** 启动，退出后自动还原主桌面原高画质、原分辨率与独显偏好（备份保存在本地 `config/main_desktop_graphics_backup.json`）。默认保留重启自动预登录策略，显式指定 `--disable-arso` 会持久更改本机和用户策略。
4. 避免两桌面同时打开游戏。在分身内完成登录和更新。将角色移至海岸、环形淡水渔场或潮滩，通过一键脚本、桌面分身托盘或 Web 控制台启动任务；如需每日 06:30 自动唤醒并运行选定任务，执行 `.\TideKit.exe --morning-guardian --install-tasks` 注册开机守护与定时任务（支持在托盘或 Web 控制台自由切换并记住海钓 / 河鱼 / 赶海）。

| 一键入口 | 主程序参数 | Runner 任务 |
| --- | --- | --- |
| 一键后台钓海鱼.bat | `--auto-coastal-fish`，兼容 `--auto-fish` | `fishing_coastal` |
| 一键后台钓河鱼.bat | `--auto-river-fish` | `fishing_river` |
| 一键后台赶海.bat | `--auto-beachcombing` | `beachcombing` |
| 查看今日产物日报.bat | `--show-report` / `--open-web` | 打开本地 Web 控制台（概览配置与渔获日报） |
| 晨间 06:30 守护 | `--morning-guardian --install-tasks` / `--daemon` | 按持久化记忆自动唤醒并启动海钓 / 河鱼 / 赶海 |

按 Alt 或右 Ctrl 释放鼠标。Ctrl+Alt+S 切换分身桌面与游戏，Ctrl+Alt+L 锁定输入，Ctrl+Alt+M 隐藏或恢复窗口，**Ctrl+Alt+K 安全停止**。右键托盘可直接一键执行「停止任务并待机（保留虚拟屏）」或「彻底注销桌面分身并退出」。

## 系统架构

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

主机通过命名管道发送任务名和请求编号。分身代理最多持有一个活动 Runner。Runner 在同一 Python 进程内注册动作、加载资源并执行 Tasker。状态经逐行 JSON 和 `cache/runner-<sid>.json` 原子快照传递。详见[进程边界与停止流程](docs/ARCHITECTURE.md)。

| 目录 | 内容 |
| --- | --- |
| `desktop_clone/` | 分层 .NET 10 桌面端：`UI/`、`Session/`、`Services/`、`Interop/` 及进游脚本 |
| `tidekit/` | 分层 Python 引擎：`core/`、`vision/`、`navigation/`、`coastal/`、`river/`、`beach/`、`tasks/` 及 `runner.py` |
| `config/` | 统一配置模板、海钓与河钓标定 |
| `resource/` | 管线、模板、地图、图集、物价表、赶海标定及模型元数据 |
| `tools/env_sim/` | 合成场景、光学模型、诊断分类和 RGB 拟合 |
| `tests/` · `scripts/` | 离线回归、构建、冒烟、资源清单与便携打包 |

## 配置与环境分桶

[配置模板](config/suite_config.example.json) 定义完整字段。桌面端和发布脚本会在本地配置缺失时创建 `config/suite_config.json`。点「完整配置」编辑，保存后点「重载」。变更在下次任务生效。Runner 会拒绝缺失或额外字段、错误类型、重复方向键和越界值。

| 配置范围 | 关键字段与单位 |
| --- | --- |
| 公共 | `selected_task` 选择面板任务。`start_game` 在已连接的窗口执行进游动作，`start_timeout` 为 30–900 秒。`game_keys` 按语义映射按键。 |
| `runtime` | `focus_lost` 支持 `pause / return / background`。分身内默认暂停策略会尝试切回游戏。`display_profile` 支持 `Windowed16x9 / Fullscreen16x10`。`network_reconnect` 设置重试和等待秒数。 |
| `tasks.<任务名>` | `max_catches` 为 0–500，0 表示无限。`custom_stop` 启用后，`custom_target_catches` 和 `custom_max_duration_minutes` 至少一项为正，先达到的条件生效。计时扣除失焦暂停。 |
| 任务开关 | `auto_eat`、`record_harvest` 控制自动吃食物与持久记账（均默认开启）。关闭记录仍在内存计数。 |
| 海钓与河钓 | `target_quality` 支持 `all / gold_priority / gold_only`。`bite_timeout` 为 8–40 秒，`reel_timeout` 海钓 15–60 秒、河钓 6–30 秒。 |
| 巡逻 | 海钓 `coast_offset_px` 为 −40–260，可用 `allow_start_map_return` 开局返海。河钓 `bank_offset_px` 为 32–85，`max_spot_casts` 为 1–16。 |
| 赶海 | `strategy` 支持 `efficiency / balanced / thorough`，`view` 支持 `top_down / angled`。 |

任务级 `env_mode` 默认为 `profile`，沿用环境文件设置。`active` 使用光学分类，`shadow` 保留原分类并记录候选。分桶依据画面亮度、色彩与粒子证据。系统时钟不参与判定。

| 模块 | 配置与分桶 |
| --- | --- |
| [海钓](config/coastal_env_profiles.json) | 7 桶。晴天、阴天锁定，日雨、日雪、暖光、亮夜和暗夜可调。 |
| [河钓](config/river_env_profiles.json) | 11 桶。阴天、日雨、暖光、暮光可调，另有晴天、日雪、夜间和 4 个积雪地表桶。 |
| [赶海](resource/model/beach/beach_env_profiles.json) | 6 桶。晴天、日雪锁定，阴天、日雨、暖光和夜间可调。 |

## 直接运行与安全停止

直接启动 Runner 会在**当前会话**查找唯一匹配窗口并使用 Seize 键鼠输入。需要主桌面继续工作时，请使用分身入口。以下命令为每次运行生成独立停止文件名。

```powershell
$id = [guid]::NewGuid().ToString("N")
Write-Output "cache/$id.flag"
.\python\python.exe -B -X utf8 -u tidekit/runner.py --task fishing_river `
  --config config/suite_config.json --status-file "cache/$id.json" --stop-file "cache/$id.flag"
```

在同一目录的另一终端，用 `New-Item -ItemType File -Path <上方输出的路径>` 请求停止，或在原终端按 Ctrl+C。预先存在的停止文件会阻止任务启动。强停只终止代理持有的进程，可能丢失末段统计。

日报以 UTC+8 每日 06:00 为界，跨日任务归到启动时的游戏日。`config/fishing_stats/` 保存共享账本，`钓鱼产物记录/` 保存文本日报。按物价表首档估值，未知物品单列，赶海分项不重复计入。日志、缓存与诊断可能包含现场信息，请勿公开。

使用 `.\TideKit.exe --morning-guardian` 启动托盘守护。支持 `--scheduled-run` 和 `--dry-run-battery 8` 子参数。唤醒取决于硬件和电源策略，无外接电源超时默认跳过。显式添加 `--shutdown-on-battery` 会在倒计时结束后强制关机，可能丢失未保存的工作。构建和解压均不会注册早起计划。

## 构建与便携打包

Windows x64 上使用 .NET 10 SDK。前两条命令可在纯源码检出中执行，冒烟与打包需要完整运行时和权重。

```powershell
dotnet build desktop_clone/TideKit.csproj -c Release -warnaserror
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/build.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/smoke.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/package_portable.ps1 -Rebuild
Get-FileHash dist/TideKit-win-x64.zip -Algorithm SHA256
```

`build.ps1` 发布自包含单文件至根目录。冒烟覆盖配置恢复、RawMouse 编解码、隔离管道、合成日报、Python 测试、仿真与完整自检。打包按清单核对权重 SHA-256，使用模板生成包内配置，检查 ZIP 的 CRC 后替换目标。GitHub Actions 仅执行源码构建与离线测试。

## 使用边界与致谢

本项目用于本地视觉识别与桌面自动化研究，与游戏运营方无隶属关系。请在获准的环境中使用，遵守游戏规则，评估自动输入、系统设置和账号风险。离线测试无法验证真实会话、登录或长期运行效果。

项目自有代码采用 [AGPL-3.0-only](LICENSE)。感谢 MaaPetit、MaaFramework、MaaCommonAssets、XXB、PaddleOCR、ONNX Runtime 与 .NET 等上游项目。第三方代码、素材和模型保留各自权利，分发前请核对[第三方声明](THIRD_PARTY_NOTICES.md)。
