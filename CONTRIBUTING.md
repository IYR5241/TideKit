# 参与 TideKit 开发

从可复现的问题或明确的行为变化开始。对视觉识别的改动，请说明任务名、视角、环境桶、预期行为和实际行为。优先使用合成帧或最小参数样例复现。

## 开发环境

| 范围 | 所需环境 |
| --- | --- |
| 配置、命令行与统计 | Python 3.12 标准库。测试不需要游戏或第三方模块。 |
| 画面与光学仿真 | 64 位 Python 3.12 和 [tests/requirements.txt](tests/requirements.txt)。建议单独创建虚拟环境。 |
| 桌面端 | Windows x64、.NET 10 SDK、Windows Desktop 与 win-x64 运行时包。构建不需要管理员权限。 |
| 完整冒烟 | 匹配的 `python/`、`maafw/` 和 [scripts/assets.json](scripts/assets.json) 列出的 7 个模型。版本见[第三方说明](THIRD_PARTY_NOTICES.md)。 |

在仓库根目录运行 PowerShell。先用 `python --version` 确认解释器。日常开发只需完成与改动相关的步骤。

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

使用 `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` 可以逐项查看两组测试。仿真默认生成 84 帧，使用 `--module river --weather HeavyRain --hour 12 --details` 可缩小范围。诊断标签允许为空。新增分类规则时要同时覆盖命中、回退和相邻条件，避免只检查程序是否退出。

```powershell
dotnet build desktop_clone/TideKit.csproj -c Release -warnaserror
```

[持续集成](.github/workflows/ci.yml) 在 Windows 上分别构建桌面端和验证 Python 源码。标准库套件先于图像依赖安装执行。需要原生库的检查放入完整自检，避免在导入配置、列举任务或处理预先停止请求时初始化推理引擎。

## 代码边界

- `desktop_clone/` 负责窗口、分身、进程句柄和显示。新任务需同步更新代理白名单、面板标签和 Runner 入口。停止命令必须绑定当前任务或请求，避免按进程名批量终止。
- `tidekit/options.py` 对照模板校验整个配置。新增字段时同步检查默认值、类型、上下限、资源节点覆盖和读取端。配置格式不兼容时需说明迁移方式。
- `tidekit/{coastal,river,beach}/action.py` 组织任务流程。识别函数优先接受内存帧和显式参数。将帧内测量、跨帧投票和实际输入分开。退出路径负责释放输入并完成统计。
- 环境配置按任务读取。单桶调优请保留其他桶与公共基线，记录所用种子、预期变化及可能的副作用。参阅[标定说明](docs/ENV_CALIBRATION_GUIDE.md)与[系统架构](docs/ARCHITECTURE.md)。
- 回归测试把状态文件、合成账本及取消标志写入独立临时目录。涉及新资源时同步更新清单、加载检查、出处和许可。

## 完整运行时验证

仅在本地依赖齐备时执行。下面的命令不启动游戏。冒烟会重新发布根目录程序并检查配置恢复、RawMouse、命名管道、合成日报、Python 回归、仿真和 Tasker 回调。

```powershell
.\python\python.exe -B -X utf8 tidekit/runner.py --self-check --config config/suite_config.example.json
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/smoke.ps1
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/package_portable.ps1 -Rebuild
```

涉及输入、登录、图形设置或网络恢复时，请单独说明实机验证条件和未验证部分。实际启动分身需要管理员权限并可能改变系统策略。包内配置取自模板，权重按清单核对摘要，分发前还需检查依赖和素材授权。

## 提交与评审

1. 每个提交聚焦一个可解释的改动。使用 Conventional Commits，例如 `fix(runner): preserve the last snapshot on write failure` 或 `test(calibration): cover twilight vote reset`。
2. 用 `git diff --cached --stat` 和 `git diff --cached --check` 检查暂存范围与空白。不要提交运行时、权重、可执行文件、本地配置、账户标识、日志、截图、历史账本或发布包。复现材料须脱敏。
3. 拉取请求说明问题、解决方法、影响范围、回归命令与实际结果。若涉及用户行为，请同步更新中英文 README。引用第三方代码或资源时，保留归属并核实许可兼容性。
4. 提交前阅读 [AGPL-3.0](LICENSE) 和[第三方声明](THIRD_PARTY_NOTICES.md)，确保有权贡献相应内容。
