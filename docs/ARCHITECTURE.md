# 系统架构

[返回首页](../README.md) · [标定指南](ENV_CALIBRATION_GUIDE.md) · [贡献指南](../CONTRIBUTING.md)

TideKit 将桌面交互、会话内进程管理和视觉决策分开。运行一次任务时，主桌面有一个 WinForms Host，分身内有一个 SessionAgent 和一个 Python Runner。MaaFramework、动作回调、识别器和推理会话位于同一个 Runner 进程内。更换任务会启动新的 Runner，任务之间不复用光照投票或自适应追踪器。

## 1. 从面板到任务进程

```mermaid
sequenceDiagram
    participant H as WinForms Host
    participant A as SessionAgent
    participant R as Python Runner
    participant M as MaaFramework Tasker
    participant D as Local files
    H->>A: START_TASK | task | request
    A->>A: Validate task and check child handle
    A->>R: Start with config, status and stop paths
    A-->>H: OK | pid
    R->>D: Publish starting
    R->>M: Load bundle, bind controller and post task
    loop During the task
        M-->>R: Action callbacks
        R->>D: Replace snapshot and flush ledger
        H->>D: Read latest snapshot
    end
    H->>A: STOP_TASK
    A->>D: Create request-specific stop file
    R->>M: Request stop and wait
    M-->>R: Release inputs and finish callbacks
    R->>D: Publish stopped
    R-->>A: Exit
```

[TaskPanel.cs](../desktop_clone/UI/TaskPanel.cs) 维护任务选择、快捷配置和状态栏。快捷控件将修改写入同目录临时文件再替换本地 JSON。「完整配置」只在缺失时复制模板，已有 JSON 即使损坏也可打开修复。启动前重新读取面板，Runner 再对照[模板](../config/suite_config.example.json)验证整份配置。字段集、类型、枚举、取值范围和方向键都要通过检查。

[MainForm.cs](../desktop_clone/UI/MainForm.cs) 负责连接、启动游戏和处理进游流程。默认由 [auto_enter_game.py](../desktop_clone/auto_enter_game.py) 辅助进入游戏。打开 `start_game` 后改由 Runner 在已连接窗口执行进游节点。登录验证或版本更新可能需要人工处理。

## 2. 会话与输入通道

| 通道 | 两端 | 数据与边界 |
| --- | --- | --- |
| RDP | 主窗体与本机子会话 | [RdpInterop.cs](../desktop_clone/Session/RdpInterop.cs) 将目标设为 `localhost`，设置 `ConnectToChildSession`。ActiveX 控件负责显示、尺寸同步和普通桌面交互。 |
| 命名管道 | Host 与 [SessionAgent.cs](../desktop_clone/Session/SessionAgent.cs) | 按子会话 ID 命名。管道 ACL 授权当前用户和本机管理员。按行请求与响应，承载任务控制、窗口操作和鼠标端点协商。 |
| UDP 回环 | [RawMouseBridge.cs](../desktop_clone/Session/RawMouseBridge.cs) 与代理 | 代理在回环地址绑定动态端口，通过 `RAW_MOUSE_ENDPOINT` 返回端口和会话校验值。主机从 `WM_INPUT` 读取相对位移、按键和滚轮，编码为 20 字节数据包。代理检查来源、长度和校验值后构造 `SendInput` 事件。 |
| 文件与标准流 | Runner、代理与面板 | 标准输出按行发送 UTF-8 JSON，代理将输出和错误追加到 `logs/`。主机从 `cache/runner-<sid>.json` 读取最新状态，并核对进程和会话。 |

鼠标桥用于人工操作分身内的 3D 视角。激活时临时固定主机指针位置，释放捕获或失焦时解除钩子并清理按键。自动任务使用分身内 Win32 控制器的 Seize 输入。回环数据包校验值用于识别当前会话，不提供网络加密。直接在主桌面运行 Runner 会占用该桌面的键鼠。

[SystemEnvironment.cs](../desktop_clone/Interop/SystemEnvironment.cs) 负责 Child Session 和显示策略。需要时，[SessionAgentBootstrap.cs](../desktop_clone/Session/SessionAgentBootstrap.cs) 通过短期计划任务在登录或远程连接时启动 `--session-agent`。[ChildGameProfileManager.cs](../desktop_clone/Session/ChildGameProfileManager.cs) 将主桌面图形配置备份至本地 `config/`，用于分身结束后的恢复。若启动或恢复异常，先保留备份并检查主机日志。

## 3. 调度、取消与故障

[RunnerProcess.cs](../desktop_clone/Session/RunnerProcess.cs) 只接受 `fishing_coastal`、`fishing_river` 和 `beachcombing`。代理串行处理命令，持有的子进程仍活动时拒绝下一次启动。每次启动分配请求 GUID 和独立的 `cache/stop-<request>.flag`。`CANCEL_START` 需匹配当前请求，防止迟到的取消影响后续任务。收到 PID 仅表示进程已启动，窗口连接和动作结果以快照为准。

[runner.py](../tidekit/runner.py) 把任务映射到资源节点，保留上游节点名以兼容现有管线。[options.py](../tidekit/options.py) 将运行策略、按键和任务参数转换为节点覆盖，`close_game` 由调度器单独处理。每次运行按顺序执行可选进游、一个主任务和可选关游戏。主任务失败或停止时跳过后续节点。

```mermaid
stateDiagram-v2
    [*] --> starting
    starting --> connected: First capture succeeds
    starting --> connecting: Capture attempt fails
    connecting --> connecting: Try next method
    connecting --> connected: Valid frame
    connected --> running: Post node
    running --> running: Next node
    running --> stopping: Stop during job
    stopping --> stopped: Callbacks finished
    starting --> stopped: Stop already requested
    connecting --> stopped: Cancel before binding
    connected --> stopped: Cancel before first node
    running --> stopped: Cancel between nodes
    running --> completed: All nodes succeeded
    starting --> failed: Invalid config or resource error
    connecting --> failed: No capture method works
    running --> failed: Job or callback fails
    starting --> ok: Self-check succeeds
    ok --> [*]
    stopped --> [*]
    failed --> [*]
    completed --> [*]
```

- **连接**要求当前会话恰有一个匹配标题和窗口类的游戏窗口。依次尝试 `FramePool`、`DXGI_DesktopDup_Window`、`ScreenDC`、`PrintWindow`。截图短边设为 720，空帧及不兼容的画面比例不能进入动作循环。
- **执行**同时检查原生任务结果与 Python 回调返回值。[registration.py](../tidekit/core/registration.py) 为每个动作维护完成事件，避免原生任务已取消时提前释放仍被回调使用的对象。
- **安全停止**由停止文件、Ctrl+C 或可接收的 SIGTERM 触发。Runner 等待任务时约每 100 毫秒检查一次，设置共享停止事件，再调用 `post_stop().wait()` 并等待回调完成。动作退出时释放输入和结算账本。停止耗时还取决于正在执行的回调。强停只使用代理保存的进程句柄，可能缺少最终快照和末段统计。
- **状态发布**由锁串行化。[file_io.py](../tidekit/core/file_io.py) 在目标目录创建独立临时文件，写入、刷新并原子替换。Windows 短暂拒绝替换时有限重试。持续失败会保留旧快照并向标准错误报告，面板可能暂时落后于日志。
- **退出码**为成功或协作停止 `0`、配置或运行异常 `1`、命令行解析错误 `2`。`--list-tasks` 在载入引擎前返回。`--self-check` 使用内存控制器测试任务回调，不连接游戏窗口。

## 4. 视觉管线与环境快照

| 管线 | 主循环 | 环境选择 |
| --- | --- | --- |
| [海钓](../tidekit/coastal/action.py) | 海面分割、轮廓巡逻、鱼影复核、准星定位、收竿，受阻时尝试码头恢复 | [7 个环境](../tidekit/coastal/env_profiles.py)。首个有效海面样本可立即锁定。切换需至少 4 次有效观察且跨度达到 6 秒，间隔超过 3 秒清空候选。 |
| [河钓](../tidekit/river/action.py) | 水域与内岛分割、跟岸和冲刺、停步复扫、抛竿、恢复巡逻 | [11 个环境](../tidekit/river/profiles.py)。通常需要 4 票。碎片夜水转暮光需 12 票，弱夜过渡需 16 票。积雪地表有 4 个内置分支。 |
| [赶海](../tidekit/beach/action.py) | 岛图定位、巡逻、检测与状态分类、接近、交互确认 | [6 个环境](../tidekit/beach/env.py)。剔除地图和无效帧，首次锁定后每 3 秒采样，连续 3 票换桶。 |

任务启动时读取不可变参数快照。任务级 `profile` 继承文件模式，`active` 应用光学建议，`shadow` 记录建议并保持原路由。可调字段被限制在各模块的允许范围内。损坏的环境文件回退到内置参数，显式模式仍然有效。统一任务配置损坏则直接拒绝启动。

### 从仿真到标定

1. [optics.py](../tools/env_sim/optics.py) 根据时刻、天气与地表状态估算材料颜色。[scenes.py](../tools/env_sim/scenes.py) 添加场景几何、粒子和交互提示，输出 BGR 帧与场景标注。
2. [classifier.py](../tools/env_sim/classifier.py) 从合成帧计算独立诊断值。[env_optical_features.py](../tidekit/vision/env_optical_features.py) 提取运行时亮度分位数、饱和度、水色、暖色面积和雨雪形态证据。预期标签来自合成条件，诊断标签可能为空，生效桶还受历史投票和有效帧门槛约束。
3. 根据[标定指南](ENV_CALIBRATION_GUIDE.md) 用同地点、同视角的 RGB 样本拟合颜色增益。保留另一组样本验证。拟合只影响当前仿真，不改写任务配置。用 `shadow` 对照实际候选，再按单桶、单字段修改并回归。
4. [光学回归](../tests/test_optics_sim.py) 在固定种子下检查粒子证据、昼夜优先级、特征一致性和投票间隔。[标准库回归](../tests/test_runner_and_cli.py) 覆盖模板、模式继承、锁桶和回退。实机收益需另行测量。

## 5. 账本与时间

[task_control.py](../tidekit/core/task_control.py) 维护任务活动时钟，扣除失焦等待。嵌套动作共享同一任务会话。[fishing_stop.py](../tidekit/core/fishing_stop.py) 按活动时长与收获数判断是否停止。[fishing_stats.py](../agent/fishing_stats.py) 在任务开始时确定 UTC+8 的游戏日，日界为 06:00。每个会话有独立编号，重复刷新覆盖同一条记录。文件锁保护读改写，临时文件替换保护读者。

[FishingReportService.cs](../desktop_clone/Services/FishingReportService.cs) 从共享账本计算当日汇总及相对基线的增量，按[物价表](../resource/data/material_prices.json)估值。赶海详情单独留存，日报只汇总共享账本。[MorningAutoFish.cs](../desktop_clone/Services/MorningAutoFish.cs) 使用本机时间 06:30 和电源状态决定是否启动海钓。系统唤醒、游戏日和任务活动时长使用不同的时间基准。
