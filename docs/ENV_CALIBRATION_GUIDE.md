# 三模块全天候环境标定

配置在各任务启动时读取。每次启动任务都会创建新的 Runner 进程。已经运行的任务继续使用原有快照。无需重启游戏。

## 配置与分桶

| 模块 | 配置文件与单桶入口 | 锁定桶 | 可调桶 |
| --- | --- | --- | --- |
| 海钓 | [config/coastal_env_profiles.json](../config/coastal_env_profiles.json) 的 `environments` | `day_bright` 晴天、`day_overcast` 阴天 | `day_rain` 日雨、`day_snow` 日雪、`sunset_warm` 晨昏暖光、`night_bright` 亮夜、`night_dark` 暗夜 |
| 河钓 | [config/river_env_profiles.json](../config/river_env_profiles.json) 的 `profiles` | `day_sunny` 晴天、`day_snow` 日雪、`night` 夜间 | `day_overcast` 阴天、`day_rain` 日雨、`dusk` 暖光、`twilight` 弱夜过渡 |
| 赶海 | [resource/model/beach/beach_env_profiles.json](../resource/model/beach/beach_env_profiles.json) 的 `profiles` | `day_clear` 晴天、`day_snow` 日雪 | `day_overcast` 阴天、`day_rain` 日雨、`dusk` 暖光、`night` 夜间 |

河钓共 11 桶。除表中的 7 桶外，程序还内置 `day_snow_ground`、`dusk_snow_ground`、`twilight_snow_ground`、`night_snow_ground`。它们处理积雪覆盖的河岸，不接受 JSON 覆盖。

三者都使用画面中心区域的亮度、饱和度、红蓝差、水色、暖色占比和粒子形态。桶名代表算法选择的光照配置。真实天气、游戏钟和系统时间不能直接替代分桶。夜雨、夜雪优先检查夜间或过渡判据。

## 单桶微调与旁路排查

1. 对照日志确认生效桶，保存当前文件副本。一次只修改一个可调桶中的一个字段。保留 `defaults` 或 `default`、版本和其他环境。内置锁桶忽略覆盖。海钓采用 `schema_version`，河钓和赶海采用 `version`，当前均为 2，兼容 1。
2. 例如仅更改 `profiles.day_rain.crop_confidence` 可微调河钓日雨的局部补扫。河钓 JSON 是覆盖层，缺失或非法时回到内置值。不要同时扩大补水范围或更改夜间恢复。赶海只调目标桶的 `rock_opening`、`shoal_hsv` 或 `cv_candidates`。保留黄标、地图、背包与模型阈值。
3. UTF-8 保存严格 JSON。下次启动目标任务时对比同地点、同视角、同模式日志。回滚时恢复备份或该字段旧值。海钓各字段单位详见[海钓手册](COASTAL_ENV_PROFILES.md)。
4. 若怀疑误分，将本地 `config/suite_config.json` 的 `tasks.<任务名>.env_mode` 设为 `shadow` 并在下次启动时核对。旁路保留旧路由和旧参数，记录新判定 `proposed`。排查完恢复原值。显式设置优先于环境文件，即使文件损坏也会保留任务指定的模式。

## 实机检查

- 海钓在 `debug/messages` 查看 `env`、`legacy`、`proposed`、`V`、`p24`、`p78`、`snow`、`warm`、`waterH`、`bg`、`dots`、`streaks`。首帧有足够海面可直接锁定，随后至少 4 票且持续 6 秒，间隔超过 3 秒清票。雨天观察 `ridge`、`scan_gap` 和反复停步。
- 河钓查看 `env_profile`、`legacy`、`proposed`、`day`、`night`、`seed`。普通切换需 4 票，碎片夜水转暮光需 12 票，弱夜过渡需 16 票。只在四个可调桶补水。原水域至少 2.5%，扩张半径 22 px，连通域至少 3200 px 且重叠至少 128 px。排除亮泡沫、瀑布墙和水带，新增像素还需通过 5×5 邻域检查。重点检查雨夜误分及积雪岸面。
- 赶海在 `debug/beach_live` 查看 `env_switch` 和巡逻预览，`shadow` 各次候选变化另记在 `debug/messages`。首帧后每 3 秒采样，连续 3 票才切换。预览底部记录锁定时的光学摘要。注意地图排除、黄标、暗洞、反光和空洞误判。
- 日雨时仅复核缺少 AI 支撑的 CV 鱼影或弱斑点。海钓和河钓以 720p 的 32 px 为半径，赶海以 360p 的 12 px 为半径。移步和偏航清历史。稳定雨痕仍可能通过两帧复核，需结合实际抛竿或收获记录判断。

## 离线复现

在根目录使用 Python 3.12 和 [光学测试依赖](../tests/requirements.txt)。完整便携环境可将下方的 `python` 替换为 `.\python\python.exe`。工具默认覆盖三个模块、四个时段和七类天气，生成 84 帧，固定随机种子。加上 `--details` 可逐帧查看预期桶、诊断分类及运行时粒子证据。诊断分类允许输出空值，代表当前条件缺少明确判据。

```powershell
python -B -X utf8 tools/env_sim/simulate.py
python -B -X utf8 tools/env_sim/simulate.py --module beach --weather HeavyRain --hour 18 --details
```

光照、吸收、散射、雾、积雪遮罩和湿面以解析函数及合成材质近似。保留区域辐射、场景标注、粒子、色调映射和对数增益拟合算法。工具使用套件自带的赶海交互图标，无需游戏解包、录屏或外部数据目录。生成帧只在内存中存在。测试用于检查变化方向和运行时特征提取，无法推导实机成功率、每小时产量或实际天气分布。

### 用自有测量值校准

先创建本地 `cache/` 目录。将如下格式的纯 RGB 数组存为 `cache/samples.json`。每个观察值依次为红、绿、蓝三通道的 0 到 255 数值。按时刻、天气、地表状态和区域分组后，先取中位数，再拟合公共色偏、区域增益与冷暖轴系数。建议在多个时段、相同画面区域分别取样，另留一组测量值复核。

```json
[{"hour":12,"weather":"Clear","state":"normal","materials":{"sea":[[35,156,199],[36,155,193]]}}]
```

```powershell
python -B -X utf8 tools/env_sim/simulate.py --samples cache/samples.json --details
```

可选地表状态有 `normal`、`rain_wet`、`snow_cover`。拟合区域支持 sea、river、grass、sand、shoal、rock、opening、foam。输出中的 fit 仅在当次仿真中使用，脚本不会改写三份环境文件。任务配置中的 `env_mode` 默认为 `profile`，此时沿用环境文件的模式。任务级 `shadow` 或 `active` 可临时覆盖该模式。
