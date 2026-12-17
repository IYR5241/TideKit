# 上游与第三方组件

StarryCoastSuite 的自有代码及改造部分遵循 AGPL-3.0-only，全文见 [LICENSE](LICENSE)。保留上游代码、模板和二进制各自的权利声明。发布修改版时请同时提供相应源码、构建说明和许可文件。

| 组件 | 用途与归属 | 许可文件 |
| --- | --- | --- |
| MaaPetit v0.2.4 及用户定制分支 | 任务动作、视觉识别、导航、统计、Windows 分身及环境标定基础。套件重构了入口、配置、任务控制和分发流程 | [AGPL-3.0](LICENSE) |
| MaaXYZ/MaaFramework v5.14.2 | Win32 控制器、Tasker、资源及 Python 绑定。动态库置于独立目录，可单独替换 | [LGPL-3.0](licenses/MaaFramework-LGPL-3.0.md) |
| mywen35-beep/XXB | 咬钩图标模板、鱼线变红防断线与状态切换思路，上游署名沿用原项目说明 | [GPL-3.0](licenses/Routes-GPL-3.0.txt) |
| MaaXYZ/MaaCommonAssets | PP-OCRv6 small 模型与字典，原项目记录的来源版本为 dabcd4681ac990dc4361de26416d986abd80e4aa | [MIT](licenses/MaaCommonAssets-MIT.txt) |
| PaddleOCR | OCR 模型基础 | [Apache-2.0](licenses/PaddleOCR-Apache-2.0.txt) |
| Microsoft .NET 10 / Windows Desktop | 自包含 Windows x64 桌面客户端 | [许可](licenses/dotnet-LICENSE.txt)和[第三方声明](licenses/dotnet-ThirdPartyNotices.txt) |

便携运行时包含 CPython 3.12.10、maafw 5.14.2、MaaAgentBinary 1.0.1、NumPy 1.26.4、OpenCV-Python 4.10.0.84、SciPy 1.13.1 与 StrEnum 0.4.15。随附许可保存在 python/LICENSE.txt、各包目录、.dist-info 和 maafw/MaaAgentBinary/LICENSE。MaaFramework 随附的推理、图像及控制组件沿用其原始许可。

《星布谷地》名称、识别模板所用画面、图标与地图等素材归相应权利人。海钓、河钓与赶海模型来自用户提供的本地定制版本，摘要见 scripts/assets.json。开源代码许可不授予第三方游戏素材、数据及模型额外的再分发权。公开发布前需另行核实这些素材及二进制依赖的分发授权。
