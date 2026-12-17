using System.Diagnostics;
using System.Drawing;
using System.IO.Pipes;
using System.Net.Http;
using System.Runtime.InteropServices;
using System.Security.AccessControl;
using System.Security.Principal;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Win32;

namespace TideKit;

internal sealed partial class MainForm : Form
{
    private const int HotkeyToggleLockId = 0x5101;
    private const int HotkeyMinimizeId = 0x5102;
    private const int HotkeySwitchAppId = 0x5103;
    private const int HotkeyStopTaskId = 0x5104;

    private static readonly Color BgDark = Color.FromArgb(24, 27, 34);
    private static readonly Color ToolbarBg = Color.FromArgb(32, 37, 47);
    private static readonly Color BorderColor = Color.FromArgb(52, 59, 74);
    private static readonly Color AccentBlue = Color.FromArgb(56, 132, 244);
    private static readonly Color AccentGreen = Color.FromArgb(46, 160, 96);
    private static readonly Color AccentTeal = Color.FromArgb(38, 148, 164);
    private static readonly Color AccentAmber = Color.FromArgb(217, 146, 40);
    private static readonly Color AccentRed = Color.FromArgb(204, 68, 75);
    private static readonly Color BtnNeutral = Color.FromArgb(48, 55, 69);
    private static readonly Color TextPrimary = Color.FromArgb(238, 242, 248);
    private static readonly Color TextMuted = Color.FromArgb(156, 166, 184);

    private readonly AppPaths _paths;
    private readonly ChildGameProfileManager _profileManager;
    private WebDashboardServer? _webServer;
    private readonly Panel _toolbar;
    private readonly Panel _rdpContainer;
    private readonly Panel _statusBar;
    private readonly Label _statusDot;
    private readonly Label _statusLabel;
    private readonly Label _lockBanner;
    private readonly ComboBox _resCombo;
    private readonly Button _btnConnect;
    private readonly Button _btnStartTask;
    private readonly Button _btnStopTask;
    private readonly Button _btnLaunchGame;
    private readonly Button _btnToggleWindow;
    private readonly Button _btnLockInput;
    private readonly Button _btnMute;
    private readonly Button _btnPip;
    private readonly Button _btnReport;
    private readonly Button _btnMinimizeAfk;
    private readonly Button _btnLogoff;
    private readonly ContextMenuStrip _gameMenu;
    private readonly NotifyIcon _trayIcon;
    private readonly ToolTip _toolTip;
    private readonly System.Windows.Forms.Timer _pollTimer;
    private readonly System.Windows.Forms.Timer _cursorTimer;

    private AxRdpClient? _rdpClient;
    private uint? _childSessionId;
    private bool _inputLocked;
    private bool _muteAudio = true;
    private bool _pipMode;
    private bool _hiddenToTray;
    private bool _needsReconnectAfterResume;
    private bool _forceExit;
    private bool _teardownInProgress;
    private TaskCompletionSource<int>? _disconnectTcs;
    private bool _wasTaskRunningInChild;
    private bool _wasGameRunningInChild;
    private DateTime _childGameLaunchPendingUntil = DateTime.MinValue;
    private Rectangle _savedNormalBounds;
    private Icon? _appIcon;
    private DateTime _lastAfkOptimizeUtc = DateTime.MinValue;
    private ToolStripMenuItem? _qualityMenuItem;
    private ToolStripMenuItem? _qualityLowItem;
    private ToolStripMenuItem? _qualityMidItem;
    private ToolStripMenuItem? _qualityKeepItem;
    private ToolStripMenuItem? _restoreProfileMenuItem;
    private ToolStripMenuItem? _gpuPrefMenuItem;

    // One-click full-auto coastal / river fishing pipeline state
    private readonly bool _autoFishOnStartup;
    private readonly string? _trigger;
    private bool _autoFishRunning;
    private Task _startup = Task.CompletedTask;
    private string _autoFishBannerText = "";
    private CancellationTokenSource? _autoFishCts;
    private CancellationTokenSource? _hostControlPipeCts;

    // Cursor confinement + 1:1 3D raw mouse bridge state
    private RawMouseBridge? _rawBridge;
    private volatile bool _cursorQueryInFlight;
    private volatile bool _endpointQueryInFlight;
    private ChildCursorState _lastChildCursor = new(true, false, "other", false);
    private bool _boxCaptured;
    private bool _isCursorConfined;
    private bool _manualCursorReleased;
    private bool _wasAltDown;

    public MainForm(string? trigger = null)
    {
        _trigger = trigger;
        _autoFishOnStartup = trigger != null;
        _paths = SystemEnvironment.DetectPaths();
        _profileManager = new ChildGameProfileManager(_paths.RootDir);
        // Crash-safe recovery: if a previous Child Session died abruptly (e.g. power cut),
        // automatically restore the Main Desktop's Ultra graphics + dGPU preference on launch.
        _profileManager.RestoreMainDesktopProfileIfNeeded(checkChildProcesses: true);

        Text = "TideKit 桌面分身 · 星布谷地后台自动钓鱼";
        StartPosition = FormStartPosition.CenterScreen;
        // 1280x720 logical RDP area + 104px chrome (46 toolbar + 34 compact task bar + 24 statusBar)
        ClientSize = new Size(1280, 824);
        MinimumSize = new Size(480, 320);
        BackColor = BgDark;
        ForeColor = TextPrimary;
        Font = new Font("Microsoft YaHei UI", 9F, FontStyle.Regular, GraphicsUnit.Point);

        _toolTip = new ToolTip { InitialDelay = 300, ReshowDelay = 100 };
        LoadAppIcon();

        // Top toolbar
        _toolbar = new Panel
        {
            Dock = DockStyle.Top,
            Height = 46,
            BackColor = ToolbarBg,
            Padding = new Padding(8, 7, 8, 6)
        };

        var flow = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = false,
            AutoScroll = true,
            BackColor = Color.Transparent
        };

        _resCombo = new ComboBox
        {
            DropDownStyle = ComboBoxStyle.DropDownList,
            Width = 100,
            Height = 28,
            Margin = new Padding(0, 2, 4, 0),
            BackColor = BtnNeutral,
            ForeColor = TextPrimary,
            FlatStyle = FlatStyle.Flat
        };
        _resCombo.Items.AddRange(new object[]
        {
            "1920×1080",
            "2560×1440",
            "1600×900",
            "1280×720"
        });
        _resCombo.SelectedIndex = (_autoFishOnStartup && _profileManager.QualityMode != ChildGraphicsQualityMode.KeepMain) ? 3 : 0;
        _resCombo.SelectedIndexChanged += (_, _) =>
        {
            if (_rdpClient?.IsConnected == true)
            {
                var (rw, rh) = GetSelectedResolution();
                _rdpClient.UpdateSessionDisplaySize((uint)rw, (uint)rh);
                SetStatus($"已实时切换分身分辨率为 {rw}×{rh}（100% DPI 清晰模式）", AccentGreen);
                if (_childSessionId.HasValue)
                {
                    uint curSid = _childSessionId.Value;
                    _ = Task.Run(async () =>
                    {
                        await Task.Delay(700);
                        SessionAgent.TrySendCommand(curSid, $"NORMALIZE_GAME_WINDOW|{rw}|{rh}", out _, 1500);
                    });
                }
            }
        };
        _toolTip.SetToolTip(_resCombo, "桌面分身内部显示分辨率（16:9，100% DPI 清晰模式，连接后可直接实时切换）");

        _btnConnect = MakeToolbarButton("▶ 连接", AccentBlue, 76);
        _btnConnect.Click += (_, _) => ConnectOrReconnect();
        _toolTip.SetToolTip(_btnConnect, "连接或重连本地 Windows 桌面分身");

        _btnStartTask = MakeToolbarButton("启动任务", AccentGreen, 84);
        _btnStartTask.Click += (_, _) => StartTask(_task.SelectedIndex);
        _btnStopTask = MakeToolbarButton("安全停止", Color.FromArgb(194, 92, 42), 84);
        _btnStopTask.Click += (_, _) => StopTask();
        _btnLaunchGame = MakeToolbarButton("启动游戏 ▾", Color.FromArgb(72, 118, 200), 92);
        _btnLaunchGame.Enabled = false;
        _gameMenu = BuildGameMenu();
        _btnLaunchGame.Click += (_, _) => _gameMenu.Show(_btnLaunchGame, new Point(0, _btnLaunchGame.Height));
        _toolTip.SetToolTip(_btnLaunchGame, "在分身内直启《星布谷地》16:9 窗口或启动米哈游启动器");

        _btnToggleWindow = MakeToolbarButton("⇄ 游戏/桌面", AccentTeal, 100);
        _btnToggleWindow.Enabled = false;
        _btnToggleWindow.Click += (_, _) => ToggleGameFocusInChild();
        _toolTip.SetToolTip(_btnToggleWindow, "一键在分身内切换前台窗口（分身桌面 ↔ 星布谷地），也可在分身内直接按 Alt+Tab 或 Ctrl+Alt+S");

        _btnLockInput = MakeToolbarButton("🔓 防误触", BtnNeutral, 82);
        _btnLockInput.Enabled = false;
        _btnLockInput.Click += (_, _) => SetInputLocked(!_inputLocked);
        _toolTip.SetToolTip(_btnLockInput, "锁定分身窗口防误触（Ctrl+Alt+L），鼠标划过分身画面不干扰挂机");

        _btnMute = MakeToolbarButton("🔇 静音", BtnNeutral, 68);
        _btnMute.Click += (_, _) => ToggleMute();
        _toolTip.SetToolTip(_btnMute, "切换分身静音（切换后点重连生效，不注销游戏）");

        _btnPip = MakeToolbarButton("📌 画中画", BtnNeutral, 74);
        _btnPip.Click += (_, _) => TogglePipMode();
        _toolTip.SetToolTip(_btnPip, "缩放到屏幕右下角置顶监视钓鱼，并自动防误触锁定");

        _btnReport = MakeToolbarButton("🌐 Web面板", AccentTeal, 90);
        _btnReport.Click += (_, _) => OpenWebDashboard();
        _toolTip.SetToolTip(_btnReport, "在浏览器打开 TideKit 网页控制台（实时渔获统计、日志查看与任务配置）");
        _btnMinimizeAfk = MakeToolbarButton("⬇ 隐藏挂机", BtnNeutral, 88);
        _btnMinimizeAfk.Click += (_, _) => HideToTrayForAfk();
        _toolTip.SetToolTip(_btnMinimizeAfk, "隐藏到系统托盘持续挂机（Ctrl+Alt+M），不占任务栏、不中断渲染与钓鱼");

        _btnLogoff = MakeToolbarButton("🛑 注销", AccentRed, 72);
        _btnLogoff.Enabled = false;
        _btnLogoff.Click += (_, _) => _ = LogoffChildSessionInteractiveAsync(exitAfter: false);
        _toolTip.SetToolTip(_btnLogoff, "安全关闭分身内游戏与任务 并断开（不卡死主桌面游戏），或按安全顺序彻底注销分身会话");

        flow.Controls.AddRange(new Control[]
        {
            _resCombo,
            _btnConnect,
            _btnStartTask,
            _btnStopTask,
            _btnLaunchGame,
            _btnToggleWindow,
            _btnLockInput,
            _btnMute,
            _btnPip,
            _btnReport,
            _btnMinimizeAfk,
            _btnLogoff
        });
        _toolbar.Controls.Add(flow);

        // Banner (shows AFK lock or 3D mouse capture state)
        _lockBanner = new Label
        {
            Dock = DockStyle.Top,
            Height = 25,
            Visible = false,
            BackColor = Color.FromArgb(30, 82, 54),
            ForeColor = Color.FromArgb(220, 252, 231),
            TextAlign = ContentAlignment.MiddleCenter,
            Text = ""
        };
        _lockBanner.Click += (_, _) =>
        {
            if (_autoFishRunning)
            {
                CancelAutoFishPipeline("正在取消一键启动流程…");
            }
        };

        // RDP container
        _rdpContainer = new Panel
        {
            Dock = DockStyle.Fill,
            BackColor = Color.FromArgb(15, 17, 22),
            Padding = new Padding(0)
        };

        var placeholder = new Label
        {
            Name = "PlaceholderLabel",
            Dock = DockStyle.Fill,
            TextAlign = ContentAlignment.MiddleCenter,
            ForeColor = TextMuted,
            Font = new Font("Microsoft YaHei UI", 11F, FontStyle.Regular, GraphicsUnit.Point),
            Text = "正在初始化 Windows 桌面分身环境（Child Session）...\n\n" +
                   "• 游戏 3D 视角时鼠标自动锁在分身画面内，不会滑出边界\n" +
                   "• 分身内直接按 Alt+Tab（或 Ctrl+Alt+S）即可在星布谷地与分身桌面间切屏\n" +
                   "• 游戏内按 Alt 呼出鼠标、切到分身桌面或按右 Ctrl 后，鼠标立即自由移出窗口点「隐藏挂机」"
        };
        _rdpContainer.Controls.Add(placeholder);

        // Bottom status bar
        _statusBar = new Panel
        {
            Dock = DockStyle.Bottom,
            Height = 24,
            BackColor = ToolbarBg,
            Padding = new Padding(10, 0, 10, 0)
        };

        _statusDot = new Label
        {
            Dock = DockStyle.Left,
            Width = 18,
            Text = "●",
            ForeColor = AccentAmber,
            TextAlign = ContentAlignment.MiddleLeft
        };
        _statusLabel = new Label
        {
            Dock = DockStyle.Fill,
            ForeColor = TextMuted,
            TextAlign = ContentAlignment.MiddleLeft,
            Text = "准备中..."
        };
        var hotkeyHint = new Label
        {
            Dock = DockStyle.Right,
            Width = 470,
            ForeColor = TextMuted,
            TextAlign = ContentAlignment.MiddleRight,
            Text = "Alt+Tab 切屏 · Alt/右Ctrl 移出 · Ctrl+Alt+K 停任务 · Ctrl+Alt+M 隐藏 · Ctrl+Alt+L 锁定"
        };
        _statusBar.Controls.Add(_statusLabel);
        _statusBar.Controls.Add(hotkeyHint);
        _statusBar.Controls.Add(_statusDot);

        Controls.Add(_rdpContainer);
        AddTaskPanel();
        Controls.Add(_lockBanner);
        Controls.Add(_toolbar);
        Controls.Add(_statusBar);

        // System tray icon (never change ShowInTaskbar at runtime; use ITaskbarList instead so RDP HWND stays intact!)
        _trayIcon = new NotifyIcon
        {
            Icon = _appIcon ?? SystemIcons.Application,
            Text = "TideKit 桌面分身",
            Visible = true,
            ContextMenuStrip = BuildTrayMenu()
        };
        _trayIcon.DoubleClick += (_, _) => RestoreFromTray();

        _pollTimer = new System.Windows.Forms.Timer { Interval = 2500 };
        _pollTimer.Tick += (_, _) => RefreshSessionStatus();

        // Fast cursor confinement & 1:1 3D raw-mouse bridge loop (30ms for zero-slip box confinement)
        _cursorTimer = new System.Windows.Forms.Timer { Interval = 30 };
        _cursorTimer.Tick += (_, _) => UpdateCursorConfinement();

        Load += MainForm_Load;
        Deactivate += (_, _) => ReleaseCursorConfinement(clearInteraction: false);
        Move += (_, _) => ReleaseCursorConfinement(clearInteraction: false);
        Resize += (_, _) =>
        {
            ReleaseCursorConfinement(clearInteraction: false);
            if (WindowState == FormWindowState.Normal && _hiddenToTray)
            {
                RestoreFromTray();
            }
        };
        FormClosing += MainForm_FormClosing;
        FormClosed += MainForm_FormClosed;
        SystemEvents.PowerModeChanged += OnSystemPowerModeChanged;
    }

    private void OnSystemPowerModeChanged(object? sender, PowerModeChangedEventArgs e)
    {
        if (e.Mode != PowerModes.Resume || IsDisposed)
            return;

        LogAutoFish("检测到系统从睡眠/休眠恢复唤醒。");
        _needsReconnectAfterResume = true;
        BeginInvoke(async () =>
        {
            await Task.Delay(1500);
            if (IsDisposed || _teardownInProgress || _autoFishRunning)
                return;
            if (!_hiddenToTray && WindowState != FormWindowState.Minimized)
            {
                if (_rdpClient is null || !_rdpClient.IsConnected)
                {
                    _needsReconnectAfterResume = false;
                    LogAutoFish("系统唤醒后主窗口可见但分身已断开，自动重连桌面分身。");
                    ConnectOrReconnect();
                }
                else
                {
                    _needsReconnectAfterResume = false;
                    _rdpClient.Invalidate(true);
                    _rdpClient.Update();
                }
            }
        });
    }

    private void LoadAppIcon()
    {
        try
        {
            var pngPath = Path.Combine(_paths.RootDir, "resource", "icon.png");
            if (File.Exists(pngPath))
            {
                using var bmp = new Bitmap(pngPath);
                using var resized = new Bitmap(bmp, new Size(64, 64));
                var hIcon = resized.GetHicon();
                _appIcon = (Icon)Icon.FromHandle(hIcon).Clone();
                NativeMethods.DestroyIcon(hIcon);
                Icon = _appIcon;
            }
        }
        catch
        {
        }
    }

    private static Button MakeToolbarButton(string text, Color bg, int width)
    {
        var btn = new Button
        {
            Text = text,
            Width = width,
            Height = 30,
            Margin = new Padding(0, 0, 5, 0),
            FlatStyle = FlatStyle.Flat,
            BackColor = bg,
            ForeColor = TextPrimary,
            Cursor = Cursors.Hand
        };
        btn.FlatAppearance.BorderSize = 1;
        btn.FlatAppearance.BorderColor = BorderColor;
        return btn;
    }

    private ContextMenuStrip BuildGameMenu()
    {
        var menu = new ContextMenuStrip();
        menu.Items.Add("一键后台钓海鱼", null, (_, _) => StartTask(0, true));
        menu.Items.Add("一键后台钓河鱼", null, (_, _) => StartTask(1, true));
        menu.Items.Add("一键后台赶海", null, (_, _) => StartTask(2, true));
        menu.Items.Add("重启分身游戏", null, async (_, _) => await ManageGameAsync(true));
        menu.Items.Add("关闭分身游戏", null, async (_, _) => await ManageGameAsync(false));
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add("直启《星布谷地》 1280×720 窗口（推荐，点对点省显卡）", null, (_, _) => LaunchPetitPlanetInChild(1280, 720));
        menu.Items.Add("直启《星布谷地》 1600×900 窗口", null, (_, _) => LaunchPetitPlanetInChild(1600, 900));
        menu.Items.Add("直启《星布谷地》 1920×1080 窗口", null, (_, _) => LaunchPetitPlanetInChild(1920, 1080));
        menu.Items.Add(new ToolStripSeparator());
        _qualityLowItem = new ToolStripMenuItem("低画质省电（推荐，退出自动还原主桌面画质）", null, (_, _) => SelectChildQualityMode(ChildGraphicsQualityMode.Low));
        _qualityMidItem = new ToolStripMenuItem("中画质（退出自动还原主桌面画质）", null, (_, _) => SelectChildQualityMode(ChildGraphicsQualityMode.Middle));
        _qualityKeepItem = new ToolStripMenuItem("跟随主桌面画质（不切换）", null, (_, _) => SelectChildQualityMode(ChildGraphicsQualityMode.KeepMain));
        _restoreProfileMenuItem = new ToolStripMenuItem("↩ 立即还原主桌面原画质与显卡配置", null, (_, _) => ManualRestoreMainDesktopProfile());
        _qualityMenuItem = new ToolStripMenuItem(FormatQualityMenuLabel());
        _qualityMenuItem.DropDownItems.Add(_qualityLowItem);
        _qualityMenuItem.DropDownItems.Add(_qualityMidItem);
        _qualityMenuItem.DropDownItems.Add(_qualityKeepItem);
        _qualityMenuItem.DropDownItems.Add(new ToolStripSeparator());
        _qualityMenuItem.DropDownItems.Add(_restoreProfileMenuItem);
        menu.Items.Add(_qualityMenuItem);

        _gpuPrefMenuItem = new ToolStripMenuItem(FormatGpuPrefMenuLabel(), null, (_, _) => ToggleAutoGpuIsolation());
        menu.Items.Add(_gpuPrefMenuItem);
        RefreshProfileMenuLabels();
        menu.Items.Add("🧹 立即整理分身代理内存", null, (_, _) => TriggerManualChildOptimize());
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add("启动米哈游启动器（仅游戏需要热更新时使用）", null, (_, _) => LaunchLauncherInChild());
        menu.Items.Add("将分身内《星布谷地》切到前台", null, (_, _) => FocusSpecificInChild("FOCUS_GAME", "星布谷地"));
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add("🌐 打开 Web 控制台（渔获统计与日志）", null, (_, _) => OpenWebDashboard());
        return menu;
    }

    private string FormatQualityMenuLabel()
    {
        var mode = _profileManager.QualityMode;
        string tag = mode switch
        {
            ChildGraphicsQualityMode.Low => "低画质省电",
            ChildGraphicsQualityMode.Middle => "中画质",
            _ => "跟随主桌面",
        };
        string suffix = _profileManager.HasActiveBackup ? " · 分身生效中" : "";
        return $"🎨 分身游戏画质（当前：{tag}{suffix}）";
    }

    private string FormatGpuPrefMenuLabel()
    {
        bool autoIso = _profileManager.AutoGpuIsolation;
        string state = autoIso ? "开启（分身核显 ↔ 主桌面独显/默认）" : "关闭（不自动切换）";
        return $"⚡ 分身自动核显 / 主桌面独显：{state}";
    }

    private void RefreshProfileMenuLabels()
    {
        if (IsDisposed) return;
        void Apply()
        {
            var mode = _profileManager.QualityMode;
            if (_qualityMenuItem is not null) _qualityMenuItem.Text = FormatQualityMenuLabel();
            if (_qualityLowItem is not null) _qualityLowItem.Checked = mode == ChildGraphicsQualityMode.Low;
            if (_qualityMidItem is not null) _qualityMidItem.Checked = mode == ChildGraphicsQualityMode.Middle;
            if (_qualityKeepItem is not null) _qualityKeepItem.Checked = mode == ChildGraphicsQualityMode.KeepMain;
            if (_restoreProfileMenuItem is not null)
                _restoreProfileMenuItem.Enabled = _profileManager.HasActiveBackup;
            if (_gpuPrefMenuItem is not null) _gpuPrefMenuItem.Text = FormatGpuPrefMenuLabel();
        }
        if (InvokeRequired) BeginInvoke(Apply);
        else Apply();
    }

    private void SelectChildQualityMode(ChildGraphicsQualityMode mode)
    {
        _profileManager.SetQualityMode(mode);
        RefreshProfileMenuLabels();
        SetStatus(
            $"已将分身游戏画质策略设为「{ChildGameProfileManager.FormatQualityModeLabel(mode)}」（下次在分身内启动《星布谷地》生效，主桌面全高画质不受影响）。",
            AccentGreen);
    }

    private void ToggleAutoGpuIsolation()
    {
        bool next = !_profileManager.AutoGpuIsolation;
        _profileManager.SetAutoGpuIsolation(next);
        if (!next)
        {
            // Ensure Main Desktop is not left pinned to iGPU if user turns off auto GPU isolation
            _profileManager.ClearGlobalIgpuPreferenceIfIdle(_paths.PetitPlanetExe);
        }
        RefreshProfileMenuLabels();
        SetStatus(
            next
                ? "已开启「分身自动核显 / 主桌面独显」联动（分身挂机用核显省电，退出分身游戏自动恢复主桌面独显/默认）。"
                : "已关闭显卡偏好自动切换（当前主桌面已恢复系统默认/独显偏好）。",
            next ? AccentGreen : AccentBlue);
    }

    private void ManualRestoreMainDesktopProfile()
    {
        var res = _profileManager.RestoreMainDesktopProfileIfNeeded(checkChildProcesses: true);
        RefreshProfileMenuLabels();
        SetStatus(res.Message, res.Applied ? AccentGreen : AccentAmber);
    }

    private int _earlyGpuRestoreInFlight;

    private void TryRestoreGpuPreferenceEarlyAsync(uint childSessionId)
    {
        if (!_profileManager.NeedsEarlyGpuRestore) return;
        if (Interlocked.CompareExchange(ref _earlyGpuRestoreInFlight, 1, 0) != 0) return;
        Task.Run(() =>
        {
            try
            {
                var res = _profileManager.RestoreGpuPreferenceEarlyIfReady(childSessionId, minProcessUptimeSeconds: 15, checkProcesses: true);
                if (res.Applied)
                {
                    LogAutoFish($"[Profile] {res.Message}");
                }
            }
            catch { }
            finally
            {
                Interlocked.Exchange(ref _earlyGpuRestoreInFlight, 0);
            }
        });
    }

    private void TryRestoreMainProfileAsync(string reason, int delayMs = 0)
    {
        if (!_profileManager.HasActiveBackup) return;
        Task.Run(async () =>
        {
            if (delayMs > 0) await Task.Delay(delayMs);
            var res = _profileManager.RestoreMainDesktopProfileIfNeeded(checkChildProcesses: true);
            if (!IsDisposed)
            {
                BeginInvoke(() =>
                {
                    RefreshProfileMenuLabels();
                    if (res.Applied && !_autoFishRunning)
                    {
                        SetStatus($"{reason}，{res.Message}", AccentGreen);
                    }
                });
            }
        });
    }

    private void TriggerManualChildOptimize()
    {
        if (!EnsureChildSessionId(out uint sid)) return;
        SetStatus("正在优化分身资源（清理重复自启进程 + 释放闲置内存）...", AccentAmber);
        Task.Run(() =>
        {
            bool ok = SessionAgent.TrySendCommand(sid, "AFK_OPTIMIZE", out var resp, 3000);
            try { NativeMethods.EmptyWorkingSet(Process.GetCurrentProcess().Handle); } catch { }
            if (!IsDisposed)
            {
                BeginInvoke(() => SetStatus(
                    ok ? $"分身节能优化完成（{resp}）" : $"分身优化提示：{resp}",
                    ok ? AccentGreen : AccentAmber));
            }
        });
    }

    private ContextMenuStrip BuildTrayMenu()
    {
        var menu = new ContextMenuStrip();
        menu.Items.Add("显示分身窗口 (Ctrl+Alt+M)", null, (_, _) => RestoreFromTray());
        menu.Items.Add("一键后台钓海鱼", null, (_, _) => StartTask(0, true));
        menu.Items.Add("一键后台钓河鱼", null, (_, _) => StartTask(1, true));
        menu.Items.Add("一键后台赶海", null, (_, _) => StartTask(2, true));
        menu.Items.Add("安全停止任务 (Ctrl+Alt+K)", null, (_, _) => StopTask());
        menu.Items.Add("切换游戏与分身桌面 (Ctrl+Alt+S)", null, (_, _) => ToggleGameFocusInChild());
        menu.Items.Add("切换防误触锁 (Ctrl+Alt+L)", null, (_, _) => SetInputLocked(!_inputLocked));
        menu.Items.Add("🌐 打开 Web 控制台（渔获统计与日志）", null, (_, _) => OpenWebDashboard());
        menu.Items.Add(new ToolStripSeparator());
        menu.Items.Add("🛑 停止任务并待机（保留虚拟屏）", null, (_, _) =>
        {
            _ = StopAppsAndStandbyInTrayAsync();
        });
        menu.Items.Add("彻底注销桌面分身并退出（建议主桌面无游戏时使用）", null, (_, _) =>
        {
            _ = LogoffChildSessionInteractiveAsync(exitAfter: true);
        });
        return menu;
    }

    private void MainForm_Load(object? sender, EventArgs e)
    {
        // Register global hotkeys
        NativeMethods.RegisterHotKey(Handle, HotkeyToggleLockId, NativeMethods.MOD_CONTROL | NativeMethods.MOD_ALT | NativeMethods.MOD_NOREPEAT, (uint)Keys.L);
        NativeMethods.RegisterHotKey(Handle, HotkeyMinimizeId, NativeMethods.MOD_CONTROL | NativeMethods.MOD_ALT | NativeMethods.MOD_NOREPEAT, (uint)Keys.M);
        NativeMethods.RegisterHotKey(Handle, HotkeySwitchAppId, NativeMethods.MOD_CONTROL | NativeMethods.MOD_ALT | NativeMethods.MOD_NOREPEAT, (uint)Keys.S);
        NativeMethods.RegisterHotKey(Handle, HotkeyStopTaskId, NativeMethods.MOD_CONTROL | NativeMethods.MOD_ALT | NativeMethods.MOD_NOREPEAT, (uint)Keys.K);

        // Initialize 1:1 Raw Input mouse bridge on main window handle
        _rawBridge = new RawMouseBridge(Handle);
        _rawBridge.RegisterRawInput();

        var envResult = SystemEnvironment.EnsureChildSessionReady();
        if (!envResult.Ready)
        {
            SetStatus($"环境未就绪：{envResult.ErrorMessage}", AccentRed);
            MessageBox.Show(
                $"桌面分身环境初始化失败：\n{envResult.ErrorMessage}\n\n请右键「以管理员身份运行」本程序。",
                "TideKit 桌面分身",
                MessageBoxButtons.OK,
                MessageBoxIcon.Error);
            return;
        }

        SetStatus(string.Join(" · ", envResult.Notes), AccentGreen);
        _pollTimer.Start();
        _cursorTimer.Start();
        StartHostControlPipeListener();
        StartWebDashboardServer();

        // Auto-connect immediately on startup
        BeginInvoke(new Action(() =>
        {
            if (_trigger != null) StartTask(TriggerIndex(_trigger), true);
            else ConnectOrReconnect();
        }));
    }

    protected override void WndProc(ref Message m)
    {
        if (m.Msg == NativeMethods.WM_INPUT)
        {
            _rawBridge?.HandleWmInput(m.LParam);
        }
        // WM_PARENTNOTIFY (0x0210): detect mouse clicks inside child AxRdpClient immediately
        if (m.Msg == 0x0210)
        {
            int childEvent = m.WParam.ToInt32() & 0xFFFF;
            if (childEvent == 0x0201 || childEvent == 0x0204) // WM_LBUTTONDOWN / WM_RBUTTONDOWN
            {
                var rdpRect = _rdpContainer.RectangleToScreen(_rdpContainer.ClientRectangle);
                if (rdpRect.Contains(Cursor.Position) && !_inputLocked && _rdpClient?.IsConnected == true)
                {
                    _manualCursorReleased = false;
                    _boxCaptured = true;
                }
            }
        }
        if (m.Msg == NativeMethods.WM_HOTKEY)
        {
            int id = m.WParam.ToInt32();
            if (id == HotkeyToggleLockId && _rdpClient?.IsConnected == true)
            {
                SetInputLocked(!_inputLocked);
            }
            else if (id == HotkeyMinimizeId)
            {
                if (WindowState == FormWindowState.Minimized || _hiddenToTray)
                    RestoreFromTray();
                else
                    HideToTrayForAfk();
            }
            else if (id == HotkeySwitchAppId && _rdpClient?.IsConnected == true)
            {
                ToggleGameFocusInChild();
            }
            else if (id == HotkeyStopTaskId && _rdpClient?.IsConnected == true)
            {
                StopTask();
            }
        }
        base.WndProc(ref m);
    }

    private void UpdateCursorConfinement()
    {
        // Always release cursor & raw bridge if disconnected, locked, minimized, or main window is not foreground
        if (_rdpClient is null || !_rdpClient.IsConnected || _inputLocked ||
            WindowState == FormWindowState.Minimized || _hiddenToTray ||
            NativeMethods.GetForegroundWindow() != Handle)
        {
            if (_isCursorConfined || _rawBridge?.IsActive == true || _boxCaptured)
                ReleaseCursorConfinement(clearInteraction: true);
            return;
        }

        // Emergency/instant manual release key (Right Ctrl)
        bool rCtrlDown = (NativeMethods.GetAsyncKeyState(NativeMethods.VK_RCONTROL) & 0x8000) != 0;
        if (rCtrlDown)
        {
            _manualCursorReleased = true;
            ReleaseCursorConfinement(clearInteraction: true);
            _btnToggleWindow.Focus(); // release keyboard focus from RDP cleanly
            return;
        }

        var rdpScreenRect = _rdpContainer.RectangleToScreen(_rdpContainer.ClientRectangle);
        if (rdpScreenRect.Width < 50 || rdpScreenRect.Height < 50)
        {
            ReleaseCursorConfinement(clearInteraction: true);
            return;
        }

        var cursorPos = Cursor.Position;
        bool pointerInRdp = rdpScreenRect.Contains(cursorPos);

        // Detect left/right click inside RDP viewport to enter box-capture mode immediately
        bool mouseBtnDown =
            (NativeMethods.GetAsyncKeyState(0x01) & 0x8000) != 0 ||
            (NativeMethods.GetAsyncKeyState(0x02) & 0x8000) != 0;
        if (pointerInRdp && mouseBtnDown)
        {
            _manualCursorReleased = false;
            _boxCaptured = true;
        }

        // Kick off lightweight async queries to SessionAgent (cursor state + UDP raw mouse endpoint)
        var sid = _childSessionId;
        if (sid.HasValue)
        {
            if (_rawBridge is not null && !_rawBridge.HasEndpoint && !_endpointQueryInFlight)
            {
                _endpointQueryInFlight = true;
                Task.Run(() =>
                {
                    try
                    {
                        if (SessionAgent.TryGetRawMouseEndpoint(sid.Value, out int port, out uint token, 200))
                            _rawBridge.SetEndpoint(port, token);
                    }
                    finally
                    {
                        _endpointQueryInFlight = false;
                    }
                });
            }

            if (!_cursorQueryInFlight)
            {
                _cursorQueryInFlight = true;
                Task.Run(() =>
                {
                    try
                    {
                        if (SessionAgent.TryQueryCursorState(sid.Value, out var st, 80))
                            _lastChildCursor = st;
                    }
                    finally
                    {
                        _cursorQueryInFlight = false;
                    }
                });
            }
        }

        // Alt key (呼出鼠标 / Alt+Tab): immediately free raw mouse bridge + ClipCursor so mouse can exit the frame.
        bool altDown = (NativeMethods.GetAsyncKeyState(NativeMethods.VK_MENU) & 0x8000) != 0 || _lastChildCursor.AltDown;
        if (altDown)
        {
            _wasAltDown = true;
            bool changed = false;
            if (_rawBridge?.IsActive == true)
            {
                _rawBridge.Disarm();
                changed = true;
            }
            if (_isCursorConfined)
            {
                NativeMethods.ReleaseCursorClip();
                _isCursorConfined = false;
                changed = true;
            }
            if (changed) UpdateBannerState();
            return;
        }

        if (_wasAltDown)
        {
            _wasAltDown = false;
            if (!pointerInRdp)
            {
                // User already moved mouse outside the Child Session box while holding Alt -> stay free outside!
                _boxCaptured = false;
                _manualCursorReleased = true;
                UpdateBannerState();
                return;
            }
        }

        if (_manualCursorReleased)
        {
            if (_isCursorConfined || _rawBridge?.IsActive == true)
                ReleaseCursorConfinement(clearInteraction: false);
            return;
        }

        // If user clicked into the Child Session box (or RDP holds focus while cursor is inside box) and NOT holding Alt:
        bool shouldCapture = _boxCaptured || (pointerInRdp && _rdpClient.ContainsFocus);
        if (!shouldCapture)
        {
            if (_isCursorConfined || _rawBridge?.IsActive == true)
                ReleaseCursorConfinement(clearInteraction: false);
            return;
        }
        _boxCaptured = true;

        var childState = _lastChildCursor;
        bool inGame3dCamera = childState.ForegroundKind == "game" && !childState.CursorShowing;

        if (inGame3dCamera && _rawBridge is not null && _rawBridge.HasEndpoint)
        {
            // Mode A: 1:1 native 3D raw mouse bridge (infinite 360° smooth turning, zero wall, cursor pinned inside frame)
            if (!_rawBridge.IsActive)
            {
                if (_rawBridge.Arm(rdpScreenRect))
                {
                    _isCursorConfined = true;
                    UpdateBannerState();
                }
            }
            else
            {
                // Re-assert clip safety boundary
                var clip = new NativeMethods.RECT
                {
                    Left = rdpScreenRect.Left + 2,
                    Top = rdpScreenRect.Top + 2,
                    Right = rdpScreenRect.Right - 2,
                    Bottom = rdpScreenRect.Bottom - 2
                };
                if (clip.Right > clip.Left + 20 && clip.Bottom > clip.Top + 20)
                    NativeMethods.ClipCursor(ref clip);
            }
        }
        else
        {
            // Mode B: Normal visible cursor inside the box (menus, bag, TideKit, desktop)
            // Disarm 3D raw bridge so absolute clicking is 1:1 accurate, while strictly confining cursor inside the box!
            bool bannerDirty = false;
            if (_rawBridge?.IsActive == true)
            {
                _rawBridge.Disarm();
                bannerDirty = true;
            }

            var clip = new NativeMethods.RECT
            {
                Left = rdpScreenRect.Left + 2,
                Top = rdpScreenRect.Top + 2,
                Right = rdpScreenRect.Right - 2,
                Bottom = rdpScreenRect.Bottom - 2
            };
            if (clip.Right > clip.Left + 20 && clip.Bottom > clip.Top + 20)
            {
                NativeMethods.ClipCursor(ref clip);
                if (!_isCursorConfined)
                {
                    _isCursorConfined = true;
                    bannerDirty = true;
                }
            }
            if (bannerDirty) UpdateBannerState();
        }
    }

    private void ReleaseCursorConfinement(bool clearInteraction)
    {
        _rawBridge?.Disarm();
        if (_isCursorConfined)
        {
            NativeMethods.ReleaseCursorClip();
            _isCursorConfined = false;
        }
        if (clearInteraction)
        {
            _boxCaptured = false;
        }
        UpdateBannerState();
    }

    private void UpdateBannerState()
    {
        if (InvokeRequired)
        {
            BeginInvoke(UpdateBannerState);
            return;
        }

        if (_autoFishRunning)
        {
            _lockBanner.BackColor = Color.FromArgb(62, 48, 128);
            _lockBanner.ForeColor = Color.FromArgb(237, 233, 254);
            _lockBanner.Cursor = Cursors.Hand;
            _lockBanner.Text = $"🚀 {_autoFishBannerText}（点击此横幅可随时取消）";
            _lockBanner.Visible = true;
        }
        else if (_inputLocked)
        {
            _lockBanner.BackColor = Color.FromArgb(30, 82, 54);
            _lockBanner.ForeColor = Color.FromArgb(220, 252, 231);
            _lockBanner.Cursor = Cursors.Default;
            _lockBanner.Text = "🔒 防误触锁定已开启：主桌面鼠标可自由划过不干扰挂机 · 按 Ctrl+Alt+L 解锁，按 Ctrl+Alt+M 隐藏到托盘";
            _lockBanner.Visible = true;
        }
        else if (_rawBridge?.IsActive == true)
        {
            _lockBanner.BackColor = Color.FromArgb(32, 66, 112);
            _lockBanner.ForeColor = Color.FromArgb(219, 234, 254);
            _lockBanner.Cursor = Cursors.Default;
            _lockBanner.Text = "🎯 原生 1:1 3D 视角直通中（无限转向不脱框）· 按住 Alt 呼出移出窗口 / 右 Ctrl 释放";
            _lockBanner.Visible = true;
        }
        else if (_isCursorConfined)
        {
            _lockBanner.BackColor = Color.FromArgb(26, 78, 88);
            _lockBanner.ForeColor = Color.FromArgb(207, 250, 254);
            _lockBanner.Cursor = Cursors.Default;
            _lockBanner.Text = "📦 框内限位操控中（不按 Alt 不会滑出分身框）· 按住 Alt 移出框外点顶栏 / 右 Ctrl 随时释放";
            _lockBanner.Visible = true;
        }
        else
        {
            _lockBanner.Cursor = Cursors.Default;
            _lockBanner.Visible = false;
        }
    }

    private (int Width, int Height) GetSelectedResolution()
    {
        return _resCombo.SelectedIndex switch
        {
            1 => (2560, 1440),
            2 => (1600, 900),
            3 => (1280, 720),
            _ => (1920, 1080)
        };
    }

    private void ConnectOrReconnect()
    {
        try
        {
            ReleaseCursorConfinement(clearInteraction: true);
            _rawBridge?.ClearEndpoint();
            SetInputLocked(false);

            if (_rdpClient is not null)
            {
                _rdpClient.DisconnectSafe();
                _rdpContainer.Controls.Remove(_rdpClient);
                _rdpClient.Dispose();
                _rdpClient = null;
            }

            _rdpContainer.Controls.Clear();

            var rdp = AxRdpClient.CreateBest();
            rdp.Connecting += () => SetStatus("正在连接本地 Windows 桌面分身（Child Session）...", AccentAmber);
            rdp.Connected += OnRdpConnected;
            rdp.LoginComplete += OnRdpLoginComplete;
            rdp.Disconnected += OnRdpDisconnected;
            rdp.FatalError += code => SetStatus($"分身遇到致命错误（代码 {code}）", AccentRed);
            rdp.LogonError += code => SetStatus($"分身登录提示（代码 {code}）", AccentAmber);

            _rdpContainer.Controls.Add(rdp);
            rdp.CreateControl();
            _rdpClient = rdp;

            var (w, h) = GetSelectedResolution();
            SetStatus($"正在建立 {w}×{h} 桌面分身（静音={(_muteAudio ? "开" : "关")} · Alt+Tab 分身切屏已开启）...", AccentAmber);
            _btnConnect.Enabled = false;

            // Register short-lived official Task Scheduler trigger so Windows
            // launches our elevated --session-agent directly inside the new Child Session.
            string selfExe = Environment.ProcessPath ?? Path.Combine(_paths.RootDir, "TideKit.exe");
            SessionAgentBootstrap.RegisterTransientTrigger(selfExe, _paths.RootDir, out _);

            rdp.ConnectChildSession(w, h, _muteAudio);
        }
        catch (Exception ex)
        {
            _btnConnect.Enabled = true;
            SetStatus($"连接失败：{ex.Message}", AccentRed);
            MessageBox.Show($"连接桌面分身失败：\n{ex.Message}", "TideKit 桌面分身", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    private void OnRdpConnected()
    {
        _childSessionId = SystemEnvironment.TryGetChildSessionId();
        var (w, h) = GetSelectedResolution();
        SetStatus($"已连接分身（Session {_childSessionId?.ToString() ?? "?"} · {w}×{h}），等待桌面就绪...", AccentGreen);
        _btnConnect.Enabled = true;
        _btnConnect.Text = "↻ 重连";
        _btnStartTask.Enabled = true;
        _btnStopTask.Enabled = true;
        _btnLaunchGame.Enabled = true;
        _btnToggleWindow.Enabled = true;
        _btnLockInput.Enabled = true;
        _btnLogoff.Enabled = true;

        // If reconnecting to an already-logged-in Child Session (e.g. after standby or exe upgrade),
        // OnRdpLoginComplete may not fire again -> proactively re-bind (or re-bootstrap) SessionAgent.
        if (_childSessionId.HasValue)
        {
            uint sid = _childSessionId.Value;
            string selfExe = Environment.ProcessPath ?? Path.Combine(_paths.RootDir, "TideKit.exe");
            Task.Run(async () =>
            {
                bool alive = SessionAgent.TrySendCommand(sid, "PING", out _, 350);
                if (!alive)
                {
                    await Task.Delay(900);
                    alive = SessionAgent.TrySendCommand(sid, "PING", out _, 350);
                }
                if (!alive)
                {
                    SystemEnvironment.TryLaunchInSessionViaExplorerToken(
                        sid, selfExe, "--session-agent", _paths.RootDir,
                        useElevatedLinkedToken: true, extraEnv: null, out _, out _);
                    for (int i = 0; i < 8; i++)
                    {
                        await Task.Delay(350);
                        if (SessionAgent.TrySendCommand(sid, "PING", out _, 300))
                        {
                            alive = true;
                            break;
                        }
                    }
                }
                if (alive && _rawBridge is not null &&
                    SessionAgent.TryGetRawMouseEndpoint(sid, out int port, out uint token, 400))
                {
                    _rawBridge.SetEndpoint(port, token);
                }
            });
        }
    }

    private void OnRdpLoginComplete()
    {
        _childSessionId = SystemEnvironment.TryGetChildSessionId();
        var (targetW, targetH) = GetSelectedResolution();
        string selfExe = Environment.ProcessPath ?? Path.Combine(_paths.RootDir, "TideKit.exe");

        // Enforce crisp native resolution @ 100% DPI after Explorer finishes desktop init
        Task.Run(async () =>
        {
            await Task.Delay(1200);
            if (!IsDisposed && _rdpClient?.IsConnected == true)
            {
                BeginInvoke(() => _rdpClient?.UpdateSessionDisplaySize((uint)targetW, (uint)targetH));
            }
            bool launchedFallback = false;
            for (int i = 0; i < 16; i++)
            {
                var sid = SystemEnvironment.TryGetChildSessionId();
                if (sid.HasValue && SessionAgent.TrySendCommand(sid.Value, "PING", out _, 300))
                {
                    if (_rawBridge is not null && SessionAgent.TryGetRawMouseEndpoint(sid.Value, out int port, out uint token, 400))
                        _rawBridge.SetEndpoint(port, token);
                    break;
                }
                if (!launchedFallback && i >= 3 && sid.HasValue && SystemEnvironment.HasAnyProcessInSession(sid.Value, "explorer"))
                {
                    launchedFallback = true;
                    SystemEnvironment.TryLaunchInSessionViaExplorerToken(
                        sid.Value, selfExe, "--session-agent", _paths.RootDir,
                        useElevatedLinkedToken: true, extraEnv: null, out _, out _);
                }
                await Task.Delay(400);
            }
            SessionAgentBootstrap.RemoveTransientTrigger();
        });
        RefreshSessionStatus();
    }

    private void OnRdpDisconnected(int reason)
    {
        _disconnectTcs?.TrySetResult(reason);
        SessionAgentBootstrap.RemoveTransientTrigger();
        ReleaseCursorConfinement(clearInteraction: true);
        _rawBridge?.ClearEndpoint();
        SetInputLocked(false);
        _btnConnect.Enabled = !_teardownInProgress;
        _btnConnect.Text = "▶ 连接";
        _btnStartTask.Enabled = false;
        _btnStopTask.Enabled = false;
        _btnLaunchGame.Enabled = false;
        _btnToggleWindow.Enabled = false;
        _btnLockInput.Enabled = false;
        _childSessionId = SystemEnvironment.TryGetChildSessionId();
        _btnLogoff.Enabled = !_teardownInProgress && _childSessionId.HasValue;

        if (!_teardownInProgress)
        {
            string desc = AxRdpClient.DescribeDisconnectReason(reason);
            SetStatus($"分身已断开：{desc}", AccentAmber);

            // If the Child Session was logged off from inside the session (reason 2) or ended unexpectedly,
            // pop up harvest report if any fish were caught during this run, and restore Main Desktop graphics.
            TryRestoreMainProfileAsync("桌面分身已断开", delayMs: 600);
        }
    }

    private void RefreshSessionStatus()
    {
        _childSessionId = SystemEnvironment.TryGetChildSessionId();
        if (_rdpClient?.IsConnected == true && _childSessionId.HasValue)
        {
            uint sid = _childSessionId.Value;
            bool taskOn = RefreshTask(sid);
            var gameProcs = SystemEnvironment.FindProcessesInSession("PetitPlanet", sid);
            bool gameOn = gameProcs.Count > 0;
            foreach (var p in gameProcs) p.Dispose();

            _wasTaskRunningInChild = taskOn;

            // Trigger B0: Once Child Session game has initialized on iGPU (>=15s uptime), restore UserGpuPreferences early
            // so switching back to Main Desktop never races against a leftover GpuPreference=1;
            if (gameOn && _profileManager.NeedsEarlyGpuRestore)
            {
                TryRestoreGpuPreferenceEarlyAsync(sid);
            }

            // Trigger B: Auto-restore Main Desktop graphics + dGPU immediately after Child Session game exits
            if (_wasGameRunningInChild && !gameOn)
            {
                TryRestoreMainProfileAsync("分身内《星布谷地》已退出", delayMs: 650);
            }
            else if (!gameOn && _profileManager.HasActiveBackup && DateTime.UtcNow > _childGameLaunchPendingUntil)
            {
                TryRestoreMainProfileAsync("分身游戏未运行");
            }
            _wasGameRunningInChild = gameOn;

            var (w, h) = GetSelectedResolution();
            bool waitingLogon = !SystemEnvironment.HasAnyProcessInSession(sid, "explorer") &&
                                SystemEnvironment.HasAnyProcessInSession(sid, "LogonUI");
            if (waitingLogon)
            {
                if (!_autoFishRunning)
                {
                    SetStatus($"Session {sid} 等待登录：请点画面「确定」输入本机开机密码", AccentAmber);
                }
                _trayIcon.Text = $"TideKit 桌面分身 (S{sid}) - 等待登录";
            }
            else if (!_autoFishRunning)
            {
                string modeText = _inputLocked ? "🔒 防误触" : (_rawBridge?.IsActive == true ? "🎯 3D直通" : (_isCursorConfined ? "📦 框内限位" : "🖱️ 自由鼠标"));
                string appText = $"任务:{(taskOn ? "运行中" : "未启动")} · 游戏:{(gameOn ? "运行中" : "未启动")}";
                string resTag = _hiddenToTray ? "AFK节能" : $"{w}×{h} @100%";
                SetStatus($"Session {sid} ({resTag}) · {modeText} · {appText}", _inputLocked ? AccentGreen : AccentBlue);
                _trayIcon.Text = $"TideKit 桌面分身 (S{sid}) - {(gameOn && taskOn ? "后台节能挂机中" : "已连接")}";
            }

            // Periodic gentle memory trim every 5 minutes while hidden in tray
            if (_hiddenToTray && (DateTime.UtcNow - _lastAfkOptimizeUtc).TotalMinutes >= 5.0)
            {
                _lastAfkOptimizeUtc = DateTime.UtcNow;
                Task.Run(() =>
                {
                    SessionAgent.TrySendCommand(sid, "AFK_TRIM_MEM", out _, 1500);
                    try { NativeMethods.EmptyWorkingSet(Process.GetCurrentProcess().Handle); } catch { }
                });
            }
        }
    }

    private void StartWebDashboardServer()
    {
        if (_webServer is not null) return;
        _webServer = new WebDashboardServer(
            _paths.RootDir,
            BuildWebRuntimeSnapshot,
            startTaskHandler: task =>
            {
                int idx = Array.IndexOf(RunnerProcess.Tasks, task);
                if (idx < 0) return (false, "未知任务");
                if (IsDisposed) return (false, "主窗体已关闭");
                BeginInvoke(() => StartTask(idx, hide: false));
                return (true, $"已触发启动「{RunnerProcess.Labels[idx]}」");
            },
            stopTaskHandler: force =>
            {
                if (IsDisposed) return (false, "主窗体已关闭");
                if (!EnsureChildSessionId(out uint sid)) return (false, "分身会话未就绪");
                BeginInvoke(() => { if (_autoFishRunning) CancelAutoFishPipeline("已从 Web 面板取消启动"); });
                if (SessionAgent.TrySendCommand(sid, force ? "FORCE_TASK" : "STOP_TASK", out var reply, 3200))
                    return (true, reply == "OK|STOPPING" ? "正在安全停止，等待统计刷盘" : "已停止任务");
                return (false, "停止失败：" + reply);
            });
        _webServer.Start();
    }

    private WebRuntimeSnapshot BuildWebRuntimeSnapshot()
    {
        uint? sid = _childSessionId ?? SystemEnvironment.TryGetChildSessionId();
        bool gameOn = sid.HasValue && SystemEnvironment.HasAnyProcessInSession(sid.Value, "PetitPlanet");
        RunnerSnapshot? snap = sid.HasValue ? RunnerProcess.Read(_paths.RootDir, sid.Value) : null;
        string taskName = snap?.TaskName ?? "";
        int idx = Array.IndexOf(RunnerProcess.Tasks, taskName);
        string taskLabel = idx >= 0 ? RunnerProcess.Labels[idx] : "";
        string state = snap?.State ?? "idle";
        int? pid = snap?.Pid;
        if (pid.HasValue && sid.HasValue && state is "starting" or "connected" or "connecting" or "running" or "stopping")
        {
            try
            {
                using var p = Process.GetProcessById(pid.Value);
                if (p.SessionId != sid.Value || p.HasExited) state = "stopped";
            }
            catch { state = "stopped"; }
        }
        string env = WebDashboardServer.ExtractEnvBucket(snap?.LastLog ?? "");
        if (string.IsNullOrEmpty(env)) env = _lastRunnerEnv;
        return new WebRuntimeSnapshot(
            HostAttached: true,
            ChildSessionId: sid,
            GameRunning: gameOn,
            RunnerPid: pid,
            TaskName: taskName,
            TaskLabel: taskLabel,
            State: state,
            Message: snap?.Message ?? "",
            LastLog: snap?.LastLog ?? "",
            EnvBucket: env);
    }

    private void OpenWebDashboard()
    {
        StartWebDashboardServer();
        if (_webServer is not null && _webServer.IsRunning)
        {
            _webServer.OpenInBrowser();
            SetStatus($"已在浏览器打开 Web 控制台：{_webServer.BaseUrl}", AccentGreen);
        }
        else
        {
            SetStatus("无法启动本地 Web 控制台端口，请检查端口占用。", AccentRed);
        }
    }

    private bool LaunchPetitPlanetInChild(int width, int height, bool interactive = true)
    {
        if (!EnsureChildSessionId(out uint sid)) return false;
        if (string.IsNullOrWhiteSpace(_paths.PetitPlanetExe) || !File.Exists(_paths.PetitPlanetExe))
        {
            if (interactive)
                MessageBox.Show("未在注册表找到 PetitPlanet.exe，请先用「启动米哈游启动器」或手动在分身桌面上启动游戏。", "未找到游戏路径", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return false;
        }

        var existing = SystemEnvironment.FindProcessesInSession("PetitPlanet", sid);
        if (existing.Count > 0)
        {
            foreach (var p in existing) p.Dispose();
            FocusSpecificInChild("FOCUS_GAME", "星布谷地");
            return true;
        }

        // Guard: never launch a second PetitPlanet.exe inside Child Session while Main Desktop is running it
        // (HoYoProtect immediately aborts duplicate cross-session instances with Error Code:(1,5,1238)).
        uint hostSid = SystemEnvironment.GetCurrentSessionId();
        var hostGames = SystemEnvironment.FindProcessesInSession("PetitPlanet", hostSid);
        if (hostGames.Count > 0)
        {
            foreach (var p in hostGames) p.Dispose();
            LogAutoFish($"[Guard] 检测到主桌面 (Session {hostSid}) 正在运行 PetitPlanet.exe，已阻止在分身中重复启动（避免 Error Code:(1,5,1238)）。");
            SetStatus("主桌面正在运行《星布谷地》，请先退出主桌面游戏再启动分身（防止双开报错 1,5,1238）。", AccentRed);
            if (interactive)
            {
                MessageBox.Show(
                    "检测到主桌面正在运行《星布谷地》！\n\n" +
                    "米哈游反作弊（HoYoProtect）禁止跨桌面双开，强行在分身中启动会触发报错 Error Code:(1,5,1238) 并导致顶号。\n\n" +
                    "请先完全退出主桌面的《星布谷地》后，再在分身中启动。",
                    "禁止双开提示（防止 Error 1,5,1238）",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Warning);
            }
            return false;
        }

        var profRes = _profileManager.PrepareForChildLaunch(sid, _paths.PetitPlanetExe);
        LogAutoFish($"[Profile] {profRes.Message} (TargetWindow={width}x{height})");
        if (profRes.Applied)
        {
            _childGameLaunchPendingUntil = DateTime.UtcNow.AddSeconds(25);
            RefreshProfileMenuLabels();
            if (!_autoFishRunning) SetStatus(profRes.Message, AccentGreen);
        }

        string args = $"-popupwindow -screen-width {width} -screen-height {height} -screen-fullscreen 0";
        string workDir = Path.GetDirectoryName(_paths.PetitPlanetExe) ?? _paths.RootDir;
        LaunchProgramInChild(sid, _paths.PetitPlanetExe, args, workDir, elevate: true, null, $"星布谷地 ({width}×{height} 无边框满屏)");
        return true;
    }

    private void LaunchLauncherInChild()
    {
        if (!EnsureChildSessionId(out uint sid)) return;
        if (string.IsNullOrWhiteSpace(_paths.LauncherExe) || !File.Exists(_paths.LauncherExe))
        {
            MessageBox.Show("未找到米哈游启动器 launcher.exe。", "未找到启动器", MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }

        uint hostSid = SystemEnvironment.GetCurrentSessionId();
        var hostGames = SystemEnvironment.FindProcessesInSession("PetitPlanet", hostSid);
        if (hostGames.Count > 0)
        {
            foreach (var p in hostGames) p.Dispose();
            MessageBox.Show(
                "检测到主桌面正在运行《星布谷地》！\n\n" +
                "请先完全退出主桌面的《星布谷地》再在分身内启动米哈游启动器/游戏（避免触发反作弊双开报错 Error Code:(1,5,1238)）。",
                "禁止双开提示（防止 Error 1,5,1238）",
                MessageBoxButtons.OK,
                MessageBoxIcon.Warning);
            return;
        }
        if (SystemEnvironment.HasAnyProcessInSession(hostSid, "HYP"))
        {
            MessageBox.Show("请先退出主桌面的米哈游启动器，然后在分身中重试。", "启动器正在运行");
            return;
        }

        var profRes = _profileManager.PrepareForChildLaunch(sid, _paths.PetitPlanetExe);
        if (profRes.Applied)
        {
            _childGameLaunchPendingUntil = DateTime.UtcNow.AddSeconds(60);
            RefreshProfileMenuLabels();
        }

        string workDir = Path.GetDirectoryName(_paths.LauncherExe) ?? _paths.RootDir;
        LaunchProgramInChild(sid, _paths.LauncherExe, "--game=hyg_cn", workDir, elevate: true, null, "米哈游启动器");
    }

    private void ToggleGameFocusInChild()
    {
        if (!EnsureChildSessionId(out uint sid)) return;
        _manualCursorReleased = true;
        ReleaseCursorConfinement(clearInteraction: true);

        if (SessionAgent.TrySendCommand(sid, "TOGGLE_FOCUS", out var resp, 1500))
        {
            string target = resp.EndsWith("|DESKTOP", StringComparison.Ordinal) ? "分身桌面" : "星布谷地";
            SetStatus($"分身内已切屏至：{target}", AccentGreen);
        }
        else
        {
            SetStatus($"切屏提示：{resp}", AccentAmber);
        }
    }

    private void FocusSpecificInChild(string cmd, string label)
    {
        if (!EnsureChildSessionId(out uint sid)) return;
        if (SessionAgent.TrySendCommand(sid, cmd, out var resp, 1500))
        {
            SetStatus($"已将分身内 {label} 切到前台", AccentGreen);
        }
        else
        {
            SetStatus($"提示：{resp}", AccentAmber);
        }
    }

    private void LaunchProgramInChild(
        uint sid,
        string exePath,
        string arguments,
        string workDir,
        bool elevate,
        Dictionary<string, string>? extraEnv,
        string label)
    {
        var reqJson = JsonSerializer.Serialize(new AgentLaunchRequest(exePath, arguments, workDir, elevate, extraEnv));
        if (SessionAgent.TrySendCommand(sid, "LAUNCH|" + reqJson, out var agentResp, 1500))
        {
            SetStatus($"已在分身 Session {sid} 启动 {label}（{agentResp}）", AccentGreen);
            return;
        }

        SetStatus($"自动启动 {label} 失败：{agentResp}", AccentAmber);
        MessageBox.Show(
            $"无法通过分身代理启动 {label}（{agentResp}）。\n\n请尝试点击「↻ 重连」，或在分身桌面上手动打开：\n{exePath}",
            "启动提示",
            MessageBoxButtons.OK,
            MessageBoxIcon.Warning);
    }

    private bool EnsureChildSessionId(out uint sid)
    {
        _childSessionId = SystemEnvironment.TryGetChildSessionId();
        if (!_childSessionId.HasValue)
        {
            sid = 0;
            MessageBox.Show("桌面分身尚未连接，请先点击「▶ 连接」。", "TideKit 桌面分身", MessageBoxButtons.OK, MessageBoxIcon.Information);
            return false;
        }
        sid = _childSessionId.Value;
        return true;
    }

    private void SetInputLocked(bool locked)
    {
        _inputLocked = locked;
        if (locked)
        {
            ReleaseCursorConfinement(clearInteraction: true);
            _btnLockInput.Focus();
        }
        if (_rdpClient is not null && !_rdpClient.IsDisposed && _rdpClient.IsHandleCreated)
        {
            NativeMethods.EnableWindow(_rdpClient.Handle, !locked);
        }

        _btnLockInput.Text = locked ? "🔒 已锁定" : "🔓 防误触";
        _btnLockInput.BackColor = locked ? AccentGreen : BtnNeutral;
        UpdateBannerState();
        RefreshSessionStatus();
    }

    private void ToggleMute()
    {
        _muteAudio = !_muteAudio;
        _btnMute.Text = _muteAudio ? "🔇 静音" : "🔊 有声";
        _btnMute.BackColor = _muteAudio ? BtnNeutral : AccentAmber;
        if (_rdpClient?.IsConnected == true)
        {
            SetStatus($"音频设置已切换为「{(_muteAudio ? "静音" : "播放声音")}」，点击「↻ 重连」即可生效（不注销游戏）。", AccentAmber);
        }
    }

    private void TogglePipMode()
    {
        if (!_pipMode)
        {
            _savedNormalBounds = Bounds;
            _pipMode = true;
            TopMost = true;
            var wa = Screen.FromControl(this).WorkingArea;
            int w = 560, h = 365;
            Bounds = new Rectangle(wa.Right - w - 16, wa.Bottom - h - 16, w, h);
            _taskPanel.Visible = _taskLog.Visible = false;
            _resCombo.Visible = false;
            _btnConnect.Visible = false;
            _btnStartTask.Visible = false;
            _btnStopTask.Visible = false;
            _btnLaunchGame.Visible = false;
            _btnToggleWindow.Visible = false;
            _btnMute.Visible = false;
            _btnLogoff.Visible = false;
            _btnPip.Text = "⬜ 还原";
            _btnPip.BackColor = AccentBlue;
            if (_rdpClient?.IsConnected == true)
                SetInputLocked(true);
        }
        else
        {
            _pipMode = false;
            TopMost = false;
            _taskPanel.Visible = _taskLog.Visible = true;
            _resCombo.Visible = true;
            _btnConnect.Visible = true;
            _btnStartTask.Visible = true;
            _btnStopTask.Visible = true;
            _btnLaunchGame.Visible = true;
            _btnToggleWindow.Visible = true;
            _btnMute.Visible = true;
            _btnLogoff.Visible = true;
            if (_savedNormalBounds.Width > 200 && _savedNormalBounds.Height > 200)
                Bounds = _savedNormalBounds;
            _btnPip.Text = "📌 画中画";
            _btnPip.BackColor = BtnNeutral;
        }
    }

    private void HideToTrayForAfk()
    {
        ReleaseCursorConfinement(clearInteraction: true);
        if (_rdpClient?.IsConnected == true && !_inputLocked)
        {
            SetInputLocked(true);
        }
        // Pause 30ms cursor timer & relax status polling while hidden to tray (low idle CPU, fast profile restore)
        _cursorTimer.Stop();
        _pollTimer.Interval = 3000;

        WindowState = FormWindowState.Minimized;
        // Remove taskbar button cleanly via ITaskbarList without destroying the RDP HWND!
        NativeMethods.SetTaskbarVisibility(Handle, false);
        _hiddenToTray = true;
        _lastAfkOptimizeUtc = DateTime.UtcNow;

        // Keep the RDP display alive while trimming only the suite itself.
        if (_rdpClient?.IsConnected == true && _childSessionId.HasValue)
        {
            uint sid = _childSessionId.Value;
            Task.Run(() =>
            {
                SessionAgent.TrySendCommand(sid, "AFK_OPTIMIZE", out _, 2500);
                try { NativeMethods.EmptyWorkingSet(Process.GetCurrentProcess().Handle); } catch { }
            });
        }
        else
        {
            try { NativeMethods.EmptyWorkingSet(Process.GetCurrentProcess().Handle); } catch { }
        }

        _trayIcon.ShowBalloonTip(
            2500,
            "TideKit 桌面分身已进入托盘节能挂机",
            "任务在分身内继续运行。双击托盘图标或按 Ctrl+Alt+M 恢复。",
            ToolTipIcon.Info);
    }

    private void RestoreFromTray()
    {
        if (_hiddenToTray)
        {
            NativeMethods.SetTaskbarVisibility(Handle, true);
            _hiddenToTray = false;
        }
        _pollTimer.Interval = 2500;
        if (!_cursorTimer.Enabled)
            _cursorTimer.Start();

        if (!Visible)
            Show();
        if (WindowState == FormWindowState.Minimized)
            WindowState = FormWindowState.Normal;

        Activate();

        if (!_teardownInProgress && !_autoFishRunning)
        {
            if (_rdpClient is null || !_rdpClient.IsConnected)
            {
                _needsReconnectAfterResume = false;
                LogAutoFish("从托盘恢复窗口时检测到分身 RDP 已断开（常见于休眠唤醒后），自动重新连接桌面分身。");
                ConnectOrReconnect();
            }
            else
            {
                if (_needsReconnectAfterResume)
                {
                    _needsReconnectAfterResume = false;
                    var (w, h) = GetSelectedResolution();
                    _rdpClient.UpdateSessionDisplaySize((uint)w, (uint)h);
                }
                _rdpClient.Invalidate(true);
                _rdpClient.Update();
                _rdpContainer.Invalidate(true);
            }
        }
    }

    private void SetToolbarBusyForTeardown(bool busy)
    {
        _btnConnect.Enabled = !busy;
        _btnStartTask.Enabled = !busy && _rdpClient?.IsConnected == true;
        _btnStopTask.Enabled = !busy && _rdpClient?.IsConnected == true;
        _btnLaunchGame.Enabled = !busy && _rdpClient?.IsConnected == true;
        _btnToggleWindow.Enabled = !busy && _rdpClient?.IsConnected == true;
        _btnLockInput.Enabled = !busy && _rdpClient?.IsConnected == true;
        _btnLogoff.Enabled = !busy && SystemEnvironment.TryGetChildSessionId().HasValue;
    }

    private async Task<bool> CloseChildAppsCleanlyAsync(uint sid)
    {
        try
        {
            if (_autoFishRunning)
            {
                CancelAutoFishPipeline("正在取消启动流程");
                await _startup;
            }
            _profileManager.RestoreGpuPreferenceOnlyImmediately();
            SetStatus($"正在停止分身（Session {sid}）内的任务并关闭游戏…", AccentAmber);
            string error = await Task.Run(() =>
            {
                if (SystemEnvironment.TryGetChildSessionId() != sid)
                    return "分身会话已改变";
                if (!SessionAgent.TrySendCommand(sid, "CLOSE_ALL_APPS", out var result, 23000))
                    return "代理未确认关闭 " + result;
                if (SystemEnvironment.HasAnyProcessInSession(sid, "PetitPlanet"))
                    return "游戏仍在运行，请检查分身";
                return "";
            });
            if (error.Length > 0)
            {
                SetStatus(error, AccentRed);
                _taskLog.Text = error;
                return false;
            }
            // Wait for the game to finish saving preferences before restoring the host.
            await Task.Delay(700);
            var restored = await Task.Run(() =>
                _profileManager.RestoreMainDesktopProfileIfNeeded(checkChildProcesses: true));
            _wasGameRunningInChild = false;
            if (restored.Applied && !IsDisposed)
            {
                RefreshProfileMenuLabels();
                SetStatus(restored.Message, AccentGreen);
            }
            return true;
        }
        catch (Exception ex)
        {
            if (!IsDisposed) SetStatus("关闭分身内应用失败 " + ex.Message, AccentRed);
            return false;
        }
    }

    private async Task WaitForRdpDisconnectAsync(uint sid, int timeoutMs)
    {
        if (_rdpClient?.IsConnected == true)
        {
            SetStatus($"正在平滑断开分身（Session {sid}）显示通道...", AccentAmber);
            var tcs = new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously);
            _disconnectTcs = tcs;
            _rdpClient.DisconnectSafe();
            await Task.WhenAny(tcs.Task, Task.Delay(timeoutMs));
            if (ReferenceEquals(_disconnectTcs, tcs))
                _disconnectTcs = null;
        }

        // Wait until Windows Terminal Services confirms the Child Session reached WTSDisconnected
        await Task.Run(() =>
        {
            var deadline = DateTime.UtcNow.AddMilliseconds(Math.Min(timeoutMs, 2500));
            while (DateTime.UtcNow < deadline)
            {
                var st = SystemEnvironment.QuerySessionConnectState(sid);
                if (st is null || st == NativeMethods.WTS_CONNECTSTATE_CLASS.WTSDisconnected)
                    break;
                Thread.Sleep(150);
            }
        });
    }

    private async Task LogoffChildSessionInteractiveAsync(bool exitAfter)
    {
        if (_teardownInProgress)
            return;

        var sid = SystemEnvironment.TryGetChildSessionId();
        if (!sid.HasValue)
        {
            SetStatus("当前没有活动中的桌面分身会话。", TextMuted);
            if (exitAfter)
            {
                _forceExit = true;
                Close();
            }
            return;
        }

        var hostGames = SystemEnvironment.FindActiveHostGames();
        string prompt;
        MessageBoxIcon icon;
        if (hostGames.Count > 0)
        {
            string gameList = string.Join("、", hostGames);
            prompt =
                $"检测到主桌面正在运行：{gameList}。\n\n" +
                "注意：Windows 11 在「断开或注销」桌面分身的瞬间会拔出虚拟显示器（RdpIdd），在系统未禁用 MPO 时容易导致主桌面游戏画面定格（能点击但画面卡死）！\n\n" +
                "请选择操作：\n" +
                "• 点「是(Y)」：停止任务并关闭分身内游戏，保留虚拟屏并最小化到托盘\n" +
                $"• 点「否(N)」：仍要彻底断开并注销 Session {sid.Value} 退出（主桌面有游戏时可能卡画面；若卡住可按 Win+Ctrl+Shift+B 刷新显卡）\n" +
                "• 点「取消」：返回";
            icon = MessageBoxIcon.Warning;
        }
        else
        {
            prompt =
                $"请选择关闭桌面分身（Session {sid.Value}）的方式：\n\n" +
                "• 点「是(Y)」：停止任务并关闭分身内游戏，保留虚拟屏并最小化到托盘\n" +
                $"• 点「否(N)」：彻底断开并注销分身会话 Session {sid.Value} 并退出（会拔出虚拟屏 RdpIdd，建议确认主桌面未开着别的游戏后再选）\n" +
                "• 点「取消」：返回";
            icon = MessageBoxIcon.Question;
        }

        var res = MessageBox.Show(prompt, "停止待机 / 彻底注销桌面分身", MessageBoxButtons.YesNoCancel, icon);
        if (res == DialogResult.Cancel)
            return;

        if (res == DialogResult.Yes)
        {
            await StopAppsAndStandbyInTrayAsync();
        }
        else
        {
            await GracefulLogoffChildSessionAsync(exitAfter);
        }
    }

    // Keep the virtual display attached while the idle session is parked.
    private async Task StopAppsAndStandbyInTrayAsync()
    {
        if (_teardownInProgress)
            return;

        var sid = SystemEnvironment.TryGetChildSessionId();
        if (!sid.HasValue)
        {
            SetStatus("当前没有活动中的桌面分身会话。", TextMuted);
            return;
        }

        _teardownInProgress = true;
        try
        {
            ReleaseCursorConfinement(clearInteraction: true);
            SetInputLocked(true);
            _cursorTimer.Stop();
            _pollTimer.Stop();
            SetToolbarBusyForTeardown(true);

            if (!await CloseChildAppsCleanlyAsync(sid.Value)) return;
            await Task.Run(() =>
            {
                SessionAgent.TrySendCommand(sid.Value, "AFK_TRIM_MEM", out _, 1500);
                try { NativeMethods.EmptyWorkingSet(Process.GetCurrentProcess().Handle); } catch { }
            });

            _wasTaskRunningInChild = false;
            SetStatus($"任务和分身内游戏已退出，保留虚拟屏待机。", AccentGreen);

            // Phase 2: Park blank idle Child Session into system tray WITHOUT disconnecting RDP!
            if (!IsDisposed)
            {
                _pollTimer.Interval = 15000;
                WindowState = FormWindowState.Minimized;
                NativeMethods.SetTaskbarVisibility(Handle, false);
                _hiddenToTray = true;
                _trayIcon.Text = $"TideKit 桌面分身 (S{sid.Value}) - 待机中（保留虚拟屏）";
                _trayIcon.ShowBalloonTip(
                    3000,
                    "任务已停止，分身待机中",
                    "分身内的游戏与任务均已关闭。虚拟屏仍保留，可右键托盘图标注销分身。",
                    ToolTipIcon.Info);
            }
        }
        finally
        {
            _teardownInProgress = false;
            if (!IsDisposed && !_forceExit)
            {
                SetToolbarBusyForTeardown(false);
                _pollTimer.Start();
                if (!_hiddenToTray) _cursorTimer.Start();
            }
        }
    }

    private async Task GracefulLogoffChildSessionAsync(bool exitAfter)
    {
        if (_teardownInProgress)
            return;

        var sid = SystemEnvironment.TryGetChildSessionId();
        if (!sid.HasValue)
        {
            SetStatus("当前没有活动中的桌面分身会话。", TextMuted);
            if (exitAfter)
            {
                _forceExit = true;
                Close();
            }
            return;
        }

        _teardownInProgress = true;
        try
        {
            ReleaseCursorConfinement(clearInteraction: true);
            SetInputLocked(true);
            _cursorTimer.Stop();
            _pollTimer.Stop();
            SetToolbarBusyForTeardown(true);

            if (!await CloseChildAppsCleanlyAsync(sid.Value)) return;

            // Phase 2: Disconnect RDP client and wait until mstscax & RDPUDD virtual display finish detaching
            _rawBridge?.ClearEndpoint();
            await WaitForRdpDisconnectAsync(sid.Value, 3500);
            await Task.Delay(600);

            // Phase 3: Tell SessionAgent to exit cleanly so its pipe & UDP socket close before logoff
            await Task.Run(() =>
            {
                SessionAgent.TrySendCommand(sid.Value, "EXIT", out _, 300);
            });
            await Task.Delay(150);

            // Phase 4: Invoke WTSLogoffSession strictly ONCE after GPU + RDP are completely idle
            SetStatus($"正在注销桌面分身 Session {sid.Value}...", AccentAmber);
            var (ok, err) = await Task.Run(() =>
            {
                bool res = NativeMethods.WTSLogoffSession(NativeMethods.WTS_CURRENT_SERVER_HANDLE, (int)sid.Value, false);
                return (res, res ? 0 : Marshal.GetLastWin32Error());
            });

            if (!ok)
            {
                SetStatus($"注销失败（代码 {err}），请检查会话状态。", AccentRed);
                return;
            }
            _childSessionId = null;
            _wasTaskRunningInChild = false;
            SetStatus($"已请求注销桌面分身 Session {sid.Value}。", AccentAmber);

            if (exitAfter && !IsDisposed)
            {
                _forceExit = true;
                Close();
            }
        }
        finally
        {
            _teardownInProgress = false;
            if (!IsDisposed && !_forceExit)
            {
                SetToolbarBusyForTeardown(false);
                _pollTimer.Start();
                _cursorTimer.Start();
            }
        }
    }

    private void MainForm_FormClosing(object? sender, FormClosingEventArgs e)
    {
        ReleaseCursorConfinement(clearInteraction: true);
        if (_forceExit || e.CloseReason == CloseReason.WindowsShutDown || e.CloseReason == CloseReason.ApplicationExitCall)
            return;

        if (_teardownInProgress)
        {
            e.Cancel = true;
            return;
        }

        if (_rdpClient?.IsConnected == true)
        {
            var result = MessageBox.Show(
                "桌面分身正在运行中，请选择操作：\n\n" +
                "• 点「是(Y)」：隐藏到系统托盘继续运行任务（推荐）\n" +
                "• 点「否(N)」：停止任务、关闭分身内的游戏并最小化到托盘（保留虚拟屏）\n" +
                "• 点「取消」：留在当前窗口\n\n" +
                "提示：如需彻底注销分身并退出程序，请在主桌面未开其他游戏时点「🛑 注销」或右键托盘选择彻底注销。",
                "关闭 TideKit 桌面分身",
                MessageBoxButtons.YesNoCancel,
                MessageBoxIcon.Question);

            if (result == DialogResult.Yes)
            {
                e.Cancel = true;
                HideToTrayForAfk();
                return;
            }
            if (result == DialogResult.Cancel)
            {
                e.Cancel = true;
                return;
            }

            e.Cancel = true;
            _ = StopAppsAndStandbyInTrayAsync();
        }
    }

    private void MainForm_FormClosed(object? sender, FormClosedEventArgs e)
    {
        SystemEvents.PowerModeChanged -= OnSystemPowerModeChanged;
        try { _autoFishCts?.Cancel(); } catch { }
        try { _hostControlPipeCts?.Cancel(); } catch { }
        ReleaseCursorConfinement(clearInteraction: true);
        _webServer?.Dispose();
        _webServer = null;
        _rawBridge?.Dispose();
        _rawBridge = null;
        _cursorTimer.Stop();
        _pollTimer.Stop();
        SessionAgentBootstrap.RemoveTransientTrigger();
        NativeMethods.UnregisterHotKey(Handle, HotkeyToggleLockId);
        NativeMethods.UnregisterHotKey(Handle, HotkeyMinimizeId);
        NativeMethods.UnregisterHotKey(Handle, HotkeySwitchAppId);
        NativeMethods.UnregisterHotKey(Handle, HotkeyStopTaskId);
        _rdpClient?.DisconnectSafe();
        try { _profileManager.RestoreMainDesktopProfileIfNeeded(checkChildProcesses: true); } catch { }
        _trayIcon.Visible = false;
        _trayIcon.Dispose();
        _toolTip.Dispose();
        _appIcon?.Dispose();
    }

    private void StartHostControlPipeListener()
    {
        _hostControlPipeCts = new CancellationTokenSource();
        var ct = _hostControlPipeCts.Token;
        _ = Task.Run(() =>
        {
            var utf8NoBom = new UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    var pipeSecurity = new PipeSecurity();
                    var currentUser = WindowsIdentity.GetCurrent().User;
                    if (currentUser is not null)
                    {
                        pipeSecurity.AddAccessRule(new PipeAccessRule(currentUser, PipeAccessRights.FullControl, AccessControlType.Allow));
                    }
                    pipeSecurity.AddAccessRule(new PipeAccessRule(
                        new SecurityIdentifier(WellKnownSidType.BuiltinAdministratorsSid, null),
                        PipeAccessRights.FullControl,
                        AccessControlType.Allow));

                    // Use explicit 4096-byte buffers + BOM-free UTF-8 + strict read-before-write
                    // so client/server can never deadlock on a 0-byte pipe when AutoFlush writes BOM.
                    using var server = NamedPipeServerStreamAcl.Create(
                        Program.HostControlPipeName,
                        PipeDirection.InOut,
                        4,
                        PipeTransmissionMode.Byte,
                        PipeOptions.Asynchronous,
                        4096,
                        4096,
                        pipeSecurity);
                    server.WaitForConnectionAsync(ct).GetAwaiter().GetResult();

                    using var ioCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                    ioCts.CancelAfter(2500);
                    using var reader = new StreamReader(server, utf8NoBom, detectEncodingFromByteOrderMarks: true, bufferSize: 1024, leaveOpen: true);
                    string? cmd = reader.ReadLineAsync(ioCts.Token).AsTask().GetAwaiter().GetResult()?.Trim();

                    using var writer = new StreamWriter(server, utf8NoBom, bufferSize: 1024, leaveOpen: true);
                    if (cmd == "PING")
                    {
                        writer.WriteLineAsync("OK|HOST|v2".AsMemory(), ioCts.Token).GetAwaiter().GetResult();
                        writer.FlushAsync(ioCts.Token).GetAwaiter().GetResult();
                    }
                    else if (cmd == "OPEN_WEB")
                    {
                        writer.WriteLineAsync("OK|OPENING".AsMemory(), ioCts.Token).GetAwaiter().GetResult();
                        writer.FlushAsync(ioCts.Token).GetAwaiter().GetResult();
                        if (!IsDisposed)
                        {
                            BeginInvoke(OpenWebDashboard);
                        }
                    }
                    else if (cmd is "AUTO_FISH" or "AUTO_RIVER_FISH" or "AUTO_BEACH")
                    {
                        LogAutoFish($"[Pipe] 收到外部一键指令：{cmd}");
                        writer.WriteLineAsync("OK|TRIGGERED".AsMemory(), ioCts.Token).GetAwaiter().GetResult();
                        writer.FlushAsync(ioCts.Token).GetAwaiter().GetResult();
                        if (!IsDisposed)
                        {
                            BeginInvoke(() => StartTask(TriggerIndex(cmd), true));
                        }
                    }
                    else
                    {
                        writer.WriteLineAsync("ERR|UNKNOWN".AsMemory(), ioCts.Token).GetAwaiter().GetResult();
                        writer.FlushAsync(ioCts.Token).GetAwaiter().GetResult();
                    }
                }
                catch (OperationCanceledException) when (ct.IsCancellationRequested)
                {
                    break;
                }
                catch
                {
                    Thread.Sleep(150);
                }
            }
        }, ct);
    }

    private void LogAutoFish(string msg)
    {
        try
        {
            string logDir = Path.Combine(_paths.RootDir, "logs");
            Directory.CreateDirectory(logDir);
            File.AppendAllText(
                Path.Combine(logDir, "autofish_pipeline.log"),
                $"[{DateTime.Now:yyyy-MM-dd HH:mm:ss}] {msg}{Environment.NewLine}",
                Encoding.UTF8);
        }
        catch { }
    }

    private void SetAutoFishStage(string bannerText)
    {
        if (InvokeRequired)
        {
            BeginInvoke(() => SetAutoFishStage(bannerText));
            return;
        }
        _autoFishBannerText = bannerText;
        SetStatus(bannerText, AccentBlue);
        UpdateBannerState();
    }

    private void CancelAutoFishPipeline(string reason)
    {
        _autoFishCts?.Cancel();
        _autoFishBannerText = "正在取消启动";
        UpdateBannerState();
        SetStatus(reason, AccentAmber);
    }

    private async Task RunAutoFishPipelineAsync(int index, bool hide, CancellationToken ct)
    {
        _autoFishRunning = true;
        uint sid = 0;
        bool entering = false, pendingStart = false;
        Guid request = Guid.NewGuid();
        var modeLabel = RunnerProcess.Labels[index];
        var task = RunnerProcess.Tasks[index];
        string cancelFile = Path.Combine(Path.GetTempPath(), $"tidekit_autoenter_cancel_{Guid.NewGuid():N}.flag");
        try
        {
            LogAutoFish($"=== 启动一键{modeLabel}流水线 (HostSession={Process.GetCurrentProcess().SessionId}, Hidden={_hiddenToTray}, WinState={WindowState}, RdpConnected={_rdpClient?.IsConnected == true}) ===");

            // CRITICAL: Never initialize mstscax AxRdpClient while MainForm is minimized (0x0 client rect causes blank/stuck RDP!).
            if (_hiddenToTray || WindowState == FormWindowState.Minimized || !Visible)
            {
                LogAutoFish("窗口处于托盘/最小化状态，先还原可见窗口再建立或校验分身 RDP 连接。");
                RestoreFromTray();
                await Task.Delay(350, ct);
            }

            // Step 1/5: Ensure Child Session is connected & SessionAgent is ready (with 1 automatic reconnect retry after Hibernate resume)
            SetAutoFishStage($"一键{modeLabel} [1/5]：正在连接桌面分身并等待分身就绪...");
            if (_rdpClient?.IsConnected != true || _needsReconnectAfterResume)
            {
                _needsReconnectAfterResume = false;
                ConnectOrReconnect();
            }

            bool agentReady = false;
            bool logonPromptDetected = false;
            bool fallbackAgentLaunched = false;
            bool retriedReconnect = false;
            DateTime? explorerSeenUtc = null;
            DateTime step1StartUtc = DateTime.UtcNow;
            string selfExe = Environment.ProcessPath ?? Path.Combine(_paths.RootDir, "TideKit.exe");
            var connectDeadline = DateTime.UtcNow.AddSeconds(45);
            while (DateTime.UtcNow < connectDeadline)
            {
                ct.ThrowIfCancellationRequested();
                var maybeSid = SystemEnvironment.TryGetChildSessionId();
                if (_rdpClient?.IsConnected == true && maybeSid.HasValue)
                {
                    sid = maybeSid.Value;
                    bool ok = await Task.Run(() => SessionAgent.TrySendCommand(sid, "PING", out _, 400), ct);
                    if (ok)
                    {
                        agentReady = true;
                        break;
                    }

                    bool hasExplorer = SystemEnvironment.HasAnyProcessInSession(sid, "explorer");
                    bool hasLogonUi = SystemEnvironment.HasAnyProcessInSession(sid, "LogonUI");
                    if (hasLogonUi && !hasExplorer)
                    {
                        if (!logonPromptDetected)
                        {
                            logonPromptDetected = true;
                            connectDeadline = DateTime.UtcNow.AddSeconds(180);
                            LogAutoFish($"分身 Session {sid} 停在 LogonUI 登录页，已将等待放宽至 180 秒。");
                            SetAutoFishStage($"一键{modeLabel} [1/5]：分身需验证开机密码（请点画面「确定」输入本机密码，登录后将自动继续启动）");
                        }
                    }
                    else if (hasExplorer)
                    {
                        if (logonPromptDetected)
                        {
                            logonPromptDetected = false;
                            connectDeadline = DateTime.UtcNow.AddSeconds(25);
                            SetAutoFishStage($"一键{modeLabel} [1/5]：分身已登录成功，正在唤醒分身内置代理...");
                        }
                        explorerSeenUtc ??= DateTime.UtcNow;
                        if (!fallbackAgentLaunched && (DateTime.UtcNow - explorerSeenUtc.Value).TotalSeconds >= 2.0)
                        {
                            fallbackAgentLaunched = true;
                            LogAutoFish($"分身 Session {sid} 已有 explorer.exe 但代理未应答，主动注入 --session-agent。");
                            await Task.Run(() => SystemEnvironment.TryLaunchInSessionViaExplorerToken(
                                sid, selfExe, "--session-agent", _paths.RootDir,
                                useElevatedLinkedToken: true, extraEnv: null, out _, out _), ct);
                        }
                    }
                }
                else if (!retriedReconnect && !logonPromptDetected && (DateTime.UtcNow - step1StartUtc).TotalSeconds >= 16.0)
                {
                    retriedReconnect = true;
                    LogAutoFish("16 秒内 RDP 仍未完成连接，自动执行一次重连。");
                    SetAutoFishStage($"一键{modeLabel} [1/5]：正在重新建立桌面分身连接...");
                    ConnectOrReconnect();
                }
                await Task.Delay(500, ct);
            }

            if (!agentReady || sid == 0)
            {
                string failMsg = logonPromptDetected
                    ? $"一键{modeLabel}中断：等待分身输入开机密码超时。"
                    : $"一键{modeLabel}中断：等待桌面分身或内置代理就绪超时。";
                LogAutoFish(failMsg);
                SetStatus(failMsg, AccentRed);
                return;
            }
            LogAutoFish($"[1/5] 分身 Session {sid} 与内置代理就绪。");

            // Give fresh Child Session Explorer a brief moment to settle
            await Task.Delay(1200, ct);
            if (!SessionAgent.TrySendCommand(sid, "TASK_STATE", out var state, 1400))
            {
                _taskLog.Text = "无法查询分身代理任务状态，请重试";
                return;
            }
            if (state != "OK|IDLE")
            {
                LogAutoFish($"[Switch] 检测到已有任务在运行（{state}），先安全停止旧任务并等待统计刷盘。");
                SetAutoFishStage($"一键{modeLabel} [1/5]：正在安全停止上一个任务...");
                await Task.Run(() => SessionAgent.TrySendCommand(sid, "STOP_TASK", out _, 3200), ct);
                var stopDeadline = DateTime.UtcNow.AddSeconds(12);
                bool becameIdle = false;
                while (DateTime.UtcNow < stopDeadline)
                {
                    ct.ThrowIfCancellationRequested();
                    if (await Task.Run(() => SessionAgent.TrySendCommand(sid, "TASK_STATE", out var curState, 1200) && curState == "OK|IDLE", ct))
                    {
                        becameIdle = true;
                        break;
                    }
                    await Task.Delay(400, ct);
                }
                if (!becameIdle)
                {
                    LogAutoFish("[Switch] 等待上一个任务安全停止超时，已取消切换。");
                    _taskLog.Text = "上一个任务尚未停止，请点安全停止或强停后再切换";
                    SetStatus($"一键{modeLabel}暂停：上一个任务未能在 12 秒内停止。", AccentAmber);
                    return;
                }
            }
            bool gameRunningNow = SystemEnvironment.HasAnyProcessInSession(sid, "PetitPlanet");
            uint hostSid = SystemEnvironment.GetCurrentSessionId();
            if (!gameRunningNow && SystemEnvironment.HasAnyProcessInSession(hostSid, "PetitPlanet"))
            {
                string dupMsg = $"一键{modeLabel}已拦截：检测到主桌面正在运行《星布谷地》，请先退出主桌面游戏后再启动（防止触发反作弊双开报错 1,5,1238）。";
                LogAutoFish(dupMsg);
                SetStatus(dupMsg, AccentRed);
                _trayIcon.ShowBalloonTip(
                    5000,
                    "请先退出主桌面《星布谷地》",
                    "检测到主桌面正在运行游戏，为避免触发双开报错 Error Code:(1,5,1238) 已自动取消本次分身启动。",
                    ToolTipIcon.Warning);
                MessageBox.Show(
                    "检测到主桌面正在运行《星布谷地》！\n\n" +
                    "米哈游反作弊（HoYoProtect）禁止跨桌面双开，强行在分身中启动会触发报错 Error Code:(1,5,1238) 并导致账号顶号。\n\n" +
                    $"请先完全退出主桌面的《星布谷地》，再重新双击「一键后台{modeLabel}.bat」。",
                    $"一键后台{modeLabel} · 检测到主桌面游戏",
                    MessageBoxButtons.OK,
                    MessageBoxIcon.Warning);
                return;
            }
            SetAutoFishStage($"一键{modeLabel} [2/5] 正在检查分身分辨率与游戏窗口");
            int targetW = 1280, targetH = 720;
            if (_profileManager.QualityMode != ChildGraphicsQualityMode.KeepMain)
            {
                // Always enforce 1280x720 virtual display in Low/Middle power-saving mode,
                // even when re-attaching to an already-running game window.
                if (_resCombo.SelectedIndex != 3)
                    _resCombo.SelectedIndex = 3;
                if (_rdpClient?.IsConnected == true)
                {
                    _rdpClient.UpdateSessionDisplaySize(1280, 720);
                    LogAutoFish("[Display] 已确保分身显示分辨率为 1280×720（点对点无边框满屏，省显卡）。");
                    await Task.Delay(1200, ct);
                }
            }
            else
            {
                (targetW, targetH) = GetSelectedResolution();
            }
            if (!gameRunningNow)
            {
                if (string.IsNullOrWhiteSpace(_paths.PetitPlanetExe) || !File.Exists(_paths.PetitPlanetExe))
                {
                    SetStatus($"一键{modeLabel}中断：未在注册表找到 PetitPlanet.exe 路径。", AccentRed);
                    return;
                }
                if (!LaunchPetitPlanetInChild(targetW, targetH, interactive: false))
                {
                    return;
                }
            }
            bool gameWinReady = false;
            var launchDeadline = DateTime.UtcNow.AddSeconds(40);
            while (DateTime.UtcNow < launchDeadline)
            {
                ct.ThrowIfCancellationRequested();
                if (!gameWinReady)
                {
                    gameWinReady = await Task.Run(() =>
                        SessionAgent.TryQueryGameWindowSize(sid, out int gw, out int gh, 450) && gw >= 640 && gh >= 360, ct);
                }
                if (gameWinReady) break;
                SetAutoFishStage($"一键{modeLabel} [2/5] 等待分身游戏就绪");
                await Task.Delay(700, ct);
            }

            if (!gameWinReady)
            {
                SetStatus($"一键{modeLabel}中断：等待《星布谷地》游戏窗口启动超时，请检查分身画面。", AccentAmber);
                return;
            }
            await Task.Run(() => SessionAgent.TrySendCommand(sid, "FOCUS_GAME", out _, 1200), ct);
            string normResp = "";
            if (await Task.Run(() => SessionAgent.TrySendCommand(sid, $"NORMALIZE_GAME_WINDOW|{targetW}|{targetH}", out normResp, 2000), ct))
            {
                LogAutoFish($"[Display] 游戏窗口满屏规范化（目标 {targetW}×{targetH}）：{normResp}");
                await Task.Delay(500, ct);
            }
            if (!(bool)ReadOptions()["start_game"]!)
            {
                LogAutoFish("[3/5] 启动分身内自动进游戏助手（支持每日小结剧情、月卡/季卡领取与赛季引导，超时 210s）。");
                SetAutoFishStage($"一键{modeLabel} [3/5]：正在等待《星布谷地》标题界面并自动进入游戏...");
                entering = true;
                bool startedHelper = await Task.Run(() =>
                    SessionAgent.TrySendCommand(sid, $"AUTO_ENTER_START|210|{cancelFile}", out _, 2500), ct);

                if (!startedHelper)
                {
                    LogAutoFish("[3/5] 失败：无法启动分身内自动进游戏助手。");
                    SetStatus($"一键{modeLabel}中断：无法启动分身内自动进游戏助手。", AccentRed);
                    return;
                }

                string enterResult = "RESULT|TIMEOUT";
                var enterDeadline = DateTime.UtcNow.AddSeconds(225);
                while (DateTime.UtcNow < enterDeadline)
                {
                    ct.ThrowIfCancellationRequested();
                    string statusResp = "";
                    bool qOk = await Task.Run(() => SessionAgent.TrySendCommand(sid, "AUTO_ENTER_STATUS", out statusResp, 600), ct);
                    if (qOk)
                    {
                        // Format: OK|RUNNING|PROGRESS|...  or  OK|DONE|RESULT|ENTERED_GAME|clicks=2
                        if (statusResp.StartsWith("OK|DONE|", StringComparison.Ordinal))
                        {
                            entering = false;
                            enterResult = statusResp["OK|DONE|".Length..];
                            break;
                        }
                        if (statusResp.Contains("STAGE=DAILY_STORY", StringComparison.Ordinal))
                            SetAutoFishStage($"一键{modeLabel} [3/5]：检测到每日小结/过场剧情，正在自动快进跳过...");
                        else if (statusResp.Contains("STAGE=CLAIM_PASS", StringComparison.Ordinal))
                            SetAutoFishStage($"一键{modeLabel} [3/5]：检测到月卡/季卡/每日福利界面，正在自动领取并继续...");
                        else if (statusResp.Contains("STAGE=TUTORIAL_GUIDE", StringComparison.Ordinal))
                            SetAutoFishStage($"一键{modeLabel} [3/5]：检测到新赛季/功能引导遮罩，正在自动解除...");
                        else if (statusResp.Contains("STAGE=UPDATE_DIALOG", StringComparison.Ordinal))
                            SetAutoFishStage($"一键{modeLabel} [3/5]：检测到资源更新/确认弹窗，正在自动处理...");
                        else if (statusResp.Contains("STAGE=NEED_LOGIN", StringComparison.Ordinal))
                            SetAutoFishStage($"一键{modeLabel} [3/5]：检测到账号扫码/密码登录弹窗，请手动登录，登录后将自动继续...");
                        else if (statusResp.Contains("CLICK=1", StringComparison.Ordinal))
                            SetAutoFishStage($"一键{modeLabel} [3/5]：已自动点击第 1 次（开始游戏），等待「进入游戏」...");
                        else if (statusResp.Contains("CLICK=2", StringComparison.Ordinal))
                            SetAutoFishStage($"一键{modeLabel} [3/5]：已自动点击第 2 次（进入游戏），正在等待加载/处理每日弹窗...");
                        else if (statusResp.Contains("CLICK=", StringComparison.Ordinal))
                            SetAutoFishStage($"一键{modeLabel} [3/5]：正在等待进入游戏世界（自动处理每日小结与领奖弹窗）...");
                    }
                    await Task.Delay(650, ct);
                }

                LogAutoFish($"[3/5] 自动进游戏结果：{enterResult}");
                if (!enterResult.Contains("ENTERED_GAME", StringComparison.Ordinal) &&
                    !enterResult.Contains("ALREADY_IN_GAME", StringComparison.Ordinal))
                {
                    SetStatus($"一键{modeLabel}暂停：未能自动进入游戏主页（{enterResult}，如需扫码登录或热更新请手动操作）。", AccentAmber);
                    return;
                }
            }

            ct.ThrowIfCancellationRequested();
            SetAutoFishStage($"一键{modeLabel} [4/5] 正在启动独立任务");
            string reply = "";
            pendingStart = true;
            if (!await Task.Run(() => SessionAgent.TrySendCommand(sid, $"START_TASK|{task}|{request:N}", out reply, 4000), ct)
                || !int.TryParse(reply.Split('|').Last(), out int pid))
                throw new InvalidOperationException(reply);
            var deadline = DateTime.UtcNow.AddSeconds(35);
            while (true)
            {
                ct.ThrowIfCancellationRequested();
                var info = RunnerProcess.Read(_paths.RootDir, sid);
                if (info?.Pid == pid)
                {
                    if (info.State == "failed") throw new InvalidOperationException(info.Message);
                    if (info.State == "running") break;
                    if (info.State is "completed" or "stopped")
                    {
                        pendingStart = false;
                        return;
                    }
                }
                if (DateTime.UtcNow >= deadline) throw new TimeoutException("任务状态超时，请检查日志");
                await Task.Delay(300, ct);
            }
            pendingStart = false;
            SetAutoFishStage($"一键{modeLabel} [5/5] 任务已启动");
            if (hide) HideToTrayForAfk();
            SetStatus($"{modeLabel} 已启动", AccentGreen);
        }
        catch (OperationCanceledException) when (ct.IsCancellationRequested)
        {
            if (!IsDisposed) SetStatus("已取消启动流程", AccentAmber);
        }
        catch (Exception ex)
        {
            if (!IsDisposed) SetStatus($"一键{modeLabel}异常：{ex.Message}", AccentRed);
        }
        finally
        {
            if (entering)
            {
                try { File.WriteAllText(cancelFile, "1"); } catch { }
                await Task.Run(() => SessionAgent.TrySendCommand(sid, "AUTO_ENTER_CANCEL", out _, 2500));
            }
            if (pendingStart && !await Task.Run(() =>
                SessionAgent.TrySendCommand(sid, $"CANCEL_START|{request:N}", out _, 4000)))
            {
                if (!IsDisposed) SetStatus("未能确认本次任务停止，请检查分身状态", AccentRed);
            }
            _autoFishRunning = false;
            _autoFishBannerText = "";
            try { if (File.Exists(cancelFile)) File.Delete(cancelFile); } catch { }
            if (!IsDisposed)
                UpdateBannerState();
        }
    }

    private void SetStatus(string text, Color dotColor)
    {
        if (InvokeRequired)
        {
            BeginInvoke(() => SetStatus(text, dotColor));
            return;
        }
        _statusDot.ForeColor = dotColor;
        _statusLabel.Text = text;
    }
}
