#nullable disable
using StarryCoastSuite;
using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

namespace StarryCoastSuiteMorningGuard
{
    internal static class NativePower
    {
        [StructLayout(LayoutKind.Sequential)]
        public struct SYSTEM_POWER_STATUS
        {
            public byte ACLineStatus;        // 0 = Offline (Battery), 1 = Online (AC), 255 = Unknown
            public byte BatteryFlag;
            public byte BatteryLifePercent;  // 0..100, 255 = Unknown
            public byte SystemStatusFlag;
            public int BatteryLifeTime;
            public int BatteryFullLifeTime;
        }

        public const uint ES_AWAYMODE_REQUIRED = 0x00000040;
        public const uint ES_CONTINUOUS        = 0x80000000;
        public const uint ES_DISPLAY_REQUIRED  = 0x00000002;
        public const uint ES_SYSTEM_REQUIRED   = 0x00000001;

        public const uint WAIT_OBJECT_0 = 0x00000000;
        public const uint WAIT_TIMEOUT  = 0x00000102;

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool GetSystemPowerStatus(out SYSTEM_POWER_STATUS lpSystemPowerStatus);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern uint SetThreadExecutionState(uint esFlags);

        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        public static extern IntPtr CreateWaitableTimerW(IntPtr lpTimerAttributes, bool bManualReset, string lpTimerName);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool SetWaitableTimer(
            IntPtr hTimer,
            ref long pDueTime,
            int lPeriod,
            IntPtr pfnCompletionRoutine,
            IntPtr lpArgToCompletionRoutine,
            bool fResume);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool CancelWaitableTimer(IntPtr hTimer);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern uint WaitForSingleObject(IntPtr hHandle, uint dwMilliseconds);

        [DllImport("kernel32.dll", SetLastError = true)]
        public static extern bool CloseHandle(IntPtr hObject);

        [DllImport("powrprof.dll", SetLastError = true)]
        public static extern bool SetSuspendState(bool bHibernate, bool bForce, bool bWakeupEventsDisabled);

        [DllImport("user32.dll", SetLastError = true)]
        public static extern bool DestroyIcon(IntPtr hIcon);

        public const int SM_REMOTESESSION = 0x1000;

        [DllImport("user32.dll")]
        public static extern int GetSystemMetrics(int nIndex);

        [DllImport("kernel32.dll")]
        public static extern uint WTSGetActiveConsoleSessionId();

        public static bool IsRunningInChildOrRemoteSession()
        {
            try
            {
                if (GetSystemMetrics(SM_REMOTESESSION) != 0)
                    return true;
                int mySid = Process.GetCurrentProcess().SessionId;
                uint consoleSid = WTSGetActiveConsoleSessionId();
                if (mySid == 0)
                    return true;
                if (consoleSid != 0xFFFFFFFFu && consoleSid != 0 && (uint)mySid != consoleSid)
                    return true;
            }
            catch { }
            return false;
        }

        public static Mutex TryAcquireCrossSessionMutex(string baseName, out bool createdNew)
        {
            try
            {
                return new Mutex(true, "Global\\" + baseName, out createdNew);
            }
            catch (UnauthorizedAccessException)
            {
                createdNew = false;
                return null;
            }
            catch
            {
                return new Mutex(true, "Local\\" + baseName, out createdNew);
            }
        }

        public static bool IsAcConnected(out int batteryPercent)
        {
            SYSTEM_POWER_STATUS st;
            if (GetSystemPowerStatus(out st))
            {
                batteryPercent = st.BatteryLifePercent <= 100 ? (int)st.BatteryLifePercent : -1;
                return st.ACLineStatus == 1;
            }
            batteryPercent = -1;
            return false;
        }
    }

    internal static class GuardConfig
    {
        public static bool ShutdownOnBattery { get; set; }
        public const int TargetHour = 6;
        public const int TargetMinute = 30;
        public const int WaitNoAcSeconds = 300; // 5 minutes
        public const string ScheduledTaskName = "StarryCoastSuite_MorningAutoFish_0630";

        public static string BaseDir
        {
            get { return AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\', '/'); }
        }

        public static string CloneExePath => Path.Combine(BaseDir, "StarryCoastSuite.exe");
        public static string LogsDir
        {
            get
            {
                string d = Path.Combine(BaseDir, "logs");
                if (!Directory.Exists(d)) Directory.CreateDirectory(d);
                return d;
            }
        }

        public static string LogFilePath
        {
            get { return Path.Combine(LogsDir, "morning_auto_fish.log"); }
        }

        public static string LastRunMarkerPath
        {
            get { return Path.Combine(LogsDir, ".morning_auto_fish_last_run.txt"); }
        }

        public static string PauseFlagPath
        {
            get { return Path.Combine(LogsDir, ".morning_auto_fish_paused.flag"); }
        }

        public static bool IsPaused()
        {
            return File.Exists(PauseFlagPath);
        }

        public static void SetPaused(bool paused)
        {
            if (paused)
            {
                File.WriteAllText(PauseFlagPath, DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss"), Encoding.UTF8);
            }
            else if (File.Exists(PauseFlagPath))
            {
                File.Delete(PauseFlagPath);
            }
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = "schtasks.exe";
                psi.Arguments = string.Format("/Change /TN \"{0}\" {1}", ScheduledTaskName, paused ? "/DISABLE" : "/ENABLE");
                psi.UseShellExecute = false;
                psi.CreateNoWindow = true;
                Process p = Process.Start(psi);
                if (p != null) { p.WaitForExit(4000); p.Dispose(); }
            }
            catch { }
        }

        public static DateTime GetNextScheduledTime(DateTime now)
        {
            DateTime todayTarget = new DateTime(now.Year, now.Month, now.Day, TargetHour, TargetMinute, 0, now.Kind);
            if (todayTarget <= now.AddSeconds(5))
                return todayTarget.AddDays(1);
            return todayTarget;
        }

        private static readonly object _logLock = new object();

        public static void Log(string msg)
        {
            try
            {
                string line = string.Format("[{0:yyyy-MM-dd HH:mm:ss}] {1}", DateTime.Now, msg);
                lock (_logLock)
                {
                    File.AppendAllText(LogFilePath, line + Environment.NewLine, Encoding.UTF8);
                }
            }
            catch { }
        }

        public static bool WasScheduledRunExecutedRecently(int withinMinutes)
        {
            try
            {
                if (!File.Exists(LastRunMarkerPath)) return false;
                string txt = File.ReadAllText(LastRunMarkerPath, Encoding.UTF8).Trim();
                DateTime prev;
                if (DateTime.TryParse(txt, out prev))
                {
                    double diffMin = Math.Abs((DateTime.Now - prev).TotalMinutes);
                    return diffMin < withinMinutes;
                }
            }
            catch { }
            return false;
        }

        public static void MarkScheduledRunNow()
        {
            try
            {
                File.WriteAllText(LastRunMarkerPath, DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss"), Encoding.UTF8);
            }
            catch { }
        }

        public static bool IsSuiteRunning()
        {
            var sid = SystemEnvironment.TryGetChildSessionId();
            return sid.HasValue && SessionAgent.TrySendCommand(sid.Value, "TASK_STATE", out var response, 800)
                && response == "OK|ACTIVE";
        }

        public static bool HasAnyFishingProcessRunning()
        {
            var sid = SystemEnvironment.TryGetChildSessionId();
            return IsSuiteRunning() || (sid.HasValue && SystemEnvironment.HasAnyProcessInSession(sid.Value, "PetitPlanet"));
        }

        public static Icon CreateBadgeIcon(bool paused, bool acOnline)
        {
            Bitmap bmp = new Bitmap(32, 32);
            try
            {
                using (Graphics g = Graphics.FromImage(bmp))
                {
                    g.SmoothingMode = SmoothingMode.AntiAlias;
                    g.Clear(Color.Transparent);
                    Color bg = paused ? Color.FromArgb(120, 128, 142)
                                      : (acOnline ? Color.FromArgb(34, 152, 92) : Color.FromArgb(217, 136, 36));
                    using (SolidBrush b = new SolidBrush(bg))
                    {
                        g.FillEllipse(b, 2, 2, 28, 28);
                    }
                    using (Pen ring = new Pen(Color.FromArgb(235, 244, 255), 2.2f))
                    {
                        g.DrawEllipse(ring, 5, 5, 22, 22);
                    }
                    // Clock hands pointing to 06:30
                    using (Pen hand = new Pen(Color.White, 2.4f))
                    {
                        hand.StartCap = LineCap.Round;
                        hand.EndCap = LineCap.Round;
                        g.DrawLine(hand, 16, 16, 16, 23); // 6 o'clock (hour + minute)
                        g.DrawLine(hand, 16, 16, 21, 12); // slight accent
                    }
                }
                IntPtr hIcon = bmp.GetHicon();
                Icon temp = Icon.FromHandle(hIcon);
                Icon clone = (Icon)temp.Clone();
                temp.Dispose();
                NativePower.DestroyIcon(hIcon);
                return clone;
            }
            finally
            {
                bmp.Dispose();
            }
        }
    }

    internal enum CheckOutcome
    {
        AcDetected,
        TimedOutNoAc,
        UserCanceled
    }

    internal sealed class NoAcCountdownForm : Form
    {
        private readonly int _totalSeconds;
        private readonly bool _dryRun;
        private readonly bool _simulateNoAc;
        private readonly Label _titleLabel;
        private readonly Label _countdownLabel;
        private readonly Label _detailLabel;
        private readonly ProgressBar _progressBar;
        private readonly System.Windows.Forms.Timer _timer;

        private int _elapsedSeconds;
        private int _consecutiveAcSeconds;

        public CheckOutcome Outcome { get; private set; }

        public NoAcCountdownForm(int totalSeconds, bool dryRun, bool simulateNoAc)
        {
            _totalSeconds = totalSeconds;
            _dryRun = dryRun;
            _simulateNoAc = simulateNoAc;
            Outcome = CheckOutcome.UserCanceled;

            Text = dryRun ? "早起定时钓海鱼（演练模式）" : "早起定时钓海鱼 · 外接电源检测";
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            MinimizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(460, 210);
            BackColor = Color.FromArgb(26, 30, 38);
            ForeColor = Color.FromArgb(238, 242, 248);
            Font = new Font("Microsoft YaHei UI", 9.5f, FontStyle.Regular, GraphicsUnit.Point);
            TopMost = true;

            _titleLabel = new Label();
            _titleLabel.Location = new Point(20, 16);
            _titleLabel.Size = new Size(420, 26);
            _titleLabel.Font = new Font("Microsoft YaHei UI", 11.5f, FontStyle.Bold, GraphicsUnit.Point);
            _titleLabel.ForeColor = Color.FromArgb(250, 198, 92);
            _titleLabel.Text = dryRun
                ? "🧪 演练：模拟未检测到外接电源（不会真的关机）"
                : GuardConfig.ShutdownOnBattery ? "⚡ 未检测到外接电源，等待 5 分钟后自动关机" : "未检测到外接电源，等待 5 分钟后跳过本次任务";

            _countdownLabel = new Label();
            _countdownLabel.Location = new Point(20, 50);
            _countdownLabel.Size = new Size(420, 36);
            _countdownLabel.Font = new Font("Microsoft YaHei UI", 18f, FontStyle.Bold, GraphicsUnit.Point);
            _countdownLabel.ForeColor = Color.White;
            _countdownLabel.TextAlign = ContentAlignment.MiddleCenter;

            _progressBar = new ProgressBar();
            _progressBar.Location = new Point(20, 96);
            _progressBar.Size = new Size(420, 14);
            _progressBar.Minimum = 0;
            _progressBar.Maximum = Math.Max(1, totalSeconds);
            _progressBar.Value = 0;

            _detailLabel = new Label();
            _detailLabel.Location = new Point(20, 118);
            _detailLabel.Size = new Size(420, 38);
            _detailLabel.ForeColor = Color.FromArgb(172, 182, 200);
            _detailLabel.TextAlign = ContentAlignment.MiddleCenter;

            Button btnCancel = new Button();
            btnCancel.Text = "取消本次任务";
            btnCancel.Location = new Point(155, 164);
            btnCancel.Size = new Size(150, 32);
            btnCancel.FlatStyle = FlatStyle.Flat;
            btnCancel.BackColor = Color.FromArgb(56, 66, 84);
            btnCancel.ForeColor = Color.White;
            btnCancel.FlatAppearance.BorderColor = Color.FromArgb(90, 102, 124);
            btnCancel.Click += OnCancelClick;

            Controls.Add(_titleLabel);
            Controls.Add(_countdownLabel);
            Controls.Add(_progressBar);
            Controls.Add(_detailLabel);
            Controls.Add(btnCancel);

            UpdateDisplay();

            _timer = new System.Windows.Forms.Timer();
            _timer.Interval = 1000;
            _timer.Tick += OnTick;
            _timer.Start();
        }

        private void OnCancelClick(object sender, EventArgs e)
        {
            _timer.Stop();
            Outcome = CheckOutcome.UserCanceled;
            Close();
        }

        private void OnTick(object sender, EventArgs e)
        {
            int batt;
            bool ac = _simulateNoAc ? false : NativePower.IsAcConnected(out batt);
            if (_simulateNoAc)
            {
                NativePower.IsAcConnected(out batt);
            }

            if (ac)
            {
                _consecutiveAcSeconds++;
                if (_consecutiveAcSeconds >= 2)
                {
                    _timer.Stop();
                    Outcome = CheckOutcome.AcDetected;
                    Close();
                    return;
                }
            }
            else
            {
                _consecutiveAcSeconds = 0;
            }

            _elapsedSeconds++;
            if (_elapsedSeconds >= _totalSeconds)
            {
                _timer.Stop();
                Outcome = CheckOutcome.TimedOutNoAc;
                Close();
                return;
            }

            UpdateDisplay();
        }

        private void UpdateDisplay()
        {
            int rem = Math.Max(0, _totalSeconds - _elapsedSeconds);
            int mm = rem / 60;
            int ss = rem % 60;
            _countdownLabel.Text = string.Format("剩余等待 {0:00}:{1:00}", mm, ss);
            _progressBar.Value = Math.Min(_progressBar.Maximum, _elapsedSeconds);

            int batt;
            bool ac = NativePower.IsAcConnected(out batt);
            string battStr = batt >= 0 ? (batt + "%") : "未知";
            if (_simulateNoAc)
            {
                _detailLabel.Text = string.Format("当前模式：演练模拟无电源（本机真实电源：{0}，电量 {1}）\n演练结束后仅记录日志，不会关闭电脑。", ac ? "已接外接电源" : "电池", battStr);
            }
            else
            {
                _detailLabel.Text = $"当前电池电量 {battStr}，接通电源后启动任务。";
            }
        }

        protected override void OnFormClosed(FormClosedEventArgs e)
        {
            _timer.Stop();
            _timer.Dispose();
            base.OnFormClosed(e);
        }
    }

    internal static class RoutineRunner
    {
        public static int RunMorningCheck(bool isScheduled, bool force, bool dryRun, bool simulateNoAc, int overrideWaitSec)
        {
            bool createdNew;
            using (Mutex runMutex = NativePower.TryAcquireCrossSessionMutex("StarryCoastSuite_MorningAutoFish_RunMutex_v1", out createdNew))
            {
                if (runMutex == null || !createdNew)
                {
                    GuardConfig.Log("跳过触发：已有另一个早起电源检查/挂机保活实例正在运行。");
                    return 0;
                }

                if (isScheduled && !force)
                {
                    if (GuardConfig.IsPaused())
                    {
                        GuardConfig.Log("跳过 06:30 定时触发：用户已暂停定时任务。");
                        return 0;
                    }
                    DateTime now = DateTime.Now;
                    int mins = now.Hour * 60 + now.Minute;
                    if (mins < 6 * 60 + 25 || mins > 6 * 60 + 45)
                    {
                        GuardConfig.Log(string.Format("跳过非时段触发：当前时间 {0:HH:mm:ss} 不在 06:25-06:45 窗口内，日常开关机/延迟唤醒绝不误激活。", now));
                        return 0;
                    }
                    if (GuardConfig.WasScheduledRunExecutedRecently(20))
                    {
                        GuardConfig.Log("跳过重复触发：20 分钟内已执行过今日 06:30 电源检查。");
                        return 0;
                    }
                    GuardConfig.MarkScheduledRunNow();
                }

                // Immediately prevent Windows Unattended Sleep (2 min default) from putting PC back to sleep
                NativePower.SetThreadExecutionState(NativePower.ES_CONTINUOUS | NativePower.ES_SYSTEM_REQUIRED);
                try
                {
                    if (isScheduled && !dryRun)
                    {
                        // Give Resume-from-Hibernate 3s for AC power telemetry, TermService, and desktop to settle.
                        Thread.Sleep(3000);
                    }
                    int mySid = Process.GetCurrentProcess().SessionId;
                    int batt;
                    bool realAc = NativePower.IsAcConnected(out batt);
                    bool acNow = simulateNoAc ? false : realAc;
                    string battStr = batt >= 0 ? (batt + "%") : "未知";
                    GuardConfig.Log(string.Format(
                        "=== 启动早起电源检查 (Session={0}, scheduled={1}, dryRun={2}, simNoAc={3}) | 外接电源={4} | 电池电量={5} ===",
                        mySid, isScheduled, dryRun, simulateNoAc, acNow ? "已接入" : "未接入", battStr));

                    if (!acNow)
                    {
                        int waitSec = overrideWaitSec > 0 ? overrideWaitSec : GuardConfig.WaitNoAcSeconds;
                        GuardConfig.Log(string.Format("未检测到外接电源，开始等待 {0} 秒（期间每 1 秒复检外接电源）...", waitSec));

                        CheckOutcome outcome;
                        using (NoAcCountdownForm dlg = new NoAcCountdownForm(waitSec, dryRun, simulateNoAc))
                        {
                            Application.Run(dlg);
                            outcome = dlg.Outcome;
                        }

                        if (outcome == CheckOutcome.UserCanceled)
                        {
                            GuardConfig.Log("用户取消了本次倒计时，流程结束。");
                            return 0;
                        }
                        if (outcome == CheckOutcome.TimedOutNoAc)
                        {
                            int finalBatt;
                            bool realFinalAc = NativePower.IsAcConnected(out finalBatt);
                            bool finalAc = simulateNoAc ? false : realFinalAc;
                            if (!finalAc)
                            {
                                if (dryRun || !GuardConfig.ShutdownOnBattery)
                                {
                                    GuardConfig.Log(string.Format("等待 {0} 秒后仍无外接电源（电量 {1}%），已跳过任务。", waitSec, finalBatt));
                                    return 0;
                                }
                                GuardConfig.Log(string.Format("等待 {0} 秒后仍无外接电源（电量 {1}%），立即执行自动关机！", waitSec, finalBatt));
                                NativePower.SetThreadExecutionState(NativePower.ES_CONTINUOUS);
                                ProcessStartInfo sp = new ProcessStartInfo();
                                sp.FileName = "shutdown.exe";
                                sp.Arguments = "/s /f /t 5 /c \"早起自动钓海鱼：5分钟内未检测到外接电源接入，5秒后自动关机\"";
                                sp.UseShellExecute = false;
                                sp.CreateNoWindow = true;
                                Process.Start(sp);
                                return 0;
                            }
                        }
                        GuardConfig.Log("等待期间检测到外接电源已接入！取消关机，转入启动一键钓海鱼流程。");
                    }

                    // AC power is confirmed! Launch one-click auto coastal fishing
                    string cloneExe = GuardConfig.CloneExePath;
                    if (!File.Exists(cloneExe))
                    {
                        GuardConfig.Log("错误：未找到桌面分身程序：" + cloneExe);
                        return 2;
                    }

                    bool alreadyFishing = GuardConfig.IsSuiteRunning();
                    if (dryRun)
                    {
                        GuardConfig.Log(string.Format("[DRY-RUN] 外接电源已接入！目标程序存在：{0} | 当前是否已在钓鱼：{1}", cloneExe, alreadyFishing));
                        return 0;
                    }

                    if (alreadyFishing)
                    {
                        GuardConfig.Log("检测到 StarryCoastSuite 当前已在执行钓海鱼任务，无需重复启动，继续保持防休眠守护。");
                    }
                    else
                    {
                        GuardConfig.Log("外接电源确认正常！正在启动一键后台钓海鱼：" + cloneExe + " --auto-coastal-fish");
                        ProcessStartInfo psi = new ProcessStartInfo();
                        psi.FileName = cloneExe;
                        psi.Arguments = "--auto-coastal-fish";
                        psi.WorkingDirectory = GuardConfig.BaseDir;
                        psi.UseShellExecute = true;
                        Process.Start(psi);
                    }

                    // Keep system awake (preventing Windows Unattended Sleep) while fishing runs!
                    // Give clone 90 seconds to launch, then stay awake as long as any fishing process is active (max 14h).
                    GuardConfig.Log("已开启挂机防休眠锁（ES_SYSTEM_REQUIRED），防止无人值守唤醒后系统 2 分钟自动回睡。");
                    DateTime graceUntil = DateTime.UtcNow.AddSeconds(90);
                    DateTime hardMax = DateTime.UtcNow.AddHours(14);
                    while (DateTime.UtcNow < hardMax)
                    {
                        NativePower.SetThreadExecutionState(NativePower.ES_CONTINUOUS | NativePower.ES_SYSTEM_REQUIRED);
                        Thread.Sleep(15000);
                        if (DateTime.UtcNow > graceUntil && !GuardConfig.HasAnyFishingProcessRunning())
                        {
                            GuardConfig.Log("检测到分身与钓鱼进程已全部退出，自动释放防休眠锁并结束本次早起守护。");
                            break;
                        }
                    }
                    return 0;
                }
                catch (Exception ex)
                {
                    GuardConfig.Log("运行异常：" + ex.ToString());
                    return 1;
                }
                finally
                {
                    NativePower.SetThreadExecutionState(NativePower.ES_CONTINUOUS);
                }
            }
        }
    }

    internal static class ProfileCrashRecovery
    {
        public static void CheckAndLogDefault()
        {
            try
            {
                var profile = new ChildGameProfileManager(GuardConfig.BaseDir);
                profile.RestoreMainDesktopProfileIfNeeded(checkChildProcesses: true);
            }
            catch (Exception ex) { GuardConfig.Log(ex.Message); }
        }
    }

    internal sealed class GuardianTrayContext : ApplicationContext
    {
        private readonly NotifyIcon _tray;
        private readonly ToolStripMenuItem _statusItem;
        private readonly ToolStripMenuItem _pauseItem;
        private readonly System.Windows.Forms.Timer _uiTimer;
        private readonly Thread _wakeThread;
        private readonly AutoResetEvent _rearmEvent = new AutoResetEvent(false);
        private volatile bool _stopping;
        private DateTime _armedTargetLocal = DateTime.MinValue;
        private Icon _currentIcon;

        public GuardianTrayContext()
        {
            _statusItem = new ToolStripMenuItem("状态初始化中...");
            _statusItem.Enabled = false;

            ToolStripMenuItem runNowItem = new ToolStripMenuItem("🚀 立即执行电源检查并启动钓海鱼");
            runNowItem.Click += delegate { SpawnSelf("--scheduled-run --force"); };

            ToolStripMenuItem dryRunItem = new ToolStripMenuItem("🧪 安全演练：模拟无电源 8 秒倒计时（不关机）");
            dryRunItem.Click += delegate { SpawnSelf("--dry-run-battery 8"); };

            ToolStripMenuItem hibItem = new ToolStripMenuItem("🌙 立即休眠待机（尝试在 06:30 唤醒）");
            hibItem.Click += OnHibernateClick;

            _pauseItem = new ToolStripMenuItem("⏸ 暂停 06:30 定时唤醒");
            _pauseItem.Click += OnTogglePauseClick;

            ToolStripMenuItem logItem = new ToolStripMenuItem("📋 查看早起运行日志");
            logItem.Click += OnOpenLogClick;

            ToolStripMenuItem exitItem = new ToolStripMenuItem("❌ 退出托盘守护（计划任务仍保留）");
            exitItem.Click += delegate { ExitDaemon(); };

            ContextMenuStrip menu = new ContextMenuStrip();
            menu.Items.Add(_statusItem);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(runNowItem);
            menu.Items.Add(dryRunItem);
            menu.Items.Add(hibItem);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(_pauseItem);
            menu.Items.Add(logItem);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(exitItem);

            int batt;
            bool ac = NativePower.IsAcConnected(out batt);
            _currentIcon = GuardConfig.CreateBadgeIcon(GuardConfig.IsPaused(), ac);

            _tray = new NotifyIcon();
            _tray.Icon = _currentIcon;
            _tray.ContextMenuStrip = menu;
            _tray.Visible = true;
            _tray.DoubleClick += OnOpenLogClick;

            SystemEvents.PowerModeChanged += OnPowerModeChanged;
            SystemEvents.TimeChanged += OnTimeChanged;

            _wakeThread = new Thread(WakeTimerLoop);
            _wakeThread.IsBackground = true;
            _wakeThread.Start();

            _uiTimer = new System.Windows.Forms.Timer();
            _uiTimer.Interval = 15000;
            _uiTimer.Tick += delegate { RefreshStatusUi(); };
            _uiTimer.Start();

            RefreshStatusUi();
            ProfileCrashRecovery.CheckAndLogDefault();
            GuardConfig.Log(string.Format("早起定时钓海鱼托盘守护已启动（主桌面 Session {0} · 定时目标为本机时间 06:30）。",
                Process.GetCurrentProcess().SessionId));
        }

        private void WakeTimerLoop()
        {
            IntPtr hTimer = NativePower.CreateWaitableTimerW(IntPtr.Zero, true, null);
            if (hTimer == IntPtr.Zero)
            {
                GuardConfig.Log("警告：CreateWaitableTimerW 创建失败（将仅依赖 Windows 计划任务唤醒），错误码=" + Marshal.GetLastWin32Error());
                return;
            }

            try
            {
                while (!_stopping)
                {
                    if (GuardConfig.IsPaused())
                    {
                        NativePower.CancelWaitableTimer(hTimer);
                        _armedTargetLocal = DateTime.MinValue;
                        _rearmEvent.WaitOne(5000);
                        continue;
                    }

                    DateTime target = GuardConfig.GetNextScheduledTime(DateTime.Now);
                    _armedTargetLocal = target;
                    long dueUtc = target.ToFileTimeUtc();
                    bool ok = NativePower.SetWaitableTimer(hTimer, ref dueUtc, 0, IntPtr.Zero, IntPtr.Zero, true);
                    GuardConfig.Log(string.Format("已请求设置唤醒定时器：{0:yyyy-MM-dd HH:mm:ss} (fResume=true, ok={1})", target, ok));

                    while (!_stopping && !GuardConfig.IsPaused())
                    {
                        uint w = NativePower.WaitForSingleObject(hTimer, 1000);
                        if (w == NativePower.WAIT_OBJECT_0)
                        {
                            double driftMin = Math.Abs((DateTime.Now - target).TotalMinutes);
                            if (driftMin <= 15.0)
                            {
                                GuardConfig.Log("唤醒定时器触发，拉起电源检查与自动钓海鱼流程！");
                                SpawnSelf("--scheduled-run");
                                Thread.Sleep(5000);
                            }
                            else
                            {
                                GuardConfig.Log(string.Format("忽略过期唤醒定时器（原定 {0:HH:mm}，当前 {1:HH:mm}），重新布防下一次 06:30。", target, DateTime.Now));
                            }
                            break;
                        }
                        if (_rearmEvent.WaitOne(0))
                        {
                            break;
                        }
                    }
                }
            }
            catch (Exception ex)
            {
                GuardConfig.Log("唤醒线程异常：" + ex.Message);
            }
            finally
            {
                NativePower.CancelWaitableTimer(hTimer);
                NativePower.CloseHandle(hTimer);
            }
        }

        private void OnPowerModeChanged(object sender, PowerModeChangedEventArgs e)
        {
            if (e.Mode == PowerModes.Resume)
            {
                GuardConfig.Log("检测到系统从睡眠/休眠恢复唤醒，刷新电源状态。");
                ProfileCrashRecovery.CheckAndLogDefault();
                // Do not re-arm if we just woke right on top of the scheduled 06:30 target; let hTimer fire first!
                bool nearTarget = _armedTargetLocal != DateTime.MinValue &&
                                  Math.Abs((DateTime.Now - _armedTargetLocal).TotalMinutes) <= 5.0;
                if (!nearTarget)
                {
                    _rearmEvent.Set();
                }
            }
            RefreshStatusUi();
        }

        private void OnTimeChanged(object sender, EventArgs e)
        {
            _rearmEvent.Set();
            RefreshStatusUi();
        }

        private void RefreshStatusUi()
        {
            try
            {
                bool paused = GuardConfig.IsPaused();
                int batt;
                bool ac = NativePower.IsAcConnected(out batt);
                string acText = ac ? "已接外接电源" : "仅电池供电";
                string battText = batt >= 0 ? (batt + "%") : "未知";
                DateTime next = _armedTargetLocal > DateTime.Now ? _armedTargetLocal : GuardConfig.GetNextScheduledTime(DateTime.Now);
                string nextText = paused ? "已暂停" : next.ToString("MM-dd HH:mm");

                _statusItem.Text = string.Format("状态：{0} | 下次唤醒：{1} | {2} ({3})",
                    paused ? "已暂停" : "已布防", nextText, acText, battText);
                _pauseItem.Text = paused ? "▶ 恢复 06:30 定时唤醒" : "⏸ 暂停 06:30 定时唤醒";

                string tip = string.Format("早起钓海鱼守护({0})\n下次:{1} | {2} {3}",
                    paused ? "暂停" : "06:30", nextText, ac ? "AC" : "电池", battText);
                if (tip.Length > 63) tip = tip.Substring(0, 63);
                _tray.Text = tip;

                Icon newIcon = GuardConfig.CreateBadgeIcon(paused, ac);
                Icon old = _currentIcon;
                _currentIcon = newIcon;
                _tray.Icon = newIcon;
                if (old != null) old.Dispose();
            }
            catch { }
        }

        private void OnHibernateClick(object sender, EventArgs e)
        {
            DialogResult res = MessageBox.Show(
                "确认立即进入「休眠（S4 零耗电）」状态？\n\n" +
                "• 电脑将保存当前状态并完全断电，夜间不耗电\n" +
                "• 系统支持时将在 06:30 尝试唤醒，检查外接电源后启动一键后台钓海鱼（无电源超时默认跳过任务）",
                "早起定时钓海鱼守护",
                MessageBoxButtons.YesNo,
                MessageBoxIcon.Question);
            if (res == DialogResult.Yes)
            {
                GuardConfig.Log("用户从托盘触发立即休眠（S4，保持唤醒定时器开启）。");
                try
                {
                    ProcessStartInfo hp = new ProcessStartInfo();
                    hp.FileName = "shutdown.exe";
                    hp.Arguments = "/h";
                    hp.UseShellExecute = false;
                    hp.CreateNoWindow = true;
                    Process.Start(hp);
                }
                catch
                {
                    NativePower.SetSuspendState(true, false, false);
                }
            }
        }

        private void OnTogglePauseClick(object sender, EventArgs e)
        {
            bool nextPaused = !GuardConfig.IsPaused();
            GuardConfig.SetPaused(nextPaused);
            GuardConfig.Log(nextPaused ? "用户已暂停 06:30 定时自动唤醒。" : "用户已恢复 06:30 定时自动唤醒。");
            _rearmEvent.Set();
            RefreshStatusUi();
        }

        private void OnOpenLogClick(object sender, EventArgs e)
        {
            try
            {
                if (!File.Exists(GuardConfig.LogFilePath))
                    GuardConfig.Log("日志文件已初始化。");
                Process.Start("notepad.exe", "\"" + GuardConfig.LogFilePath + "\"");
            }
            catch { }
        }

        private static void SpawnSelf(string args)
        {
            try
            {
                ProcessStartInfo psi = new ProcessStartInfo();
                psi.FileName = Application.ExecutablePath;
                psi.Arguments = "--morning-guardian " + (GuardConfig.ShutdownOnBattery ? "--shutdown-on-battery " : "") + args;
                psi.WorkingDirectory = GuardConfig.BaseDir;
                psi.UseShellExecute = true;
                Process.Start(psi);
            }
            catch (Exception ex)
            {
                GuardConfig.Log("拉起子流程失败：" + ex.Message);
            }
        }

        private void ExitDaemon()
        {
            _stopping = true;
            _rearmEvent.Set();
            _uiTimer.Stop();
            _uiTimer.Dispose();
            SystemEvents.PowerModeChanged -= OnPowerModeChanged;
            SystemEvents.TimeChanged -= OnTimeChanged;
            _tray.Visible = false;
            _tray.Dispose();
            if (_currentIcon != null) _currentIcon.Dispose();
            GuardConfig.Log("早起定时钓海鱼托盘守护已退出（如已另设 Windows 计划任务，请单独管理）。");
            ExitThread();
        }
    }

    internal static class Program
    {
        [STAThread]
        internal static int Run(string[] args)
        {
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);

            bool scheduled = false;
            bool force = false;
            bool dryRunAc = false;
            bool dryRunBattery = false;
            int waitSec = 0;

            for (int i = 0; i < args.Length; i++)
            {
                string a = args[i].Trim().ToLowerInvariant();
                if (a == "--shutdown-on-battery") GuardConfig.ShutdownOnBattery = true;
                else if (a == "--scheduled-run") scheduled = true;
                else if (a == "--force") force = true;
                else if (a == "--dry-run-ac") dryRunAc = true;
                else if (a == "--dry-run-battery")
                {
                    dryRunBattery = true;
                    if (i + 1 < args.Length)
                    {
                        int parsed;
                        if (int.TryParse(args[i + 1], out parsed) && parsed > 0)
                        {
                            waitSec = parsed;
                            i++;
                        }
                    }
                }
            }

            if (dryRunAc)
            {
                return RoutineRunner.RunMorningCheck(false, true, true, false, 5);
            }
            if (dryRunBattery)
            {
                return RoutineRunner.RunMorningCheck(false, true, true, true, waitSec > 0 ? waitSec : 5);
            }

            // CRITICAL GUARD: NEVER run daemon or scheduled morning launcher inside a Child/Remote Session!
            // Windows Task Scheduler's AtLogon trigger fires on Child Session logons too; if allowed to run
            // inside Session 2/4, it would steal the 06:30 trigger and launch a blocked nested Desktop Clone.
            if (NativePower.IsRunningInChildOrRemoteSession())
            {
                GuardConfig.Log(string.Format(
                    "检测到当前位于桌面分身/远程子会话（Session {0}，控制台 Session {1}），早起守护自动退出，仅在主桌面运行。",
                    Process.GetCurrentProcess().SessionId,
                    NativePower.WTSGetActiveConsoleSessionId()));
                return 0;
            }

            if (scheduled)
            {
                return RoutineRunner.RunMorningCheck(true, force, false, false, 0);
            }

            // Default: run resident tray guardian (--daemon) strictly once on Main Desktop
            bool createdNew;
            using (Mutex daemonMutex = NativePower.TryAcquireCrossSessionMutex("StarryCoastSuite_MorningDaemon_v1", out createdNew))
            {
                if (daemonMutex == null || !createdNew)
                {
                    return 0;
                }
                Application.Run(new GuardianTrayContext());
                return 0;
            }
        }
    }
}
