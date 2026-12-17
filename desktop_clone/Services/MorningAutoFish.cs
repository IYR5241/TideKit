#nullable disable
using TideKit;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Threading;
using System.Windows.Forms;
using Microsoft.Win32;

namespace TideKit
{
    internal sealed class MorningGuardConfigData
    {
        public string Task { get; set; } = "fishing_coastal";
        public bool Paused { get; set; } = false;
        public bool ShutdownOnBattery { get; set; } = false;
    }

    internal static class MorningGuardSettings
    {
        public const string ScheduledTaskName = "TideKit_MorningAutoFish_0630";
        public const string LogonDaemonTaskName = "TideKit_MorningGuardian_AtLogon";
        private static readonly string[] LegacyTaskNames =
        {
            "MaaPetit_MorningAutoFish_0630",
            "MaaPetit_MorningGuardian_AtLogon"
        };

        private static readonly JsonSerializerOptions JsonOpts = new(JsonSerializerOptions.Default)
        {
            WriteIndented = true,
            Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping
        };

        private static readonly Encoding Utf8NoBom = new UTF8Encoding(false);
        private static readonly object Sync = new();

        public static string GetConfigPath(string rootDir) =>
            Path.Combine(rootDir, "config", "morning_autofish.json");

        public static string NormalizeTask(string raw) => (raw ?? "").Trim().ToLowerInvariant() switch
        {
            "fishing_river" or "river" => "fishing_river",
            "beachcombing" or "beach" => "beachcombing",
            _ => "fishing_coastal"
        };

        public static string GetTaskLabel(string task) => NormalizeTask(task) switch
        {
            "fishing_river" => "河鱼渔场钓河鱼",
            "beachcombing" => "海岸自动赶海",
            _ => "海岸巡逻钓海鱼"
        };

        public static string GetTaskLaunchArg(string task) => NormalizeTask(task) switch
        {
            "fishing_river" => "--auto-river-fish",
            "beachcombing" => "--auto-beachcombing",
            _ => "--auto-coastal-fish"
        };

        public static MorningGuardConfigData Load(string rootDir)
        {
            lock (Sync)
            {
                string path = GetConfigPath(rootDir);
                MorningGuardConfigData cfg = null;
                try
                {
                    if (File.Exists(path))
                    {
                        cfg = JsonSerializer.Deserialize<MorningGuardConfigData>(File.ReadAllText(path, Encoding.UTF8));
                    }
                }
                catch { }

                if (cfg == null)
                {
                    cfg = new MorningGuardConfigData();
                    // Migrate legacy pause flag if present
                    string legacyPause = Path.Combine(rootDir, "logs", ".morning_auto_fish_paused.flag");
                    if (File.Exists(legacyPause))
                        cfg.Paused = true;
                }
                cfg.Task = NormalizeTask(cfg.Task);
                return cfg;
            }
        }

        public static MorningGuardConfigData Save(string rootDir, string task = null, bool? paused = null, bool? shutdownOnBattery = null)
        {
            lock (Sync)
            {
                var cfg = Load(rootDir);
                if (task != null) cfg.Task = NormalizeTask(task);
                if (paused.HasValue) cfg.Paused = paused.Value;
                if (shutdownOnBattery.HasValue) cfg.ShutdownOnBattery = shutdownOnBattery.Value;

                string path = GetConfigPath(rootDir);
                Directory.CreateDirectory(Path.GetDirectoryName(path));
                string tmp = path + ".tmp";
                File.WriteAllText(tmp, JsonSerializer.Serialize(cfg, JsonOpts), Utf8NoBom);
                File.Move(tmp, path, true);

                // Keep legacy pause flag removed so single source of truth is morning_autofish.json
                try
                {
                    string legacyPause = Path.Combine(rootDir, "logs", ".morning_auto_fish_paused.flag");
                    if (File.Exists(legacyPause)) File.Delete(legacyPause);
                }
                catch { }

                if (paused.HasValue)
                {
                    SyncScheduledTaskPaused(paused.Value);
                }
                return cfg;
            }
        }

        public static void SyncScheduledTaskPaused(bool paused)
        {
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = "schtasks.exe",
                    Arguments = $"/Change /TN \"{ScheduledTaskName}\" {(paused ? "/DISABLE" : "/ENABLE")}",
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
                using var p = Process.Start(psi);
                p?.WaitForExit(4000);
            }
            catch { }
        }

        public static (bool Ok, string Message) InstallOrMigrateScheduledTasks(string rootDir)
        {
            string exePath = Path.Combine(rootDir, "TideKit.exe");
            if (!File.Exists(exePath))
                return (false, "未找到 TideKit.exe：" + exePath);

            try
            {
                // 1. Remove old MaaPetit scheduled tasks cleanly if present
                foreach (var legacy in LegacyTaskNames)
                {
                    RunHidden("schtasks.exe", $"/Delete /TN \"{legacy}\" /F");
                }

                // 2. Register TideKit 06:30 daily wake-to-run task + AtLogon resident tray guardian via PowerShell ScheduledTasks API
                string escapedExe = exePath.Replace("'", "''");
                string escapedRoot = rootDir.Replace("'", "''");
                var cfg = Load(rootDir);
                string ps = $@"
$ErrorActionPreference = 'Stop'
$exe = '{escapedExe}'
$wd  = '{escapedRoot}'
$principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Highest

$act0630 = New-ScheduledTaskAction -Execute $exe -Argument '--morning-guardian --scheduled-run' -WorkingDirectory $wd
$trg0630 = New-ScheduledTaskTrigger -Daily -At '06:30'
$set0630 = New-ScheduledTaskSettingsSet -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable:$false -ExecutionTimeLimit (New-TimeSpan -Hours 14) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName '{ScheduledTaskName}' -Action $act0630 -Trigger $trg0630 -Settings $set0630 -Principal $principal -Force | Out-Null

$actLogon = New-ScheduledTaskAction -Execute $exe -Argument '--morning-guardian --daemon' -WorkingDirectory $wd
$trgLogon = New-ScheduledTaskTrigger -AtLogon -User ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name)
$setLogon = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName '{LogonDaemonTaskName}' -Action $actLogon -Trigger $trgLogon -Settings $setLogon -Principal $principal -Force | Out-Null
";
                var (code, output) = RunPowerShell(ps);
                if (code != 0)
                    return (false, $"注册计划任务失败（exit={code}）：{output}");

                if (cfg.Paused)
                    SyncScheduledTaskPaused(true);

                return (true, $"已迁移并注册计划任务：{ScheduledTaskName}（每日 06:30 硬件唤醒）与 {LogonDaemonTaskName}（开机自启托盘守护）");
            }
            catch (Exception ex)
            {
                return (false, "安装计划任务异常：" + ex.Message);
            }
        }

        public static (bool Ok, string Message) UninstallScheduledTasks()
        {
            RunHidden("schtasks.exe", $"/Delete /TN \"{ScheduledTaskName}\" /F");
            RunHidden("schtasks.exe", $"/Delete /TN \"{LogonDaemonTaskName}\" /F");
            return (true, "已移除 TideKit 晨间定时计划任务。");
        }

        private static void RunHidden(string file, string args)
        {
            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = file,
                    Arguments = args,
                    UseShellExecute = false,
                    CreateNoWindow = true
                };
                using var p = Process.Start(psi);
                p?.WaitForExit(5000);
            }
            catch { }
        }

        private static (int Code, string Output) RunPowerShell(string script)
        {
            string encoded = Convert.ToBase64String(Encoding.Unicode.GetBytes(script));
            var psi = new ProcessStartInfo
            {
                FileName = "powershell.exe",
                Arguments = $"-NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand {encoded}",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            using var p = Process.Start(psi);
            if (p == null) return (-1, "无法启动 powershell.exe");
            string stdout = p.StandardOutput.ReadToEnd();
            string stderr = p.StandardError.ReadToEnd();
            p.WaitForExit(15000);
            return (p.ExitCode, (stdout + "\n" + stderr).Trim());
        }
    }
}

namespace TideKitMorningGuard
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

        public const uint ES_CONTINUOUS      = 0x80000000;
        public const uint ES_SYSTEM_REQUIRED = 0x00000001;
        public const uint WAIT_OBJECT_0      = 0x00000000;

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
        public static bool CliShutdownOnBattery { get; set; }
        public const int TargetHour = 6;
        public const int TargetMinute = 30;
        public const int WaitNoAcSeconds = 300; // 5 minutes

        public static string BaseDir => SystemEnvironment.DetectPaths().RootDir;
        public static string CloneExePath => Path.Combine(BaseDir, "TideKit.exe");

        public static string LogsDir
        {
            get
            {
                string d = Path.Combine(BaseDir, "logs");
                if (!Directory.Exists(d)) Directory.CreateDirectory(d);
                return d;
            }
        }

        public static string LogFilePath => Path.Combine(LogsDir, "morning_auto_fish.log");
        public static string LastRunMarkerPath => Path.Combine(LogsDir, ".morning_auto_fish_last_run.txt");

        public static MorningGuardConfigData LoadData() => MorningGuardSettings.Load(BaseDir);
        public static bool IsPaused() => LoadData().Paused;
        public static string SelectedTask() => LoadData().Task;
        public static bool ShouldShutdownOnBattery() => CliShutdownOnBattery || LoadData().ShutdownOnBattery;

        public static void SetPaused(bool paused)
        {
            MorningGuardSettings.Save(BaseDir, paused: paused);
        }

        public static void SetSelectedTask(string task)
        {
            MorningGuardSettings.Save(BaseDir, task: task);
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
                if (DateTime.TryParse(txt, out DateTime prev))
                {
                    return Math.Abs((DateTime.Now - prev).TotalMinutes) < withinMinutes;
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
                        g.FillEllipse(b, 2, 2, 28, 28);
                    using (Pen ring = new Pen(Color.FromArgb(235, 244, 255), 2.2f))
                        g.DrawEllipse(ring, 5, 5, 22, 22);
                    using (Pen hand = new Pen(Color.White, 2.4f))
                    {
                        hand.StartCap = LineCap.Round;
                        hand.EndCap = LineCap.Round;
                        g.DrawLine(hand, 16, 16, 16, 23);
                        g.DrawLine(hand, 16, 16, 21, 12);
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
        private readonly Label _titleLabel;
        private readonly Label _countdownLabel;
        private readonly Label _detailLabel;
        private readonly ProgressBar _progressBar;
        private readonly System.Windows.Forms.Timer _timer;

        private int _elapsedSeconds;
        private int _consecutiveAcSeconds;

        public CheckOutcome Outcome { get; private set; }

        public NoAcCountdownForm(int totalSeconds, string taskLabel)
        {
            _totalSeconds = totalSeconds;
            Outcome = CheckOutcome.UserCanceled;

            Text = $"TideKit 晨间{taskLabel} · 外接电源检测";
            FormBorderStyle = FormBorderStyle.FixedDialog;
            MaximizeBox = false;
            MinimizeBox = false;
            StartPosition = FormStartPosition.CenterScreen;
            ClientSize = new Size(460, 210);
            BackColor = Color.FromArgb(26, 30, 38);
            ForeColor = Color.FromArgb(238, 242, 248);
            Font = new Font("Microsoft YaHei UI", 9.5f, FontStyle.Regular, GraphicsUnit.Point);
            TopMost = true;

            _titleLabel = new Label
            {
                Location = new Point(20, 16),
                Size = new Size(420, 26),
                Font = new Font("Microsoft YaHei UI", 11.5f, FontStyle.Bold, GraphicsUnit.Point),
                ForeColor = Color.FromArgb(250, 198, 92),
                Text = GuardConfig.ShouldShutdownOnBattery()
                    ? "⚡ 未检测到外接电源，等待 5 分钟后自动关机"
                    : "⚡ 未检测到外接电源，等待 5 分钟后跳过本次任务"
            };

            _countdownLabel = new Label
            {
                Location = new Point(20, 50),
                Size = new Size(420, 36),
                Font = new Font("Microsoft YaHei UI", 18f, FontStyle.Bold, GraphicsUnit.Point),
                ForeColor = Color.White,
                TextAlign = ContentAlignment.MiddleCenter
            };

            _progressBar = new ProgressBar
            {
                Location = new Point(20, 96),
                Size = new Size(420, 14),
                Minimum = 0,
                Maximum = Math.Max(1, totalSeconds),
                Value = 0
            };

            _detailLabel = new Label
            {
                Location = new Point(20, 118),
                Size = new Size(420, 38),
                ForeColor = Color.FromArgb(172, 182, 200),
                TextAlign = ContentAlignment.MiddleCenter
            };

            Button btnCancel = new Button
            {
                Text = "取消本次任务",
                Location = new Point(155, 164),
                Size = new Size(150, 32),
                FlatStyle = FlatStyle.Flat,
                BackColor = Color.FromArgb(56, 66, 84),
                ForeColor = Color.White
            };
            btnCancel.FlatAppearance.BorderColor = Color.FromArgb(90, 102, 124);
            btnCancel.Click += OnCancelClick;

            Controls.Add(_titleLabel);
            Controls.Add(_countdownLabel);
            Controls.Add(_progressBar);
            Controls.Add(_detailLabel);
            Controls.Add(btnCancel);

            UpdateDisplay();

            _timer = new System.Windows.Forms.Timer { Interval = 1000 };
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
            bool ac = NativePower.IsAcConnected(out _);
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
            _countdownLabel.Text = string.Format("剩余等待 {0:00}:{1:00}", rem / 60, rem % 60);
            _progressBar.Value = Math.Min(_progressBar.Maximum, _elapsedSeconds);
            NativePower.IsAcConnected(out int batt);
            string battStr = batt >= 0 ? (batt + "%") : "未知";
            _detailLabel.Text = $"当前电池电量 {battStr}，接通外接电源后将自动启动任务。";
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
        public static int RunMorningCheck(bool isScheduled, bool force)
        {
            using (Mutex runMutex = NativePower.TryAcquireCrossSessionMutex("TideKit_MorningAutoFish_RunMutex_v1", out bool createdNew))
            {
                if (runMutex == null || !createdNew)
                {
                    GuardConfig.Log("跳过触发：已有另一个晨间电源检查/挂机保活实例正在运行。");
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
                        GuardConfig.Log(string.Format("跳过非时段触发：当前时间 {0:HH:mm:ss} 不在 06:25-06:45 窗口内，避免日常开关机误触发。", now));
                        return 0;
                    }
                    if (GuardConfig.WasScheduledRunExecutedRecently(20))
                    {
                        GuardConfig.Log("跳过重复触发：20 分钟内已执行过今日 06:30 电源检查。");
                        return 0;
                    }
                    GuardConfig.MarkScheduledRunNow();
                }

                string taskKey = GuardConfig.SelectedTask();
                string taskLabel = MorningGuardSettings.GetTaskLabel(taskKey);
                string launchArg = MorningGuardSettings.GetTaskLaunchArg(taskKey);

                NativePower.SetThreadExecutionState(NativePower.ES_CONTINUOUS | NativePower.ES_SYSTEM_REQUIRED);
                try
                {
                    if (isScheduled && !force)
                    {
                        Thread.Sleep(3000);
                    }
                    int mySid = Process.GetCurrentProcess().SessionId;
                    bool acNow = NativePower.IsAcConnected(out int batt);
                    string battStr = batt >= 0 ? (batt + "%") : "未知";
                    GuardConfig.Log(string.Format(
                        "=== 启动晨间电源检查 (Session={0}, scheduled={1}, task={2}) | 外接电源={3} | 电池电量={4} ===",
                        mySid, isScheduled, taskLabel, acNow ? "已接入" : "未接入", battStr));

                    if (!acNow)
                    {
                        int waitSec = GuardConfig.WaitNoAcSeconds;
                        GuardConfig.Log(string.Format("未检测到外接电源，开始等待 {0} 秒...", waitSec));

                        CheckOutcome outcome;
                        using (NoAcCountdownForm dlg = new NoAcCountdownForm(waitSec, taskLabel))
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
                            bool finalAc = NativePower.IsAcConnected(out int finalBatt);
                            if (!finalAc)
                            {
                                if (!GuardConfig.ShouldShutdownOnBattery())
                                {
                                    GuardConfig.Log(string.Format("等待 {0} 秒后仍无外接电源（电量 {1}%），已跳过本次任务。", waitSec, finalBatt));
                                    return 0;
                                }
                                GuardConfig.Log(string.Format("等待 {0} 秒后仍无外接电源（电量 {1}%），执行自动关机。", waitSec, finalBatt));
                                NativePower.SetThreadExecutionState(NativePower.ES_CONTINUOUS);
                                Process.Start(new ProcessStartInfo
                                {
                                    FileName = "shutdown.exe",
                                    Arguments = "/s /f /t 5 /c \"TideKit 晨间自动任务：5分钟内未检测到外接电源接入，5秒后自动关机\"",
                                    UseShellExecute = false,
                                    CreateNoWindow = true
                                });
                                return 0;
                            }
                        }
                        GuardConfig.Log($"等待期间检测到外接电源已接入，转入启动「{taskLabel}」。");
                    }

                    string cloneExe = GuardConfig.CloneExePath;
                    if (!File.Exists(cloneExe))
                    {
                        GuardConfig.Log("错误：未找到桌面分身程序：" + cloneExe);
                        return 2;
                    }

                    if (GuardConfig.IsSuiteRunning())
                    {
                        GuardConfig.Log("检测到 TideKit 当前已在执行自动化任务，无需重复启动，继续保持防休眠守护。");
                    }
                    else
                    {
                        GuardConfig.Log($"外接电源正常，正在启动分身一键「{taskLabel}」：{cloneExe} {launchArg}");
                        Process.Start(new ProcessStartInfo
                        {
                            FileName = cloneExe,
                            Arguments = launchArg,
                            WorkingDirectory = GuardConfig.BaseDir,
                            UseShellExecute = true
                        });
                    }

                    GuardConfig.Log("已开启挂机防休眠锁（ES_SYSTEM_REQUIRED），防止无人值守唤醒后系统自动回睡。");
                    DateTime graceUntil = DateTime.UtcNow.AddSeconds(90);
                    DateTime hardMax = DateTime.UtcNow.AddHours(14);
                    while (DateTime.UtcNow < hardMax)
                    {
                        NativePower.SetThreadExecutionState(NativePower.ES_CONTINUOUS | NativePower.ES_SYSTEM_REQUIRED);
                        Thread.Sleep(15000);
                        if (DateTime.UtcNow > graceUntil && !GuardConfig.HasAnyFishingProcessRunning())
                        {
                            GuardConfig.Log("检测到分身与任务进程已全部退出，释放防休眠锁并结束本次晨间守护。");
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
                var res = profile.RestoreMainDesktopProfileIfNeeded(checkChildProcesses: true);
                if (res.Applied)
                    GuardConfig.Log("[画质与核显守护] " + res.Message);
            }
            catch (Exception ex) { GuardConfig.Log(ex.Message); }
        }
    }

    internal sealed class GuardianTrayContext : ApplicationContext
    {
        private readonly NotifyIcon _tray;
        private readonly ToolStripMenuItem _statusItem;
        private readonly ToolStripMenuItem _taskMenu;
        private readonly ToolStripMenuItem _taskCoastalItem;
        private readonly ToolStripMenuItem _taskRiverItem;
        private readonly ToolStripMenuItem _taskBeachItem;
        private readonly ToolStripMenuItem _runNowItem;
        private readonly ToolStripMenuItem _pauseItem;
        private readonly System.Windows.Forms.Timer _uiTimer;
        private readonly Thread _wakeThread;
        private readonly AutoResetEvent _rearmEvent = new AutoResetEvent(false);
        private volatile bool _stopping;
        private DateTime _armedTargetLocal = DateTime.MinValue;
        private Icon _currentIcon;

        public GuardianTrayContext()
        {
            _statusItem = new ToolStripMenuItem("状态初始化中...") { Enabled = false };

            _taskCoastalItem = new ToolStripMenuItem("🌊 海岸巡逻钓海鱼", null, (_, _) => SelectMorningTask("fishing_coastal"));
            _taskRiverItem = new ToolStripMenuItem("🏞️ 河鱼渔场钓河鱼", null, (_, _) => SelectMorningTask("fishing_river"));
            _taskBeachItem = new ToolStripMenuItem("🦀 海岸自动赶海", null, (_, _) => SelectMorningTask("beachcombing"));

            _taskMenu = new ToolStripMenuItem("🎯 晨间 06:30 启动任务");
            _taskMenu.DropDownItems.Add(_taskCoastalItem);
            _taskMenu.DropDownItems.Add(_taskRiverItem);
            _taskMenu.DropDownItems.Add(_taskBeachItem);

            _runNowItem = new ToolStripMenuItem("🚀 立即执行电源检查并启动");
            _runNowItem.Click += (_, _) => SpawnSelf("--scheduled-run --force");

            ToolStripMenuItem hibItem = new ToolStripMenuItem("🌙 立即休眠待机（06:30 自动唤醒）");
            hibItem.Click += OnHibernateClick;

            _pauseItem = new ToolStripMenuItem("⏸ 暂停 06:30 定时唤醒");
            _pauseItem.Click += OnTogglePauseClick;

            ToolStripMenuItem logItem = new ToolStripMenuItem("📋 查看晨间运行日志");
            logItem.Click += OnOpenLogClick;

            ToolStripMenuItem exitItem = new ToolStripMenuItem("❌ 退出托盘守护（计划任务仍保留）");
            exitItem.Click += (_, _) => ExitDaemon();

            ContextMenuStrip menu = new ContextMenuStrip();
            menu.Items.Add(_statusItem);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(_taskMenu);
            menu.Items.Add(_runNowItem);
            menu.Items.Add(hibItem);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(_pauseItem);
            menu.Items.Add(logItem);
            menu.Items.Add(new ToolStripSeparator());
            menu.Items.Add(exitItem);

            bool ac = NativePower.IsAcConnected(out _);
            _currentIcon = GuardConfig.CreateBadgeIcon(GuardConfig.IsPaused(), ac);

            _tray = new NotifyIcon
            {
                Icon = _currentIcon,
                ContextMenuStrip = menu,
                Visible = true
            };
            _tray.DoubleClick += OnOpenLogClick;

            SystemEvents.PowerModeChanged += OnPowerModeChanged;
            SystemEvents.TimeChanged += OnTimeChanged;

            _wakeThread = new Thread(WakeTimerLoop) { IsBackground = true };
            _wakeThread.Start();

            _uiTimer = new System.Windows.Forms.Timer { Interval = 15000 };
            _uiTimer.Tick += (_, _) =>
            {
                ProfileCrashRecovery.CheckAndLogDefault();
                RefreshStatusUi();
            };
            _uiTimer.Start();

            RefreshStatusUi();
            ProfileCrashRecovery.CheckAndLogDefault();
            GuardConfig.Log(string.Format(
                "TideKit 晨间守护已启动（主桌面 Session {0} · 06:30 定时任务：{1}）。",
                Process.GetCurrentProcess().SessionId,
                MorningGuardSettings.GetTaskLabel(GuardConfig.SelectedTask())));
        }

        private void SelectMorningTask(string taskKey)
        {
            GuardConfig.SetSelectedTask(taskKey);
            string label = MorningGuardSettings.GetTaskLabel(taskKey);
            GuardConfig.Log($"已将每日 06:30 晨间自动任务切换并记住为：{label} ({taskKey})");
            RefreshStatusUi();
            _tray.ShowBalloonTip(2000, "TideKit 晨间守护", $"已记住 06:30 自动任务：{label}", ToolTipIcon.Info);
        }

        private void WakeTimerLoop()
        {
            IntPtr hTimer = NativePower.CreateWaitableTimerW(IntPtr.Zero, true, null);
            if (hTimer == IntPtr.Zero)
            {
                GuardConfig.Log("警告：CreateWaitableTimerW 创建失败（将依赖 Windows 计划任务唤醒），错误码=" + Marshal.GetLastWin32Error());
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
                    GuardConfig.Log(string.Format("已布防唤醒定时器：{0:yyyy-MM-dd HH:mm:ss} (fResume=true, ok={1})", target, ok));

                    while (!_stopping && !GuardConfig.IsPaused())
                    {
                        uint w = NativePower.WaitForSingleObject(hTimer, 1000);
                        if (w == NativePower.WAIT_OBJECT_0)
                        {
                            double driftMin = Math.Abs((DateTime.Now - target).TotalMinutes);
                            if (driftMin <= 15.0)
                            {
                                GuardConfig.Log("唤醒定时器触发，拉起晨间电源检查与自动任务！");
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
                GuardConfig.Log("检测到系统从睡眠/休眠恢复唤醒，刷新状态。");
                ProfileCrashRecovery.CheckAndLogDefault();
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
                var cfg = GuardConfig.LoadData();
                bool paused = cfg.Paused;
                string taskKey = cfg.Task;
                string taskLabel = MorningGuardSettings.GetTaskLabel(taskKey);

                bool ac = NativePower.IsAcConnected(out int batt);
                string acText = ac ? "外接电源" : "电池";
                string battText = batt >= 0 ? (batt + "%") : "未知";
                DateTime next = _armedTargetLocal > DateTime.Now ? _armedTargetLocal : GuardConfig.GetNextScheduledTime(DateTime.Now);
                string nextText = paused ? "已暂停" : next.ToString("MM-dd HH:mm");

                _statusItem.Text = $"状态：{(paused ? "已暂停" : "已布防")} | 下次：{nextText} | {acText} {battText}";
                _taskMenu.Text = $"🎯 晨间 06:30 任务（{taskLabel}）";
                _taskCoastalItem.Checked = taskKey == "fishing_coastal";
                _taskRiverItem.Checked = taskKey == "fishing_river";
                _taskBeachItem.Checked = taskKey == "beachcombing";
                _runNowItem.Text = $"🚀 立即执行电源检查并启动「{taskLabel}」";
                _pauseItem.Text = paused ? "▶ 恢复 06:30 定时唤醒" : "⏸ 暂停 06:30 定时唤醒";

                string tip = $"TideKit 晨间守护({(paused ? "暂停" : "06:30")})\n{taskLabel} | {acText} {battText}";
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
            string taskLabel = MorningGuardSettings.GetTaskLabel(GuardConfig.SelectedTask());
            GuardConfig.Log($"用户从托盘触发立即休眠（S4，06:30 计划任务：{taskLabel}）。");
            try
            {
                Process.Start(new ProcessStartInfo
                {
                    FileName = "shutdown.exe",
                    Arguments = "/h",
                    UseShellExecute = false,
                    CreateNoWindow = true
                });
            }
            catch
            {
                NativePower.SetSuspendState(true, false, false);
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
                Process.Start(new ProcessStartInfo
                {
                    FileName = Application.ExecutablePath,
                    Arguments = "--morning-guardian " + (GuardConfig.CliShutdownOnBattery ? "--shutdown-on-battery " : "") + args,
                    WorkingDirectory = GuardConfig.BaseDir,
                    UseShellExecute = true
                });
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
            GuardConfig.Log("TideKit 晨间守护托盘已退出。");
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
            bool installTasks = false;
            bool uninstallTasks = false;
            string setTask = null;

            for (int i = 0; i < args.Length; i++)
            {
                string a = args[i].Trim().ToLowerInvariant();
                if (a == "--shutdown-on-battery") GuardConfig.CliShutdownOnBattery = true;
                else if (a == "--scheduled-run") scheduled = true;
                else if (a == "--force") force = true;
                else if (a == "--install-tasks") installTasks = true;
                else if (a == "--uninstall-tasks") uninstallTasks = true;
                else if (a == "--set-task" && i + 1 < args.Length)
                {
                    setTask = args[++i];
                }
            }

            if (setTask != null)
            {
                var saved = MorningGuardSettings.Save(GuardConfig.BaseDir, task: setTask);
                Console.WriteLine($"TASK={saved.Task} ({MorningGuardSettings.GetTaskLabel(saved.Task)})");
                if (!installTasks && !scheduled) return 0;
            }

            if (installTasks)
            {
                var (ok, msg) = MorningGuardSettings.InstallOrMigrateScheduledTasks(GuardConfig.BaseDir);
                GuardConfig.Log("[InstallTasks] " + msg);
                Console.WriteLine(msg);
                return ok ? 0 : 1;
            }

            if (uninstallTasks)
            {
                var (ok, msg) = MorningGuardSettings.UninstallScheduledTasks();
                GuardConfig.Log("[UninstallTasks] " + msg);
                Console.WriteLine(msg);
                return ok ? 0 : 1;
            }

            if (NativePower.IsRunningInChildOrRemoteSession())
            {
                GuardConfig.Log(string.Format(
                    "检测到当前位于桌面分身/远程子会话（Session {0}），晨间守护仅在主桌面运行，已自动退出。",
                    Process.GetCurrentProcess().SessionId));
                return 0;
            }

            if (scheduled)
            {
                return RoutineRunner.RunMorningCheck(true, force);
            }

            using (Mutex daemonMutex = NativePower.TryAcquireCrossSessionMutex("TideKit_MorningDaemon_v1", out bool createdNew))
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
