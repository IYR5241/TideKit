using System.Diagnostics;

namespace TideKit;

internal static class Program
{
    private static void WriteTestLog(string name, string contents)
    {
        var logs = Directory.CreateDirectory(Path.Combine(SystemEnvironment.DetectPaths().RootDir, "logs"));
        File.WriteAllText(Path.Combine(logs.FullName, name), contents);
    }

    [STAThread]
    private static int Main(string[] args)
    {
        if (args.FirstOrDefault() == "--morning-guardian")
            return TideKitMorningGuard.Program.Run(args[1..]);
        // Built-in in-session agent mode (runs inside Child Session if launched with --session-agent)
        if (args.Length > 0 && args[0].Equals("--session-agent", StringComparison.OrdinalIgnoreCase))
        {
            return SessionAgent.Run(args);
        }

        // On-demand Web Dashboard launcher (opens existing host Web UI if running, else starts lightweight standalone server)
        if (args.Length > 0 && args[0].ToLowerInvariant() is "--show-report" or "--show-today-report" or "--open-web")
        {
            if (TrySignalExistingHost("OPEN_WEB"))
                return 0;

            ApplicationConfiguration.Initialize();
            Application.SetHighDpiMode(HighDpiMode.PerMonitorV2);
            var paths = SystemEnvironment.DetectPaths();
            using var srv = new WebDashboardServer(
                paths.RootDir,
                () => new WebRuntimeSnapshot(false, null, false, null, "", "", "idle", "", "", ""));
            if (!srv.Start())
            {
                MessageBox.Show("无法启动本地 Web 控制台（127.0.0.1 端口占用）。", "TideKit Web 控制台", MessageBoxButtons.OK, MessageBoxIcon.Warning);
                return 1;
            }
            srv.OpenInBrowser();
            using var menu = new ContextMenuStrip();
            menu.Items.Add($"打开控制台 ({srv.BaseUrl})", null, (_, _) => srv.OpenInBrowser());
            menu.Items.Add("退出 Web 控制台", null, (_, _) => Application.Exit());
            Icon? icon = null;
            try
            {
                string iconPath = Path.Combine(paths.RootDir, "resource", "icon.png");
                if (File.Exists(iconPath))
                {
                    using var bmp = new Bitmap(iconPath);
                    using var resized = new Bitmap(bmp, new Size(64, 64));
                    var hIcon = resized.GetHicon();
                    icon = (Icon)Icon.FromHandle(hIcon).Clone();
                    NativeMethods.DestroyIcon(hIcon);
                }
            }
            catch { }
            using var tray = new NotifyIcon
            {
                Icon = icon ?? SystemIcons.Application,
                Text = $"TideKit Web 控制台 ({srv.BaseUrl})",
                Visible = true,
                ContextMenuStrip = menu
            };
            tray.DoubleClick += (_, _) => srv.OpenInBrowser();
            Application.Run();
            tray.Visible = false;
            icon?.Dispose();
            return 0;
        }

        if (args.FirstOrDefault() == "--test-web")
        {
            var root = SystemEnvironment.DetectPaths().RootDir;
            bool ok = WebDashboardServer.RunSelfTest(root, out var summary);
            WriteTestLog("web_test.log", $"ALL_OK={ok}\nSUMMARY={summary}\n");
            return ok ? 0 : 1;
        }

        if (args.FirstOrDefault() == "--test-config")
        {
            var dir = Directory.CreateTempSubdirectory("TideKitConfig-");
            try
            {
                var template = Path.Combine(SystemEnvironment.DetectPaths().RootDir, "config", "suite_config.example.json");
                var local = Path.Combine(dir.FullName, "suite_config.json");
                File.Copy(template, Path.Combine(dir.FullName, "suite_config.example.json"));
                MainForm.EnsureConfigExists(local);
                if (File.ReadAllText(local) != File.ReadAllText(template)) return 1;
                File.WriteAllText(local, "{");
                MainForm.EnsureConfigExists(local);
                if (File.ReadAllText(local) != "{") return 1;
                File.Delete(local);
                MainForm.EnsureConfigExists(local);
                return File.ReadAllText(local) == File.ReadAllText(template) ? 0 : 1;
            }
            finally { dir.Delete(recursive: true); }
        }

        // Non-disruptive unit test for RawMouseBridge x64 struct sizes & UDP packet codec
        if (args.Length > 0 && args[0].Equals("--test-raw-bridge", StringComparison.OrdinalIgnoreCase))
        {
            int hdrSz = System.Runtime.InteropServices.Marshal.SizeOf<NativeMethods.RAWINPUTHEADER>();
            int mouseSz = System.Runtime.InteropServices.Marshal.SizeOf<NativeMethods.RAWMOUSE>();
            int inpSz = System.Runtime.InteropServices.Marshal.SizeOf<NativeMethods.INPUT>();
            int hookSz = System.Runtime.InteropServices.Marshal.SizeOf<NativeMethods.MSLLHOOKSTRUCT>();

            byte[] pkt = new byte[RawMouseBridge.PacketSize];
            uint tok = 0xCAFEBABEu;
            RawMouseBridge.EncodePacket(pkt, tok, -42, 17, NativeMethods.RI_MOUSE_LEFT_BUTTON_DOWN | NativeMethods.RI_MOUSE_WHEEL, 120);
            bool decOk = RawMouseBridge.TryDecodePacket(pkt, tok, out int dx, out int dy, out uint bf, out int wh);
            bool badTokRejected = !RawMouseBridge.TryDecodePacket(pkt, tok ^ 1u, out _, out _, out _, out _);

            var buf = new NativeMethods.INPUT[6];
            int cnt = SessionAgent.BuildSendInputs(buf, dx, dy, bf, wh);

            bool allOk = hdrSz == 24 && mouseSz == 24 && inpSz == 40 && hookSz == 32 &&
                         decOk && badTokRejected && dx == -42 && dy == 17 && wh == 120 && cnt == 3;
            WriteTestLog("rawbridge_test.log",
                $"ALL_OK={allOk}\nHDR={hdrSz} RAWMOUSE={mouseSz} INPUT={inpSz} MSLLHOOK={hookSz}\nDEC={decOk} BADTOK_REJ={badTokRejected} DX={dx} DY={dy} WH={wh} INPUT_CNT={cnt}\n");
            return allOk ? 0 : 1;
        }

        // Isolated unit test for Host Control Pipe (verifies no 0-byte / UTF-8 BOM deadlock & timeout resilience)
        if (args.Length > 0 && args[0].Equals("--test-host-pipe", StringComparison.OrdinalIgnoreCase))
        {
            bool ok = RunHostPipeSelfTest(out string summary);
            WriteTestLog("hostpipe_test.log",
                $"ALL_OK={ok}\nSUMMARY={summary}\n");
            return ok ? 0 : 1;
        }

        // Isolated unit test for Child Session graphics + GPU preference swap/restore (uses temporary HKCU keys only)
        if (args.Length > 0 && args[0].Equals("--test-profile-isolation", StringComparison.OrdinalIgnoreCase))
        {
            string tempDir = Path.Combine(Path.GetTempPath(), "TideKitProfileTest_" + Guid.NewGuid().ToString("N")[..8]);
            Directory.CreateDirectory(tempDir);
            try
            {
                var (ok, summary) = ChildGameProfileManager.RunIsolatedSelfTest(tempDir);
                WriteTestLog("profile_isolation_test.log",
                    $"ALL_OK={ok}\nSUMMARY={summary}\n");
                return ok ? 0 : 1;
            }
            finally
            {
                try { Directory.Delete(tempDir, recursive: true); } catch { }
            }
        }

        // Direct CLI hook to apply or restore Child Session low-graphics + 1280x720 + iGPU profile
        if (args.Length > 0 && args[0].Equals("--apply-child-profile", StringComparison.OrdinalIgnoreCase))
        {
            var paths = SystemEnvironment.DetectPaths();
            uint sid = SystemEnvironment.TryGetChildSessionId() ?? 2u;
            var mgr = new ChildGameProfileManager(paths.RootDir);
            var res = mgr.PrepareForChildLaunch(sid, paths.PetitPlanetExe);
            Console.WriteLine($"APPLIED={res.Applied} | {res.Message}");
            return res.Applied ? 0 : 1;
        }
        if (args.Length > 0 && args[0].Equals("--restore-child-profile", StringComparison.OrdinalIgnoreCase))
        {
            var paths = SystemEnvironment.DetectPaths();
            var mgr = new ChildGameProfileManager(paths.RootDir);
            var res = mgr.RestoreMainDesktopProfileIfNeeded(checkChildProcesses: true);
            Console.WriteLine($"RESTORED={res.Applied} | {res.Message}");
            return 0;
        }

        if (args.FirstOrDefault() == "--test-report")
            return ReportSmokeTest.Run();

        var trigger = args.Select(a => a.ToLowerInvariant()).Select(a => a switch
        {
            "--auto-fish" or "--auto-coastal-fish" => "AUTO_FISH",
            "--auto-river-fish" => "AUTO_RIVER_FISH",
            "--auto-beachcombing" => "AUTO_BEACH",
            _ => null
        }).FirstOrDefault(v => v != null);
        bool autoFish = trigger != null;
        // Guard: do not accidentally open nested Child Session inside Child Session
        if (SystemEnvironment.IsRunningInRemoteOrChildSession())
        {
            if (autoFish)
            {
                // Never hang silently on a modal MessageBox when invoked non-interactively inside a Child Session.
                try
                {
                    var p = SystemEnvironment.DetectPaths();
                    string logDir = Path.Combine(p.RootDir, "logs");
                    Directory.CreateDirectory(logDir);
                    File.AppendAllText(
                        Path.Combine(logDir, "autofish_pipeline.log"),
                        $"[{DateTime.Now:yyyy-MM-dd HH:mm:ss}] 拒绝在子会话（Session {Process.GetCurrentProcess().SessionId}）内嵌套启动 --auto-fish，已立即退出。{Environment.NewLine}",
                        System.Text.Encoding.UTF8);
                }
                catch { }
                return 2;
            }
            MessageBox.Show(
                "检测到你当前已在桌面分身（远程/子会话）中，请在主桌面运行「TideKit 桌面分身」。",
                "TideKit 桌面分身",
                MessageBoxButtons.OK,
                MessageBoxIcon.Information);
            return 0;
        }

        // Single-instance check on main desktop
        var mutex = new Mutex(true, @"Local\TideKit_Host_Singleton", out bool createdNew);
        try
        {
            if (!createdNew)
            {
                if (trigger != null) return TrySignalExistingHost(trigger) ? 0 : 3;
                MessageBox.Show("桌面分身已在运行，请从任务栏或托盘打开。", "TideKit");
                return 0;
            }

            AppDomain.CurrentDomain.ProcessExit += (_, _) => NativeMethods.ReleaseCursorClip();
            Application.ThreadException += (_, _) => NativeMethods.ReleaseCursorClip();

            ApplicationConfiguration.Initialize();
            Application.SetHighDpiMode(HighDpiMode.PerMonitorV2);
            Application.Run(new MainForm(trigger));
            NativeMethods.ReleaseCursorClip();
            return 0;
        }
        finally
        {
            mutex.Dispose();
        }
    }

    internal const string HostControlPipeName = "TideKitClone_Host_Control";

    private static bool TrySignalExistingHost(string command) =>
        TrySignalNamedPipe(HostControlPipeName, command, timeoutMs: 2500, out _);

    internal static bool TrySignalNamedPipe(string pipeName, string command, int timeoutMs, out string? response)
    {
        response = null;
        try
        {
            var utf8NoBom = new System.Text.UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
            using var cts = new CancellationTokenSource(timeoutMs);
            using var client = new System.IO.Pipes.NamedPipeClientStream(
                ".",
                pipeName,
                System.IO.Pipes.PipeDirection.InOut,
                System.IO.Pipes.PipeOptions.Asynchronous);
            client.ConnectAsync(Math.Min(timeoutMs, 1200), cts.Token).GetAwaiter().GetResult();
            using var writer = new StreamWriter(client, utf8NoBom, bufferSize: 1024, leaveOpen: true);
            writer.WriteLineAsync(command.AsMemory(), cts.Token).GetAwaiter().GetResult();
            writer.FlushAsync(cts.Token).GetAwaiter().GetResult();
            using var reader = new StreamReader(client, utf8NoBom, detectEncodingFromByteOrderMarks: true, bufferSize: 1024, leaveOpen: true);
            response = reader.ReadLineAsync(cts.Token).AsTask().GetAwaiter().GetResult();
            return response is not null && response.StartsWith("OK", StringComparison.Ordinal);
        }
        catch
        {
            return false;
        }
    }

    private static bool RunHostPipeSelfTest(out string summary)
    {
        string testPipe = "TideKitClone_Host_Test_" + Guid.NewGuid().ToString("N")[..8];
        using var cts = new CancellationTokenSource();
        var ct = cts.Token;
        var received = new List<string>();
        var serverReady = new ManualResetEventSlim(false);
        var serverTask = Task.Run(() =>
        {
            var utf8NoBom = new System.Text.UTF8Encoding(encoderShouldEmitUTF8Identifier: false);
            for (int i = 0; i < 3 && !ct.IsCancellationRequested; i++)
            {
                using var server = new System.IO.Pipes.NamedPipeServerStream(
                    testPipe,
                    System.IO.Pipes.PipeDirection.InOut,
                    4,
                    System.IO.Pipes.PipeTransmissionMode.Byte,
                    System.IO.Pipes.PipeOptions.Asynchronous,
                    4096,
                    4096);
                if (i == 0) serverReady.Set();
                server.WaitForConnectionAsync(ct).GetAwaiter().GetResult();
                using var ioCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
                ioCts.CancelAfter(1500);
                using var reader = new StreamReader(server, utf8NoBom, detectEncodingFromByteOrderMarks: true, bufferSize: 1024, leaveOpen: true);
                string? cmd = reader.ReadLineAsync(ioCts.Token).AsTask().GetAwaiter().GetResult()?.Trim();
                if (cmd is not null) received.Add(cmd);
                using var writer = new StreamWriter(server, utf8NoBom, bufferSize: 1024, leaveOpen: true);
                string reply = cmd == "PING" ? "OK|HOST|v2" : (cmd == "AUTO_RIVER_FISH" ? "OK|TRIGGERED" : "ERR|UNKNOWN");
                writer.WriteLineAsync(reply.AsMemory(), ioCts.Token).GetAwaiter().GetResult();
                writer.FlushAsync(ioCts.Token).GetAwaiter().GetResult();
            }
        }, ct);

        serverReady.Wait(2000);
        var sw = Stopwatch.StartNew();
        bool ok1 = TrySignalNamedPipe(testPipe, "PING", 2000, out string? r1);
        bool ok2 = TrySignalNamedPipe(testPipe, "AUTO_RIVER_FISH", 2000, out string? r2);
        bool ok3 = !TrySignalNamedPipe(testPipe, "BAD_CMD", 2000, out string? r3);
        sw.Stop();
        cts.Cancel();
        try { serverTask.Wait(1500); } catch { }

        bool allOk = ok1 && r1 == "OK|HOST|v2" && ok2 && r2 == "OK|TRIGGERED" && ok3 && r3 == "ERR|UNKNOWN" && sw.ElapsedMilliseconds < 1500;
        summary = $"ok1={ok1}({r1}) ok2={ok2}({r2}) ok3={ok3}({r3}) elapsedMs={sw.ElapsedMilliseconds} recv={string.Join(",", received)}";
        return allOk;
    }

}
