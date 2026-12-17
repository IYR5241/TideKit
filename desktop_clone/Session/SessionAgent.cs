using System.Diagnostics;
using System.IO.Pipes;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Security.AccessControl;
using System.Security.Cryptography;
using System.Security.Principal;
using System.Text;
using System.Text.Json;

namespace TideKit;

internal sealed record AgentLaunchRequest(
    string ExePath,
    string Arguments,
    string WorkingDirectory,
    bool Elevate,
    Dictionary<string, string>? ExtraEnv
);

internal readonly record struct ChildCursorState(
    bool CursorShowing,
    bool CursorClipped,
    string ForegroundKind,
    bool AltDown
);

internal static class SessionAgent
{
    private static int _rawMousePort;
    private static uint _rawMouseToken;
    private static readonly object _autoEnterLock = new();
    private static string _autoEnterState = "IDLE";
    private static string _autoEnterDetail = "";
    private static Process? _autoEnterProc;

    public static string GetPipeName(uint sessionId) => $"TideKitClone_Agent_S{sessionId}";

    public static int Run(string[] args)
    {
        uint mySessionId = SystemEnvironment.GetCurrentSessionId();
        bool isRemote = SystemEnvironment.IsRunningInRemoteOrChildSession();

        // Guard: only run inside a remote/child session, and only one agent per session
        if (!isRemote)
            return 0;

        using var singleInstance = new Mutex(true, $@"Local\TideKitClone_Agent_Mutex_S{mySessionId}", out bool createdNew);
        if (!createdNew)
            return 0;

        bool ensureExplorer = args.Any(a => a.Equals("--ensure-explorer", StringComparison.OrdinalIgnoreCase));
        if (ensureExplorer)
        {
            try
            {
                var explorers = SystemEnvironment.FindProcessesInSession("explorer", mySessionId);
                bool hasExplorer = explorers.Count > 0;
                foreach (var p in explorers) p.Dispose();
                if (!hasExplorer)
                {
                    Process.Start(new ProcessStartInfo
                    {
                        FileName = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Windows), "explorer.exe"),
                        UseShellExecute = true
                    });
                }
            }
            catch
            {
            }
        }

        string pipeName = GetPipeName(mySessionId);
        using var cts = new CancellationTokenSource();

        // Start ultra-low-latency localhost UDP receiver for 1:1 3D raw mouse input forwarding
        using var rawUdp = StartRawMouseReceiver(cts.Token);

        while (!cts.IsCancellationRequested)
        {
            try
            {
                var pipeSecurity = new PipeSecurity();
                var currentUser = WindowsIdentity.GetCurrent().User;
                if (currentUser is not null)
                {
                    pipeSecurity.AddAccessRule(new PipeAccessRule(currentUser, PipeAccessRights.FullControl, AccessControlType.Allow));
                }
                pipeSecurity.AddAccessRule(new PipeAccessRule(new SecurityIdentifier(WellKnownSidType.BuiltinAdministratorsSid, null), PipeAccessRights.FullControl, AccessControlType.Allow));

                using var server = NamedPipeServerStreamAcl.Create(
                    pipeName,
                    PipeDirection.InOut,
                    4,
                    PipeTransmissionMode.Byte,
                    PipeOptions.None,
                    4096,
                    4096,
                    pipeSecurity);

                server.WaitForConnection();

                using var reader = new StreamReader(server, Encoding.UTF8, leaveOpen: true);
                using var writer = new StreamWriter(server, Encoding.UTF8, leaveOpen: true) { AutoFlush = true };

                string? line = reader.ReadLine();
                if (string.IsNullOrWhiteSpace(line)) continue;

                string reply = HandleCommand(line, mySessionId, cts);
                writer.WriteLine(reply);
            }
            catch
            {
                Thread.Sleep(150);
            }
        }

        return 0;
    }

    private static string HandleCommand(string line, uint mySessionId, CancellationTokenSource cts)
    {
        if (line == "PING")
        {
            bool isAdmin = new WindowsPrincipal(WindowsIdentity.GetCurrent()).IsInRole(WindowsBuiltInRole.Administrator);
            bool gameRunning = HasProcess("PetitPlanet", mySessionId);
            return $"OK|S{mySessionId}|admin={isAdmin}|task={Runner.Active}|game={gameRunning}";
        }
        if (line == "TASK_STATE") return Runner.Active ? "OK|ACTIVE" : "OK|IDLE";
        if (line.StartsWith("START_TASK|", StringComparison.Ordinal))
        {
            var fields = line.Split('|');
            if (fields.Length != 3 || !Guid.TryParseExact(fields[2], "N", out var request))
                return "ERR|无效的任务请求";
            return Runner.Start(fields[1], request);
        }
        if (line.StartsWith("CANCEL_START|", StringComparison.Ordinal) &&
            Guid.TryParseExact(line["CANCEL_START|".Length..], "N", out var cancelled))
            return Runner.CancelStart(cancelled);
        if (line is "STOP_TASK" or "FORCE_TASK")
        {
            var result = Runner.Stop(force: line == "FORCE_TASK");
            if (!Runner.Active) ReleaseAllHeldInputsInCurrentSession();
            return result;
        }

        if (line == "RAW_MOUSE_ENDPOINT")
        {
            return _rawMousePort > 0 && _rawMouseToken != 0
                ? $"OK|{_rawMousePort}|{_rawMouseToken}"
                : "ERR|UDP 通道未初始化";
        }

        if (line == "CURSOR_STATE")
        {
            var st = QueryCursorState(mySessionId);
            return $"OK|{(st.CursorShowing ? 1 : 0)}|{(st.CursorClipped ? 1 : 0)}|{st.ForegroundKind}|{(st.AltDown ? 1 : 0)}";
        }

        if (line == "EXIT")
        {
            if (Runner.Active) return "ERR|任务仍在运行";
            cts.Cancel();
            return "OK|BYE";
        }

        if (line == "FOCUS_GAME")
        {
            var hwnd = FindGameWindow();
            return hwnd != IntPtr.Zero && ActivateWindowReliably(hwnd)
                ? "OK|GAME"
                : "ERR|未找到星布谷地游戏窗口";
        }

        if (line == "CLOSE_ALL_APPS")
        {
            return CloseAllAppsInCurrentSession(mySessionId);
        }

        if (line.StartsWith("AUTO_ENTER_START|", StringComparison.Ordinal))
        {
            var parts = line.Split('|');
            int timeoutSec = parts.Length >= 2 && int.TryParse(parts[1], out int ts) ? Math.Clamp(ts, 20, 210) : 110;
            string cancelFile = parts.Length >= 3 ? parts[2] : "";
            return StartAutoEnterGameAsync(timeoutSec, cancelFile);
        }

        if (line == "AUTO_ENTER_STATUS")
        {
            lock (_autoEnterLock)
            {
                return $"OK|{_autoEnterState}|{_autoEnterDetail}";
            }
        }

        if (line == "AUTO_ENTER_CANCEL")
        {
            CancelAutoEnterGame();
            return "OK|CANCELLED";
        }

        if (line == "GAME_RECT")
        {
            var hwnd = FindGameWindow();
            if (hwnd != IntPtr.Zero && !NativeMethods.IsIconic(hwnd) && NativeMethods.GetWindowRect(hwnd, out var rc))
            {
                return $"OK|{Math.Max(0, rc.Right - rc.Left)}|{Math.Max(0, rc.Bottom - rc.Top)}";
            }
            return "OK|0|0";
        }

        if (line.StartsWith("NORMALIZE_GAME_WINDOW", StringComparison.Ordinal))
        {
            var parts = line.Split('|');
            int targetW = parts.Length >= 2 && int.TryParse(parts[1], out int pw) && pw >= 640 ? pw : 1280;
            int targetH = parts.Length >= 3 && int.TryParse(parts[2], out int ph) && ph >= 360 ? ph : 720;
            return NormalizeGameWindow(targetW, targetH);
        }

        if (line is "AFK_OPTIMIZE" or "AFK_TRIM_MEM")
        {
            using var self = Process.GetCurrentProcess();
            NativeMethods.EmptyWorkingSet(self.Handle);
            return "OK|TRIMMED";
        }

        if (line == "TOGGLE_FOCUS")
        {
            var game = FindGameWindow();
            if (game == IntPtr.Zero) return "ERR|未找到星布谷地";
            if (GetForegroundKind(mySessionId) == "game")
            {
                NativeMethods.ShowWindow(game, NativeMethods.SW_MINIMIZE);
                return "OK|DESKTOP";
            }
            return ActivateWindowReliably(game) ? "OK|GAME" : "ERR|无法切回游戏";
        }

        if (line.StartsWith("LAUNCH|", StringComparison.Ordinal))
        {
            try
            {
                var json = line["LAUNCH|".Length..];
                var req = JsonSerializer.Deserialize<AgentLaunchRequest>(json);
                if (req is null || string.IsNullOrWhiteSpace(req.ExePath))
                    return "ERR|无效的启动参数";

                var paths = SystemEnvironment.DetectPaths();
                var game = string.Equals(req.ExePath, paths.PetitPlanetExe, StringComparison.OrdinalIgnoreCase);
                var launcher = string.Equals(req.ExePath, paths.LauncherExe, StringComparison.OrdinalIgnoreCase);
                if (!(game && System.Text.RegularExpressions.Regex.IsMatch(req.Arguments,
                        @"\A(?:-popupwindow )?-screen-width [0-9]{3,5} -screen-height [0-9]{3,5} -screen-fullscreen 0\z"))
                    && !(launcher && req.Arguments == "--game=hyg_cn"))
                    return "ERR|启动目标或参数无效";
                var psi = new ProcessStartInfo
                {
                    FileName = req.ExePath,
                    Arguments = req.Arguments,
                    WorkingDirectory = Path.GetDirectoryName(req.ExePath)!,
                    UseShellExecute = false
                };

                bool isAdmin = new WindowsPrincipal(WindowsIdentity.GetCurrent()).IsInRole(WindowsBuiltInRole.Administrator);
                if (req.Elevate && !isAdmin)
                {
                    psi.UseShellExecute = true;
                    psi.Verb = "runas";
                }

                var proc = Process.Start(psi);
                return proc is not null ? $"OK|PID={proc.Id}" : "ERR|进程未能启动";
            }
            catch (Exception ex)
            {
                return $"ERR|{ex.Message}";
            }
        }

        return "ERR|未知指令";
    }

    private static UdpClient? StartRawMouseReceiver(CancellationToken ct)
    {
        try
        {
            var udp = new UdpClient(new IPEndPoint(IPAddress.Loopback, 0));
            _rawMousePort = ((IPEndPoint)udp.Client.LocalEndPoint!).Port;
            Span<byte> rnd = stackalloc byte[4];
            RandomNumberGenerator.Fill(rnd);
            uint tok = BitConverter.ToUInt32(rnd);
            _rawMouseToken = tok == 0 ? 0x5A3C91E7u : tok;

            var thread = new Thread(() =>
            {
                var remote = new IPEndPoint(IPAddress.Any, 0);
                var inputs = new NativeMethods.INPUT[6];
                int inputSize = Marshal.SizeOf<NativeMethods.INPUT>();

                while (!ct.IsCancellationRequested)
                {
                    try
                    {
                        byte[] data = udp.Receive(ref remote);
                        if (!IPAddress.IsLoopback(remote.Address)) continue;
                        if (!RawMouseBridge.TryDecodePacket(data, _rawMouseToken, out int dx, out int dy, out uint btnFlags, out int wheelDelta))
                            continue;

                        int count = BuildSendInputs(inputs, dx, dy, btnFlags, wheelDelta);
                        if (count > 0)
                        {
                            NativeMethods.SendInput((uint)count, inputs, inputSize);
                        }
                    }
                    catch (SocketException)
                    {
                        if (ct.IsCancellationRequested) break;
                    }
                    catch (ObjectDisposedException)
                    {
                        break;
                    }
                    catch
                    {
                    }
                }
            })
            {
                IsBackground = true,
                Priority = ThreadPriority.AboveNormal,
                Name = "RawMouseUdpReceiver"
            };
            thread.Start();
            return udp;
        }
        catch
        {
            _rawMousePort = 0;
            _rawMouseToken = 0;
            return null;
        }
    }

    internal static int BuildSendInputs(NativeMethods.INPUT[] buf, int dx, int dy, uint btnFlags, int wheelDelta)
    {
        int n = 0;

        if (dx != 0 || dy != 0)
        {
            buf[n++] = new NativeMethods.INPUT
            {
                type = 0, // INPUT_MOUSE
                mi = new NativeMethods.MOUSEINPUT
                {
                    dx = dx,
                    dy = dy,
                    dwFlags = NativeMethods.MOUSEEVENTF_MOVE
                }
            };
        }

        if (btnFlags != 0)
        {
            uint simpleFlags = 0;
            if ((btnFlags & NativeMethods.RI_MOUSE_LEFT_BUTTON_DOWN) != 0) simpleFlags |= NativeMethods.MOUSEEVENTF_LEFTDOWN;
            if ((btnFlags & NativeMethods.RI_MOUSE_LEFT_BUTTON_UP) != 0) simpleFlags |= NativeMethods.MOUSEEVENTF_LEFTUP;
            if ((btnFlags & NativeMethods.RI_MOUSE_RIGHT_BUTTON_DOWN) != 0) simpleFlags |= NativeMethods.MOUSEEVENTF_RIGHTDOWN;
            if ((btnFlags & NativeMethods.RI_MOUSE_RIGHT_BUTTON_UP) != 0) simpleFlags |= NativeMethods.MOUSEEVENTF_RIGHTUP;
            if ((btnFlags & NativeMethods.RI_MOUSE_MIDDLE_BUTTON_DOWN) != 0) simpleFlags |= NativeMethods.MOUSEEVENTF_MIDDLEDOWN;
            if ((btnFlags & NativeMethods.RI_MOUSE_MIDDLE_BUTTON_UP) != 0) simpleFlags |= NativeMethods.MOUSEEVENTF_MIDDLEUP;

            if (simpleFlags != 0 && n < buf.Length)
            {
                buf[n++] = new NativeMethods.INPUT
                {
                    type = 0,
                    mi = new NativeMethods.MOUSEINPUT { dwFlags = simpleFlags }
                };
            }

            if ((btnFlags & NativeMethods.RI_MOUSE_BUTTON_4_DOWN) != 0 && n < buf.Length)
                buf[n++] = new NativeMethods.INPUT { type = 0, mi = new NativeMethods.MOUSEINPUT { dwFlags = NativeMethods.MOUSEEVENTF_XDOWN, mouseData = 1 } };
            if ((btnFlags & NativeMethods.RI_MOUSE_BUTTON_4_UP) != 0 && n < buf.Length)
                buf[n++] = new NativeMethods.INPUT { type = 0, mi = new NativeMethods.MOUSEINPUT { dwFlags = NativeMethods.MOUSEEVENTF_XUP, mouseData = 1 } };
            if ((btnFlags & NativeMethods.RI_MOUSE_BUTTON_5_DOWN) != 0 && n < buf.Length)
                buf[n++] = new NativeMethods.INPUT { type = 0, mi = new NativeMethods.MOUSEINPUT { dwFlags = NativeMethods.MOUSEEVENTF_XDOWN, mouseData = 2 } };
            if ((btnFlags & NativeMethods.RI_MOUSE_BUTTON_5_UP) != 0 && n < buf.Length)
                buf[n++] = new NativeMethods.INPUT { type = 0, mi = new NativeMethods.MOUSEINPUT { dwFlags = NativeMethods.MOUSEEVENTF_XUP, mouseData = 2 } };

            if ((btnFlags & NativeMethods.RI_MOUSE_WHEEL) != 0 && wheelDelta != 0 && n < buf.Length)
            {
                buf[n++] = new NativeMethods.INPUT
                {
                    type = 0,
                    mi = new NativeMethods.MOUSEINPUT
                    {
                        dwFlags = NativeMethods.MOUSEEVENTF_WHEEL,
                        mouseData = unchecked((uint)wheelDelta)
                    }
                };
            }
        }

        return n;
    }

    public static bool TryGetRawMouseEndpoint(uint childSessionId, out int port, out uint token, int timeoutMs = 400)
    {
        port = 0;
        token = 0;
        if (!TrySendCommand(childSessionId, "RAW_MOUSE_ENDPOINT", out var resp, timeoutMs))
            return false;
        var parts = resp.Split('|');
        return parts.Length >= 3 && int.TryParse(parts[1], out port) && uint.TryParse(parts[2], out token) && port > 0 && token != 0;
    }

    private static readonly RunnerProcess Runner = new();


    private static string CloseAllAppsInCurrentSession(uint mySessionId)
    {
        CancelAutoEnterGame();
        var result = Runner.Stop(force: false, waitMs: 12000);
        if (Runner.Active) return "ERR|任务仍在停止，暂不关闭游戏";

        // Leave an unresponsive game open for manual intervention.
        ReleaseAllHeldInputsInCurrentSession();
        var games = SystemEnvironment.FindProcessesInSession("PetitPlanet", mySessionId);
        try
        {
            if (games.Count > 1) return "ERR|分身内存在多个游戏进程，请手动处理";
            foreach (var game in games)
            {
                if (game.HasExited) continue;
                game.CloseMainWindow();
                if (!game.WaitForExit(7500))
                    return "ERR|游戏未正常退出，请检查分身内的确认弹窗";
            }
            return $"OK|{result}|GAME_CLOSED={games.Count}";
        }
        catch (Exception ex) { return "ERR|" + ex.Message; }
        finally
        {
            foreach (var game in games) game.Dispose();
        }
    }

    private static void ReleaseAllHeldInputsInCurrentSession()
    {
        try
        {
            // Release common gameplay keys: W, A, S, D, Shift, LShift, RShift, Ctrl, Alt, Space, Z, E, F
            byte[] keys = { 0x57, 0x41, 0x53, 0x44, 0x10, 0xA0, 0xA1, 0x11, 0x12, 0x20, 0x5A, 0x45, 0x46 };
            foreach (byte vk in keys)
            {
                NativeMethods.keybd_event(vk, 0, NativeMethods.KEYEVENTF_KEYUP, UIntPtr.Zero);
            }
            NativeMethods.mouse_event(NativeMethods.MOUSEEVENTF_LEFTUP, 0, 0, 0, UIntPtr.Zero);
            NativeMethods.mouse_event(NativeMethods.MOUSEEVENTF_RIGHTUP, 0, 0, 0, UIntPtr.Zero);
            NativeMethods.mouse_event(NativeMethods.MOUSEEVENTF_MIDDLEUP, 0, 0, 0, UIntPtr.Zero);

            var gameHwnd = FindGameWindow();
            if (gameHwnd != IntPtr.Zero)
            {
                NativeMethods.PostMessageW(gameHwnd, NativeMethods.WM_LBUTTONUP, IntPtr.Zero, IntPtr.Zero);
            }
        }
        catch { }
    }

    private static ChildCursorState QueryCursorState(uint mySessionId)
    {
        bool showing = true;
        var ci = new NativeMethods.CURSORINFO { cbSize = Marshal.SizeOf<NativeMethods.CURSORINFO>() };
        if (NativeMethods.GetCursorInfo(ref ci))
        {
            showing = (ci.flags & NativeMethods.CURSOR_SHOWING) != 0;
        }

        bool clipped = false;
        if (NativeMethods.GetClipCursor(out var rc))
        {
            int sw = NativeMethods.GetSystemMetrics(NativeMethods.SM_CXSCREEN);
            int sh = NativeMethods.GetSystemMetrics(NativeMethods.SM_CYSCREEN);
            int cw = rc.Right - rc.Left;
            int ch = rc.Bottom - rc.Top;
            if (sw > 0 && sh > 0 && cw > 0 && ch > 0 && (cw < sw - 8 || ch < sh - 8))
            {
                clipped = true;
            }
        }

        bool altDown = (NativeMethods.GetAsyncKeyState(NativeMethods.VK_MENU) & 0x8000) != 0;
        string fgKind = GetForegroundKind(mySessionId);
        return new ChildCursorState(showing, clipped, fgKind, altDown);
    }

    private static string GetForegroundKind(uint mySessionId)
    {
        var fg = NativeMethods.GetForegroundWindow();
        if (fg == IntPtr.Zero) return "other";

        if (IsGameWindow(fg)) return "game";

        NativeMethods.GetWindowThreadProcessId(fg, out uint pid);
        if (pid != 0)
        {
            try
            {
                using var proc = Process.GetProcessById((int)pid);
                if ((uint)proc.SessionId == mySessionId)
                {
                    if (proc.ProcessName.Equals("PetitPlanet", StringComparison.OrdinalIgnoreCase))
                        return "game";
                }
            }
            catch
            {
            }
        }
        return "other";
    }

    private static bool IsGameWindow(IntPtr hwnd)
    {
        var cls = new StringBuilder(128);
        var title = new StringBuilder(256);
        NativeMethods.GetClassNameW(hwnd, cls, cls.Capacity);
        NativeMethods.GetWindowTextW(hwnd, title, title.Capacity);
        var c = cls.ToString();
        var t = title.ToString().Trim();
        return (c == "UnityWndClass" || c == "UnrealWindow") &&
               (t.Equals("星布谷地", StringComparison.OrdinalIgnoreCase) ||
                System.Text.RegularExpressions.Regex.IsMatch(t, @"^Petit\s*Planet$"));
    }

    private static bool HasProcess(string name, uint sessionId)
    {
        var list = SystemEnvironment.FindProcessesInSession(name, sessionId);
        bool any = list.Count > 0;
        foreach (var p in list) p.Dispose();
        return any;
    }

    private static string StartAutoEnterGameAsync(int timeoutSec, string cancelFile)
    {
        try
        {
            CancelAutoEnterGame();
            var paths = SystemEnvironment.DetectPaths();
            string pyExe = Path.Combine(paths.RootDir, "python", "python.exe");
            string scriptPath = Path.Combine(paths.RootDir, "desktop_clone", "auto_enter_game.py");
            if (!File.Exists(pyExe) || !File.Exists(scriptPath))
                return "ERR|缺少自动进游戏脚本或 Python 环境";

            string args = string.IsNullOrWhiteSpace(cancelFile)
                ? $"-B -X utf8 -u \"{scriptPath}\" --timeout {timeoutSec}"
                : $"-B -X utf8 -u \"{scriptPath}\" --timeout {timeoutSec} --cancel-file \"{cancelFile}\"";

            var psi = new ProcessStartInfo
            {
                FileName = pyExe,
                Arguments = args,
                WorkingDirectory = paths.RootDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8
            };

            psi.Environment["TIDEKIT_CHILD_SESSION"] = "1";
            var proc = Process.Start(psi);
            if (proc is null)
                return "ERR|启动自动进游戏脚本失败";

            lock (_autoEnterLock)
            {
                _autoEnterProc = proc;
                _autoEnterState = "RUNNING";
                _autoEnterDetail = "WAITING_WINDOW";
            }

            _ = Task.Run(async () =>
            {
                string finalResult = "RESULT|UNKNOWN";
                try
                {
                    var drainErrors = proc.StandardError.BaseStream.CopyToAsync(Stream.Null);
                    while (await proc.StandardOutput.ReadLineAsync() is { } line)
                    {
                        var outLine = line.Trim();
                        if (string.IsNullOrEmpty(outLine)) continue;
                        if (outLine.StartsWith("PROGRESS|", StringComparison.Ordinal))
                        {
                            lock (_autoEnterLock)
                            {
                                if (ReferenceEquals(_autoEnterProc, proc)) _autoEnterDetail = outLine;
                            }
                        }
                        else if (outLine.StartsWith("RESULT|", StringComparison.Ordinal))
                        {
                            finalResult = outLine;
                        }
                    }
                    await proc.WaitForExitAsync();
                    await drainErrors;
                }
                catch (Exception ex)
                {
                    finalResult = $"RESULT|ERROR|{ex.Message}";
                }
                finally
                {
                    lock (_autoEnterLock)
                    {
                        if (ReferenceEquals(_autoEnterProc, proc))
                        {
                            _autoEnterState = "DONE";
                            _autoEnterDetail = finalResult;
                            _autoEnterProc = null;
                        }
                    }
                    try { proc.Dispose(); } catch { }
                }
            });

            return "OK|STARTED";
        }
        catch (Exception ex)
        {
            return $"ERR|{ex.Message}";
        }
    }

    private static void CancelAutoEnterGame()
    {
        Process? proc;
        lock (_autoEnterLock)
        {
            proc = _autoEnterProc;
            _autoEnterProc = null;
            if (_autoEnterState == "RUNNING")
            {
                _autoEnterState = "DONE";
                _autoEnterDetail = "RESULT|CANCELLED";
            }
        }
        if (proc is not null)
        {
            // The reader owns disposal and drains both streams until EOF.
            try { if (!proc.HasExited) proc.Kill(); } catch { }
        }
    }

    private static string NormalizeGameWindow(int targetW, int targetH)
    {
        var hwnd = FindGameWindow();
        if (hwnd == IntPtr.Zero) return "ERR|未找到星布谷地游戏窗口";
        try
        {
            if (NativeMethods.IsIconic(hwnd))
                NativeMethods.ShowWindow(hwnd, NativeMethods.SW_RESTORE);

            long style = NativeMethods.GetWindowLongPtr(hwnd, NativeMethods.GWL_STYLE).ToInt64();
            long borderMask = NativeMethods.WS_CAPTION | NativeMethods.WS_THICKFRAME |
                              NativeMethods.WS_MINIMIZEBOX | NativeMethods.WS_MAXIMIZEBOX |
                              NativeMethods.WS_SYSMENU | NativeMethods.WS_BORDER;
            long borderlessStyle = style & ~borderMask;
            if (borderlessStyle != style)
            {
                NativeMethods.SetWindowLongPtr(hwnd, NativeMethods.GWL_STYLE, new IntPtr(borderlessStyle));
            }

            int screenW = NativeMethods.GetSystemMetrics(NativeMethods.SM_CXSCREEN);
            int screenH = NativeMethods.GetSystemMetrics(NativeMethods.SM_CYSCREEN);
            int x = screenW > targetW ? (screenW - targetW) / 2 : 0;
            int y = screenH > targetH ? (screenH - targetH) / 2 : 0;

            NativeMethods.SetWindowPos(
                hwnd,
                IntPtr.Zero,
                x,
                y,
                targetW,
                targetH,
                NativeMethods.SWP_FRAMECHANGED | NativeMethods.SWP_SHOWWINDOW | NativeMethods.SWP_NOOWNERZORDER);
            ActivateWindowReliably(hwnd);

            int cw = targetW, ch = targetH;
            if (NativeMethods.GetClientRect(hwnd, out var crc))
            {
                cw = Math.Max(0, crc.Right - crc.Left);
                ch = Math.Max(0, crc.Bottom - crc.Top);
            }
            return $"OK|{cw}|{ch}|{screenW}|{screenH}";
        }
        catch (Exception ex)
        {
            return "ERR|" + ex.Message;
        }
    }

    private static IntPtr FindGameWindow()
    {
        IntPtr found = IntPtr.Zero;
        NativeMethods.EnumWindows((hwnd, _) =>
        {
            if (!NativeMethods.IsWindowVisible(hwnd)) return true;
            if (IsGameWindow(hwnd))
            {
                found = hwnd;
                return false;
            }
            return true;
        }, IntPtr.Zero);
        return found;
    }

    private static bool ActivateWindowReliably(IntPtr targetHwnd)
    {
        if (targetHwnd == IntPtr.Zero) return false;
        if (NativeMethods.IsIconic(targetHwnd))
            NativeMethods.ShowWindow(targetHwnd, NativeMethods.SW_RESTORE);

        if (NativeMethods.GetForegroundWindow() == targetHwnd)
            return true;

        uint curTid = NativeMethods.GetCurrentThreadId();
        var fgHwnd = NativeMethods.GetForegroundWindow();
        uint fgTid = fgHwnd != IntPtr.Zero ? NativeMethods.GetWindowThreadProcessId(fgHwnd, out _) : 0;
        uint targetTid = NativeMethods.GetWindowThreadProcessId(targetHwnd, out _);

        bool attachedFg = false, attachedTarget = false;
        try
        {
            if (fgTid != 0 && fgTid != curTid)
                attachedFg = NativeMethods.AttachThreadInput(curTid, fgTid, true);
            if (targetTid != 0 && targetTid != curTid && targetTid != fgTid)
                attachedTarget = NativeMethods.AttachThreadInput(curTid, targetTid, true);

            NativeMethods.BringWindowToTop(targetHwnd);
            NativeMethods.SetForegroundWindow(targetHwnd);
        }
        finally
        {
            if (attachedTarget) NativeMethods.AttachThreadInput(curTid, targetTid, false);
            if (attachedFg) NativeMethods.AttachThreadInput(curTid, fgTid, false);
        }

        return NativeMethods.GetForegroundWindow() == targetHwnd || NativeMethods.SetForegroundWindow(targetHwnd);
    }

    public static bool TrySendCommand(uint childSessionId, string command, out string response, int timeoutMs = 1500)
    {
        response = string.Empty;
        try
        {
            using var client = new NamedPipeClientStream(".", GetPipeName(childSessionId), PipeDirection.InOut);
            client.Connect(timeoutMs);
            using var writer = new StreamWriter(client, Encoding.UTF8, leaveOpen: true) { AutoFlush = true };
            using var reader = new StreamReader(client, Encoding.UTF8, leaveOpen: true);
            writer.WriteLine(command);
            using var deadline = new CancellationTokenSource(timeoutMs);
            response = reader.ReadLineAsync(deadline.Token).AsTask().GetAwaiter().GetResult() ?? string.Empty;
            return response.StartsWith("OK|", StringComparison.Ordinal);
        }
        catch (Exception ex)
        {
            response = ex.Message;
            return false;
        }
    }

    public static bool TryQueryGameWindowSize(uint childSessionId, out int width, out int height, int timeoutMs = 400)
    {
        width = 0;
        height = 0;
        if (!TrySendCommand(childSessionId, "GAME_RECT", out var resp, timeoutMs))
            return false;
        var parts = resp.Split('|');
        return parts.Length >= 3 && int.TryParse(parts[1], out width) && int.TryParse(parts[2], out height) && width > 0 && height > 0;
    }

    public static bool TryQueryCursorState(uint childSessionId, out ChildCursorState state, int timeoutMs = 120)
    {
        state = default;
        if (!TrySendCommand(childSessionId, "CURSOR_STATE", out var resp, timeoutMs))
            return false;
        var parts = resp.Split('|');
        if (parts.Length < 5) return false;
        state = new ChildCursorState(
            CursorShowing: parts[1] == "1",
            CursorClipped: parts[2] == "1",
            ForegroundKind: parts[3],
            AltDown: parts[4] == "1");
        return true;
    }
}
