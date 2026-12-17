using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Principal;
using System.Text;
using System.Text.Json;
using Microsoft.Win32;

namespace StarryCoastSuite;

internal sealed record AppPaths(
    string RootDir,
    string? PetitPlanetExe,
    string? LauncherExe
);

internal sealed record EnvironmentCheckResult(
    bool Ready,
    List<string> Notes,
    string? ErrorMessage
);

internal static class SystemEnvironment
{
    public static bool IsRunningInRemoteOrChildSession()
    {
        return NativeMethods.GetSystemMetrics(NativeMethods.SM_REMOTESESSION) != 0;
    }

    public static uint GetCurrentSessionId()
    {
        return (uint)Process.GetCurrentProcess().SessionId;
    }

    public static uint? TryGetChildSessionId()
    {
        if (NativeMethods.WTSGetChildSessionId(out var sid) && sid != 0xFFFFFFFF && sid != 0)
            return sid;
        return null;
    }

    public static EnvironmentCheckResult EnsureChildSessionReady()
    {
        var notes = new List<string>();

        // 1. Ensure TermService is running
        if (!EnsureTermServiceRunning(out var svcNote))
        {
            return new EnvironmentCheckResult(false, notes, $"远程桌面服务 (TermService) 启动失败：{svcNote}");
        }
        notes.Add(svcNote);

        // 2. Enable official Windows Child Sessions API
        bool enabled = false;
        if (!NativeMethods.WTSIsChildSessionsEnabled(out enabled) || !enabled)
        {
            if (!NativeMethods.WTSEnableChildSessions(true))
            {
                var err = Marshal.GetLastWin32Error();
                return new EnvironmentCheckResult(false, notes, $"WTSEnableChildSessions 启用失败（Win32 错误 {err}），请确认以管理员身份运行。");
            }
            notes.Add("已启用 Windows Child Sessions（桌面分身接口）");
        }
        else
        {
            notes.Add("Windows Child Sessions 已就绪");
        }

        // 3. Official Microsoft RDP setting: keep rendering & GUI automation active when minimized
        try
        {
            using (var hkcu = Registry.CurrentUser.CreateSubKey(@"Software\Microsoft\Terminal Server Client"))
            {
                hkcu?.SetValue("RemoteDesktop_SuppressWhenMinimized", 2, RegistryValueKind.DWord);
            }
            using (var hklm = Registry.LocalMachine.CreateSubKey(@"SOFTWARE\Microsoft\Terminal Server Client"))
            {
                hklm?.SetValue("RemoteDesktop_SuppressWhenMinimized", 2, RegistryValueKind.DWord);
            }
            notes.Add("已配置最小化持续渲染（SuppressWhenMinimized=2）");
        }
        catch (Exception ex)
        {
            notes.Add($"配置最小化渲染参数跳过：{ex.Message}");
        }

        // 4. Official Microsoft Policy: prefer physical hardware GPU (e.g. RTX 4060) in RDP/Child sessions
        try
        {
            using var tsPol = Registry.LocalMachine.CreateSubKey(@"SOFTWARE\Policies\Microsoft\Windows NT\Terminal Services");
            tsPol?.SetValue("bEnumerateHWBeforeSW", 1, RegistryValueKind.DWord);
            notes.Add("已启用分身硬件显卡加速（bEnumerateHWBeforeSW=1）");
        }
        catch (Exception ex)
        {
            notes.Add($"配置硬件显卡策略跳过：{ex.Message}");
        }

        // Automatic Restart Sign-On affects the whole computer. Only change it on request.
        if (!Environment.GetCommandLineArgs().Contains("--disable-arso", StringComparer.OrdinalIgnoreCase))
            return new EnvironmentCheckResult(true, notes, null);

        try
        {
            using var sysPol = Registry.LocalMachine.CreateSubKey(@"SOFTWARE\Microsoft\Windows\CurrentVersion\Policies\System");
            sysPol?.SetValue("DisableAutomaticRestartSignOn", 1, RegistryValueKind.DWord);
            var userSid = WindowsIdentity.GetCurrent().User?.Value;
            if (!string.IsNullOrWhiteSpace(userSid))
            {
                using var userArso = Registry.LocalMachine.CreateSubKey($@"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon\UserARSO\{userSid}");
                userArso?.SetValue("OptOut", 1, RegistryValueKind.DWord);
            }
            notes.Add("已关闭重启自动预登录 ARSO（防止更新重启后分身提示密码错误）");
        }
        catch (Exception ex)
        {
            notes.Add($"配置 ARSO 策略跳过：{ex.Message}");
        }

        return new EnvironmentCheckResult(true, notes, null);
    }

    private static bool EnsureTermServiceRunning(out string message)
    {
        var scm = NativeMethods.OpenSCManagerW(null, null, NativeMethods.SC_MANAGER_CONNECT);
        if (scm == IntPtr.Zero)
        {
            message = $"OpenSCManager 失败 ({Marshal.GetLastWin32Error()})";
            return false;
        }
        try
        {
            var svc = NativeMethods.OpenServiceW(scm, "TermService", NativeMethods.SERVICE_QUERY_STATUS | NativeMethods.SERVICE_START);
            if (svc == IntPtr.Zero)
            {
                message = $"未找到 TermService ({Marshal.GetLastWin32Error()})";
                return false;
            }
            try
            {
                if (NativeMethods.QueryServiceStatus(svc, out var status) && status.dwCurrentState == NativeMethods.SERVICE_RUNNING)
                {
                    message = "TermService 运行正常";
                    return true;
                }
                if (!NativeMethods.StartServiceW(svc, 0, null))
                {
                    var err = Marshal.GetLastWin32Error();
                    if (err != 1056) // ERROR_SERVICE_ALREADY_RUNNING
                    {
                        message = $"StartService 失败 ({err})";
                        return false;
                    }
                }
                var deadline = DateTime.UtcNow.AddSeconds(8);
                while (DateTime.UtcNow < deadline)
                {
                    Thread.Sleep(200);
                    if (NativeMethods.QueryServiceStatus(svc, out status) && status.dwCurrentState == NativeMethods.SERVICE_RUNNING)
                    {
                        message = "已启动 TermService";
                        return true;
                    }
                }
                message = "等待 TermService 启动超时";
                return false;
            }
            finally
            {
                NativeMethods.CloseServiceHandle(svc);
            }
        }
        finally
        {
            NativeMethods.CloseServiceHandle(scm);
        }
    }

    public static AppPaths DetectPaths()
    {
        var root = new DirectoryInfo(AppContext.BaseDirectory);
        while (root != null && !File.Exists(Path.Combine(root.FullName, "agent", "standalone_runner.py")))
            root = root.Parent;
        var suiteRoot = root?.FullName ?? AppContext.BaseDirectory;
        string? petitExe = null;
        string? launcherExe = null;

        try
        {
            using var gameKey = Registry.CurrentUser.OpenSubKey(@"Software\miHoYo\HYP\1_1\hyg_cn");
            var gameDir = gameKey?.GetValue("GameInstallPath") as string;
            if (!string.IsNullOrWhiteSpace(gameDir))
            {
                var candidate = Path.Combine(gameDir, "PetitPlanet.exe");
                if (File.Exists(candidate))
                    petitExe = candidate;
            }
        }
        catch { }

        try
        {
            using var hypKey = Registry.CurrentUser.OpenSubKey(@"Software\miHoYo\HYP\1_1");
            var hypDir = hypKey?.GetValue("InstallPath") as string;
            if (!string.IsNullOrWhiteSpace(hypDir))
            {
                var candidate = Path.Combine(hypDir, "launcher.exe");
                if (File.Exists(candidate))
                    launcherExe = candidate;
            }
        }
        catch { }
        return new AppPaths(suiteRoot, petitExe, launcherExe);
    }

    public static bool TryLaunchInSessionViaExplorerToken(
        uint targetSessionId,
        string exePath,
        string arguments,
        string workingDirectory,
        bool useElevatedLinkedToken,
        Dictionary<string, string>? extraEnv,
        out uint spawnedPid,
        out string error)
    {
        spawnedPid = 0;
        error = string.Empty;

        NativeMethods.EnablePrivilege("SeDebugPrivilege");
        NativeMethods.EnablePrivilege("SeImpersonatePrivilege");

        Process? anchorProc = null;
        foreach (var name in new[] { "explorer", "sihost", "ctfmon" })
        {
            anchorProc = Process.GetProcessesByName(name)
                .FirstOrDefault(p =>
                {
                    try { return (uint)p.SessionId == targetSessionId; }
                    catch { return false; }
                });
            if (anchorProc is not null) break;
        }

        if (anchorProc is null)
        {
            error = $"尚未在分身会话 Session {targetSessionId} 中检测到桌面进程（explorer.exe），请稍等桌面加载完成再试。";
            return false;
        }

        IntPtr hProc = IntPtr.Zero;
        IntPtr hToken = IntPtr.Zero;
        IntPtr hLinkedToken = IntPtr.Zero;
        IntPtr hDupToken = IntPtr.Zero;
        IntPtr pEnvBlock = IntPtr.Zero;
        IntPtr pCustomEnv = IntPtr.Zero;

        try
        {
            hProc = NativeMethods.OpenProcess(NativeMethods.PROCESS_QUERY_INFORMATION, false, (uint)anchorProc.Id);
            if (hProc == IntPtr.Zero)
            {
                error = $"无法打开分身桌面进程（错误 {Marshal.GetLastWin32Error()}）。";
                return false;
            }

            if (!NativeMethods.OpenProcessToken(hProc, NativeMethods.TOKEN_DUPLICATE | NativeMethods.TOKEN_QUERY, out hToken))
            {
                error = $"无法获取分身会话令牌（错误 {Marshal.GetLastWin32Error()}）。";
                return false;
            }

            IntPtr sourceToken = hToken;
            if (useElevatedLinkedToken)
            {
                int size = Marshal.SizeOf<NativeMethods.TOKEN_LINKED_TOKEN>();
                IntPtr pLinked = Marshal.AllocHGlobal(size);
                try
                {
                    if (NativeMethods.GetTokenInformation(hToken, NativeMethods.TokenLinkedToken, pLinked, size, out _))
                    {
                        var linked = Marshal.PtrToStructure<NativeMethods.TOKEN_LINKED_TOKEN>(pLinked);
                        if (linked.LinkedToken != IntPtr.Zero)
                        {
                            hLinkedToken = linked.LinkedToken;
                            sourceToken = hLinkedToken;
                        }
                    }
                }
                finally
                {
                    Marshal.FreeHGlobal(pLinked);
                }
            }

            if (!NativeMethods.DuplicateTokenEx(
                sourceToken,
                NativeMethods.TOKEN_ALL_ACCESS,
                IntPtr.Zero,
                NativeMethods.SecurityImpersonation,
                NativeMethods.TokenPrimary,
                out hDupToken))
            {
                error = $"无法复制分身会话令牌（错误 {Marshal.GetLastWin32Error()}）。";
                return false;
            }

            // Build environment block for target user + extra env vars (STARRY_CHILD_SESSION=1)
            IntPtr envPtr = IntPtr.Zero;
            uint creationFlags = NativeMethods.NORMAL_PRIORITY_CLASS;
            if (NativeMethods.CreateEnvironmentBlock(out pEnvBlock, hDupToken, false))
            {
                if (extraEnv is { Count: > 0 })
                {
                    pCustomEnv = BuildMergedEnvironmentBlock(pEnvBlock, extraEnv);
                    envPtr = pCustomEnv;
                }
                else
                {
                    envPtr = pEnvBlock;
                }
                creationFlags |= NativeMethods.CREATE_UNICODE_ENVIRONMENT;
            }

            var si = new NativeMethods.STARTUPINFO
            {
                cb = Marshal.SizeOf<NativeMethods.STARTUPINFO>(),
                lpDesktop = @"winsta0\default",
                dwFlags = NativeMethods.STARTF_USESHOWWINDOW,
                wShowWindow = NativeMethods.SW_SHOWNORMAL
            };

            string cmdLine = string.IsNullOrWhiteSpace(arguments)
                ? $"\"{exePath}\""
                : $"\"{exePath}\" {arguments}";

            if (!NativeMethods.CreateProcessWithTokenW(
                hDupToken,
                0,
                exePath,
                cmdLine,
                creationFlags,
                envPtr,
                workingDirectory,
                ref si,
                out var pi))
            {
                var err = Marshal.GetLastWin32Error();
                error = $"CreateProcessWithTokenW 启动失败（错误 {err}）。";
                return false;
            }

            spawnedPid = pi.dwProcessId;
            NativeMethods.CloseHandle(pi.hThread);
            NativeMethods.CloseHandle(pi.hProcess);

            // Verify spawned process actually landed in targetSessionId
            if (NativeMethods.ProcessIdToSessionId(spawnedPid, out var actualSid) && actualSid != targetSessionId)
            {
                error = $"进程已启动但位于 Session {actualSid} 而非目标 Session {targetSessionId}。";
                return false;
            }

            return true;
        }
        finally
        {
            if (pCustomEnv != IntPtr.Zero) Marshal.FreeHGlobal(pCustomEnv);
            if (pEnvBlock != IntPtr.Zero) NativeMethods.DestroyEnvironmentBlock(pEnvBlock);
            if (hDupToken != IntPtr.Zero) NativeMethods.CloseHandle(hDupToken);
            if (hLinkedToken != IntPtr.Zero) NativeMethods.CloseHandle(hLinkedToken);
            if (hToken != IntPtr.Zero) NativeMethods.CloseHandle(hToken);
            if (hProc != IntPtr.Zero) NativeMethods.CloseHandle(hProc);
            anchorProc.Dispose();
        }
    }

    private static IntPtr BuildMergedEnvironmentBlock(IntPtr baseEnvBlock, Dictionary<string, string> overrides)
    {
        var map = new SortedDictionary<string, string>(StringComparer.OrdinalIgnoreCase);

        // Parse existing double-null-terminated Unicode environment block
        int offset = 0;
        while (true)
        {
            var entry = Marshal.PtrToStringUni(IntPtr.Add(baseEnvBlock, offset));
            if (string.IsNullOrEmpty(entry))
                break;
            offset += (entry.Length + 1) * 2;
            int eq = entry.IndexOf('=');
            if (eq > 0)
            {
                map[entry[..eq]] = entry[(eq + 1)..];
            }
        }

        foreach (var kv in overrides)
        {
            map[kv.Key] = kv.Value;
        }

        var sb = new StringBuilder();
        foreach (var kv in map)
        {
            sb.Append(kv.Key).Append('=').Append(kv.Value).Append('\0');
        }
        sb.Append('\0');

        byte[] bytes = Encoding.Unicode.GetBytes(sb.ToString());
        IntPtr ptr = Marshal.AllocHGlobal(bytes.Length);
        Marshal.Copy(bytes, 0, ptr, bytes.Length);
        return ptr;
    }

    public static List<Process> FindProcessesInSession(string processName, uint sessionId)
    {
        var result = new List<Process>();
        foreach (var p in Process.GetProcessesByName(processName))
        {
            try
            {
                if ((uint)p.SessionId == sessionId)
                    result.Add(p);
                else
                    p.Dispose();
            }
            catch
            {
                p.Dispose();
            }
        }
        return result;
    }

    public static bool HasAnyProcessInSession(uint sessionId, params string[] processNames)
    {
        foreach (var name in processNames)
        {
            var list = FindProcessesInSession(name, sessionId);
            bool any = list.Count > 0;
            foreach (var p in list) p.Dispose();
            if (any) return true;
        }
        return false;
    }

    public static NativeMethods.WTS_CONNECTSTATE_CLASS? QuerySessionConnectState(uint sessionId)
    {
        if (!NativeMethods.WTSQuerySessionInformationW(
                NativeMethods.WTS_CURRENT_SERVER_HANDLE,
                (int)sessionId,
                NativeMethods.WTS_INFO_CLASS.WTSConnectState,
                out var buf,
                out uint bytes) || buf == IntPtr.Zero || bytes < 4)
        {
            return null;
        }
        try
        {
            return (NativeMethods.WTS_CONNECTSTATE_CLASS)Marshal.ReadInt32(buf);
        }
        finally
        {
            NativeMethods.WTSFreeMemory(buf);
        }
    }

    private static readonly (string ProcName, string DisplayName)[] KnownHost3DGames =
    {
        ("ZenlessZoneZero", "绝区零 (ZenlessZoneZero)"),
        ("YuanShen", "原神 (YuanShen)"),
        ("GenshinImpact", "原神 (GenshinImpact)"),
        ("StarRail", "崩坏：星穹铁道 (StarRail)"),
        ("Client-Win64-Shipping", "鸣潮 / UE 游戏"),
        ("Wuthering Waves", "鸣潮"),
        ("Endfield", "明日方舟：终末地"),
        ("DeltaForceClient-Win64-Shipping", "三角洲行动"),
        ("NarakaBladepoint", "永劫无间"),
        ("VALORANT-Win64-Shipping", "无畏契约 (VALORANT)"),
        ("League of Legends", "英雄联盟"),
        ("CrossFire", "穿越火线"),
        ("TslGame", "绝地求生 (PUBG)"),
        ("cs2", "CS2"),
        ("dota2", "Dota 2"),
        ("b1-Win64-Shipping", "黑神话：悟空"),
        ("Cyberpunk2077", "赛博朋克 2077"),
        ("eldenring", "艾尔登法环"),
        ("MonsterHunterWilds", "怪物猎人：荒野"),
        ("BH3", "崩坏3"),
        ("PetitPlanet", "星布谷地（主桌面）"),
        ("SGuard64", "腾讯 ACE 保护游戏"),
        ("ACE-Tray", "腾讯 ACE 保护游戏")
    };

    public static List<string> FindActiveHostGames()
    {
        var found = new List<string>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        uint hostSid = GetCurrentSessionId();
        foreach (var (procName, label) in KnownHost3DGames)
        {
            if (seen.Contains(label)) continue;
            var list = FindProcessesInSession(procName, hostSid);
            bool any = list.Count > 0;
            foreach (var p in list) p.Dispose();
            if (any)
            {
                seen.Add(label);
                found.Add(label);
            }
        }
        return found;
    }

}
