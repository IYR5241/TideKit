using System.Diagnostics;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Win32;

namespace StarryCoastSuite;

internal enum ChildGraphicsQualityMode
{
    Low = 0,
    Middle = 1,
    KeepMain = 2,
}

internal sealed class ChildGameProfileSettings
{
    public string QualityMode { get; set; } = "low";
    public bool AutoGpuIsolation { get; set; } = true;
}

internal sealed class MainDesktopProfileBackup
{
    public bool Active { get; set; }
    public string CreatedUtc { get; set; } = "";
    public string RestoredUtc { get; set; } = "";
    public string PetitPlanetExe { get; set; } = "";
    public string AppliedQualityMode { get; set; } = "";
    public bool AppliedGpuIsolation { get; set; }
    public bool HadGeneralLocalData22 { get; set; }
    public string OriginalGeneralLocalData22Base64 { get; set; } = "";
    public string OriginalGraphicsItemsJson { get; set; } = "[]";
    public bool HadUnityGraphicsQuality { get; set; }
    public int OriginalUnityGraphicsQuality { get; set; }
    public Dictionary<string, int> OriginalScreenValues { get; set; } = new();
    public bool HadGpuPreference { get; set; }
    public string OriginalGpuPreference { get; set; } = "";
    public bool GpuPreferenceRestoredEarly { get; set; }
}

internal sealed record ProfileOperationResult(bool Applied, string Message);

/// <summary>
/// Isolates 《星布谷地》(Petit Planet) graphics quality, window/fullscreen resolution, and Windows GPU
/// preference between the Child Session (Low graphics + 1280×720 + iGPU power-saving) and the Main Desktop
/// (user's original High/VeryHigh/Custom graphics + native resolution + dGPU/default).
///
/// Backups are persisted atomically to <c>config\main_desktop_graphics_backup.json</c> so even an abrupt
/// power cut or kill is automatically recovered on the next logon/launch.
/// </summary>
internal sealed class ChildGameProfileManager
{
    public const string DefaultGameRegSubKey = @"Software\miHoYo\星布谷地";
    public const string DefaultGpuPrefRegSubKey = @"Software\Microsoft\DirectX\UserGpuPreferences";
    public const string GeneralLocalData22ValueName = "GeneralLocalData_22_v1_h417940457";
    public const string UnityQualityValueName = "UnityGraphicsQuality_h1669003810";

    // Verified from EGradeEnum (Low=0, Middle=1, High=2, VeryHigh=3, Custom=4) with 0x40000000 enum flag.
    public const int GradeFlagBase = 0x40000000; // 1073741824
    public const int GradeLowValue = GradeFlagBase | 0;    // 1073741824
    public const int GradeMiddleValue = GradeFlagBase | 1; // 1073741825

    private static readonly string[] ScreenManagerIntKeys =
    {
        "Screenmanager Fullscreen mode_h3630240806",
        "Screenmanager Resolution Width_h182942802",
        "Screenmanager Resolution Height_h2627697771",
        "Screenmanager Resolution Window Width_h2524650974",
        "Screenmanager Resolution Window Height_h1684712807",
        "Screenmanager Resolution Use Native_h1405027254",
    };

    private static readonly JsonSerializerOptions PrettyJsonOpts = new(JsonSerializerOptions.Default)
    {
        WriteIndented = true,
        Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
    };

    private readonly object _sync = new();
    private readonly string _configDir;
    private readonly string _settingsPath;
    private readonly string _backupPath;
    private readonly string _gameRegSubKey;
    private readonly string _gpuPrefRegSubKey;

    private ChildGameProfileSettings _settings;
    private bool _earlyGpuRestoredMem;

    public ChildGameProfileManager(
        string maaRootDir,
        string gameRegSubKey = DefaultGameRegSubKey,
        string gpuPrefRegSubKey = DefaultGpuPrefRegSubKey)
    {
        _configDir = Path.Combine(maaRootDir, "config");
        Directory.CreateDirectory(_configDir);
        _settingsPath = Path.Combine(_configDir, "child_game_profile.json");
        _backupPath = Path.Combine(_configDir, "main_desktop_graphics_backup.json");
        _gameRegSubKey = gameRegSubKey;
        _gpuPrefRegSubKey = gpuPrefRegSubKey;
        _settings = LoadSettings();
    }

    public string SettingsPath => _settingsPath;
    public string BackupPath => _backupPath;

    public ChildGraphicsQualityMode QualityMode
    {
        get
        {
            lock (_sync)
            {
                return ParseQualityMode(_settings.QualityMode);
            }
        }
    }

    public bool AutoGpuIsolation
    {
        get
        {
            lock (_sync)
            {
                return _settings.AutoGpuIsolation;
            }
        }
    }

    public bool HasActiveBackup
    {
        get
        {
            lock (_sync)
            {
                var b = ReadBackupLocked();
                return b is not null && b.Active;
            }
        }
    }

    public bool NeedsEarlyGpuRestore
    {
        get
        {
            lock (_sync)
            {
                if (_earlyGpuRestoredMem) return false;
                var b = ReadBackupLocked();
                if (b is null || !b.Active || !b.AppliedGpuIsolation || b.GpuPreferenceRestoredEarly)
                {
                    _earlyGpuRestoredMem = true;
                    return false;
                }
                return !string.IsNullOrWhiteSpace(b.PetitPlanetExe);
            }
        }
    }

    public void SetQualityMode(ChildGraphicsQualityMode mode)
    {
        lock (_sync)
        {
            _settings.QualityMode = FormatQualityModeKey(mode);
            SaveSettingsLocked();
        }
    }

    public void SetAutoGpuIsolation(bool enabled)
    {
        lock (_sync)
        {
            _settings.AutoGpuIsolation = enabled;
            SaveSettingsLocked();
        }
    }

    public static string FormatQualityModeLabel(ChildGraphicsQualityMode mode) => mode switch
    {
        ChildGraphicsQualityMode.Low => "低画质省电（推荐）",
        ChildGraphicsQualityMode.Middle => "中画质",
        _ => "跟随主桌面（不切换）",
    };

    public static bool IsGraphicsSettingKey(int key)
    {
        // Verified from miHoYo.HYG.ESettingEntryType:
        //   1 = GraphicsSwitch, 2 = GraphicsGrade, 3..38 = custom graphics sub-items (DOF/FPS/Shadow/AA/DLSS/etc.)
        //   401 = DisplayMode, 402 = StreetMarketCrowdDensity, 403 = FullScreen, 404 = MainLandCrowdDensity
        return (key >= 1 && key <= 38) || (key >= 401 && key <= 404);
    }

    /// <summary>
    /// Snapshots the Main Desktop's current graphics + resolution + GPU preference (only when no active
    /// un-restored backup exists) and applies the configured Child Session profile right before launching
    /// PetitPlanet.exe inside the Child Session.
    /// </summary>
    public ProfileOperationResult PrepareForChildLaunch(
        uint childSessionId,
        string? petitPlanetExe,
        bool checkProcesses = true)
    {
        lock (_sync)
        {
            var mode = ParseQualityMode(_settings.QualityMode);
            bool isolateGpu = _settings.AutoGpuIsolation && !string.IsNullOrWhiteSpace(petitPlanetExe);
            bool isolateGraphics = mode != ChildGraphicsQualityMode.KeepMain;

            if (!isolateGraphics && !isolateGpu)
            {
                return new ProfileOperationResult(false, "分身画质与显卡隔离均已关闭，保持主桌面当前设置启动。");
            }

            if (checkProcesses && IsPetitPlanetRunningOnMainDesktop(childSessionId))
            {
                return new ProfileOperationResult(false, "检测到主桌面正在运行《星布谷地》，为保护主桌面画质暂不覆写注册表。");
            }

            try
            {
                var existingBackup = ReadBackupLocked();
                MainDesktopProfileBackup backup;
                if (existingBackup is not null && existingBackup.Active)
                {
                    // Never clobber an active Main Desktop backup with already-swapped Child Session values!
                    backup = existingBackup;
                }
                else
                {
                    backup = CaptureMainDesktopSnapshotLocked(petitPlanetExe ?? "");
                    backup.Active = true;
                    backup.CreatedUtc = DateTime.UtcNow.ToString("O");
                    backup.RestoredUtc = "";
                }

                backup.AppliedQualityMode = FormatQualityModeKey(mode);
                backup.AppliedGpuIsolation = backup.AppliedGpuIsolation || isolateGpu;
                if (isolateGpu)
                {
                    backup.GpuPreferenceRestoredEarly = false;
                    _earlyGpuRestoredMem = false;
                }
                if (!string.IsNullOrWhiteSpace(petitPlanetExe))
                    backup.PetitPlanetExe = petitPlanetExe;

                WriteBackupLocked(backup);

                var appliedParts = new List<string>();
                if (isolateGraphics)
                {
                    ApplyChildGraphicsLocked(mode);
                    appliedParts.Add(mode == ChildGraphicsQualityMode.Low ? "低画质" : "中画质");
                }
                if (isolateGpu && !string.IsNullOrWhiteSpace(petitPlanetExe))
                {
                    SetGpuPreferenceLocked(petitPlanetExe, "GpuPreference=1;");
                    appliedParts.Add("核显省电");
                }

                return new ProfileOperationResult(
                    true,
                    $"已备份主桌面原配置，分身游戏将以「{string.Join(" + ", appliedParts)}」启动（退出后自动还原）。");
            }
            catch (Exception ex)
            {
                return new ProfileOperationResult(false, $"切换分身画质/显卡配置失败（已安全跳过）：{ex.Message}");
            }
        }
    }

    /// <summary>
    /// Restores the backed-up Main Desktop graphics, resolution, and GPU preference once PetitPlanet.exe
    /// is no longer running inside any Child Session. Safe to call repeatedly (idempotent no-op when inactive).
    /// </summary>
    public ProfileOperationResult RestoreMainDesktopProfileIfNeeded(
        bool checkChildProcesses = true,
        bool force = false)
    {
        lock (_sync)
        {
            var backup = ReadBackupLocked();
            if (backup is null || !backup.Active)
            {
                return new ProfileOperationResult(false, "主桌面画质配置当前无需还原。");
            }

            if (checkChildProcesses && !force && IsPetitPlanetRunningInAnyChildSession())
            {
                return new ProfileOperationResult(false, "分身内《星布谷地》仍在运行，等待其退出后再自动还原主桌面配置。");
            }

            try
            {
                var restoredParts = new List<string>();

                if (backup.AppliedQualityMode != "keep")
                {
                    RestoreGraphicsLocked(backup);
                    restoredParts.Add("主桌面原画质与分辨率");
                }

                if (backup.AppliedGpuIsolation && !string.IsNullOrWhiteSpace(backup.PetitPlanetExe))
                {
                    RestoreGpuPreferenceLocked(backup);
                    backup.GpuPreferenceRestoredEarly = false;
                    _earlyGpuRestoredMem = false;
                    restoredParts.Add("主桌面原显卡偏好");
                }

                backup.Active = false;
                backup.RestoredUtc = DateTime.UtcNow.ToString("O");
                WriteBackupLocked(backup);

                return new ProfileOperationResult(
                    true,
                    restoredParts.Count > 0
                        ? $"已自动还原{string.Join("与", restoredParts)}。"
                        : "已清理分身画质备份标记。");
            }
            catch (Exception ex)
            {
                return new ProfileOperationResult(false, $"还原主桌面画质/显卡配置失败：{ex.Message}");
            }
        }
    }

    /// <summary>
    /// Early-restores only HKCU\...\UserGpuPreferences once PetitPlanet.exe inside the Child Session
    /// has been running stably for at least <paramref name="minProcessUptimeSeconds"/> seconds.
    /// DXGI reads UserGpuPreferences only during initial adapter/device creation, so the running Child
    /// Session game stays permanently pinned to iGPU while Main Desktop can immediately launch on dGPU
    /// with zero post-exit race window. Graphics quality/resolution keys remain isolated until exit.
    /// </summary>
    public ProfileOperationResult RestoreGpuPreferenceEarlyIfReady(
        uint childSessionId,
        int minProcessUptimeSeconds = 15,
        bool checkProcesses = true)
    {
        lock (_sync)
        {
            var backup = ReadBackupLocked();
            if (backup is null || !backup.Active || !backup.AppliedGpuIsolation || string.IsNullOrWhiteSpace(backup.PetitPlanetExe))
            {
                _earlyGpuRestoredMem = true;
                return new ProfileOperationResult(false, "当前无需提前还原显卡偏好。");
            }
            if (backup.GpuPreferenceRestoredEarly)
            {
                _earlyGpuRestoredMem = true;
                return new ProfileOperationResult(false, "显卡偏好已提前还原。");
            }
            if (checkProcesses && !IsPetitPlanetRunningInChildSessionForAtLeast(childSessionId, minProcessUptimeSeconds))
            {
                return new ProfileOperationResult(false, "等待分身游戏完成核显初始化后再提前还原显卡偏好。");
            }

            try
            {
                RestoreGpuPreferenceLocked(backup);
                backup.GpuPreferenceRestoredEarly = true;
                _earlyGpuRestoredMem = true;
                WriteBackupLocked(backup);
                return new ProfileOperationResult(true, "分身游戏已锁定核显，已提前还原主桌面显卡偏好（消除切换竞态）。");
            }
            catch (Exception ex)
            {
                return new ProfileOperationResult(false, $"提前还原主桌面显卡偏好失败：{ex.Message}");
            }
        }
    }

    /// <summary>
    /// Immediately restores only HKCU\...\UserGpuPreferences (e.g., right as teardown begins)
    /// so any rapid Main Desktop launch right after closing Child Session sees dGPU immediately.
    /// </summary>
    public bool RestoreGpuPreferenceOnlyImmediately()
    {
        lock (_sync)
        {
            var backup = ReadBackupLocked();
            if (backup is null || !backup.Active || !backup.AppliedGpuIsolation || backup.GpuPreferenceRestoredEarly || string.IsNullOrWhiteSpace(backup.PetitPlanetExe))
            {
                return false;
            }
            try
            {
                RestoreGpuPreferenceLocked(backup);
                backup.GpuPreferenceRestoredEarly = true;
                _earlyGpuRestoredMem = true;
                WriteBackupLocked(backup);
                return true;
            }
            catch
            {
                return false;
            }
        }
    }

    /// <summary>
    /// Immediately clears a stale global GpuPreference=1; when user disables AutoGpuIsolation
    /// (or during one-time migration) so Main Desktop is not left pinned to iGPU.
    /// </summary>
    public bool ClearGlobalIgpuPreferenceIfIdle(string? petitPlanetExe)
    {
        if (string.IsNullOrWhiteSpace(petitPlanetExe)) return false;
        lock (_sync)
        {
            if (IsPetitPlanetRunningInAnyChildSession()) return false;
            string cur = ReadGpuPreferenceLocked(petitPlanetExe, out bool existed);
            if (existed && cur.Contains("GpuPreference=1;", StringComparison.OrdinalIgnoreCase))
            {
                DeleteGpuPreferenceLocked(petitPlanetExe);
                return true;
            }
            return false;
        }
    }

    public string ReadCurrentGpuPreference(string? petitPlanetExe)
    {
        if (string.IsNullOrWhiteSpace(petitPlanetExe)) return "";
        lock (_sync)
        {
            return ReadGpuPreferenceLocked(petitPlanetExe, out _);
        }
    }

    private MainDesktopProfileBackup CaptureMainDesktopSnapshotLocked(string petitPlanetExe)
    {
        var backup = new MainDesktopProfileBackup
        {
            PetitPlanetExe = petitPlanetExe,
        };

        using (var key = Registry.CurrentUser.OpenSubKey(_gameRegSubKey, writable: false))
        {
            if (key is not null)
            {
                if (key.GetValue(GeneralLocalData22ValueName) is byte[] rawBytes && rawBytes.Length > 0)
                {
                    backup.HadGeneralLocalData22 = true;
                    backup.OriginalGeneralLocalData22Base64 = Convert.ToBase64String(rawBytes);
                    backup.OriginalGraphicsItemsJson = ExtractGraphicsItemsJson(rawBytes);
                }

                object? uq = key.GetValue(UnityQualityValueName);
                if (uq is int uqInt)
                {
                    backup.HadUnityGraphicsQuality = true;
                    backup.OriginalUnityGraphicsQuality = uqInt;
                }

                foreach (var name in ScreenManagerIntKeys)
                {
                    if (key.GetValue(name) is int v)
                    {
                        backup.OriginalScreenValues[name] = v;
                    }
                }
            }
        }

        if (!string.IsNullOrWhiteSpace(petitPlanetExe))
        {
            string gpuPref = ReadGpuPreferenceLocked(petitPlanetExe, out bool existed);
            backup.HadGpuPreference = existed;
            backup.OriginalGpuPreference = gpuPref;
        }

        return backup;
    }

    private void ApplyChildGraphicsLocked(ChildGraphicsQualityMode mode)
    {
        int gradeVal = mode == ChildGraphicsQualityMode.Middle ? GradeMiddleValue : GradeLowValue;

        using var key = Registry.CurrentUser.CreateSubKey(_gameRegSubKey);
        if (key is null)
            throw new InvalidOperationException($"无法打开注册表键 HKCU\\{_gameRegSubKey}");

        JsonObject rootObj;
        JsonArray itemsArr;

        if (key.GetValue(GeneralLocalData22ValueName) is byte[] existingBytes && existingBytes.Length > 0)
        {
            rootObj = ParsePlayerPrefsJsonObject(existingBytes) ?? new JsonObject();
            itemsArr = rootObj["SaveDataItems"] as JsonArray ?? new JsonArray();
        }
        else
        {
            rootObj = new JsonObject();
            itemsArr = new JsonArray();
        }

        var updated = new JsonArray();
        // Keep all non-graphics settings (audio, language, controls, privacy, etc.) completely intact.
        foreach (var node in itemsArr)
        {
            if (node is JsonObject item && TryGetItemKey(item, out int itemKey) && IsGraphicsSettingKey(itemKey))
            {
                continue;
            }
            if (node is not null)
            {
                updated.Add(node.DeepClone());
            }
        }

        // Apply pure preset (GraphicsSwitch=true, GraphicsGrade=Low/Middle); omitting custom sub-keys 3..38
        // makes the game cleanly load the full preset defaults.
        updated.Add(new JsonObject
        {
            ["key"] = 1,
            ["value"] = true,
        });
        updated.Add(new JsonObject
        {
            ["key"] = 2,
            ["value"] = gradeVal,
        });

        rootObj["SaveDataItems"] = updated;
        byte[] encoded = EncodePlayerPrefsJsonBytes(rootObj);
        key.SetValue(GeneralLocalData22ValueName, encoded, RegistryValueKind.Binary);
        key.SetValue(UnityQualityValueName, 0, RegistryValueKind.DWord);
        // Explicitly force lowest Maa-compatible 1280x720 windowed mode in Screenmanager keys too
        // so Unity never initializes a high-res fullscreen swapchain before CLI flags take effect.
        key.SetValue("Screenmanager Fullscreen mode_h3630240806", 3, RegistryValueKind.DWord);
        key.SetValue("Screenmanager Resolution Width_h182942802", 1280, RegistryValueKind.DWord);
        key.SetValue("Screenmanager Resolution Height_h2627697771", 720, RegistryValueKind.DWord);
        key.SetValue("Screenmanager Resolution Window Width_h2524650974", 1280, RegistryValueKind.DWord);
        key.SetValue("Screenmanager Resolution Window Height_h1684712807", 720, RegistryValueKind.DWord);
        key.SetValue("Screenmanager Resolution Use Native_h1405027254", 0, RegistryValueKind.DWord);
    }

    private void RestoreGraphicsLocked(MainDesktopProfileBackup backup)
    {
        using var key = Registry.CurrentUser.CreateSubKey(_gameRegSubKey);
        if (key is null)
            throw new InvalidOperationException($"无法打开注册表键 HKCU\\{_gameRegSubKey}");

        if (backup.HadGeneralLocalData22)
        {
            bool merged = false;
            try
            {
                if (key.GetValue(GeneralLocalData22ValueName) is byte[] curBytes && curBytes.Length > 0)
                {
                    var curRoot = ParsePlayerPrefsJsonObject(curBytes);
                    var origGraphics = JsonNode.Parse(backup.OriginalGraphicsItemsJson) as JsonArray;
                    if (curRoot is not null && origGraphics is not null)
                    {
                        var curItems = curRoot["SaveDataItems"] as JsonArray ?? new JsonArray();
                        var mergedItems = new JsonArray();

                        // Put original Main Desktop graphics items back first, preserving all non-graphics updates.
                        foreach (var gNode in origGraphics)
                        {
                            if (gNode is not null)
                                mergedItems.Add(gNode.DeepClone());
                        }
                        foreach (var node in curItems)
                        {
                            if (node is JsonObject item && TryGetItemKey(item, out int itemKey) && IsGraphicsSettingKey(itemKey))
                                continue;
                            if (node is not null)
                                mergedItems.Add(node.DeepClone());
                        }

                        curRoot["SaveDataItems"] = mergedItems;
                        key.SetValue(GeneralLocalData22ValueName, EncodePlayerPrefsJsonBytes(curRoot), RegistryValueKind.Binary);
                        merged = true;
                    }
                }
            }
            catch
            {
                merged = false;
            }

            if (!merged && !string.IsNullOrEmpty(backup.OriginalGeneralLocalData22Base64))
            {
                byte[] rawOrig = Convert.FromBase64String(backup.OriginalGeneralLocalData22Base64);
                key.SetValue(GeneralLocalData22ValueName, rawOrig, RegistryValueKind.Binary);
            }
        }

        if (backup.HadUnityGraphicsQuality)
        {
            key.SetValue(UnityQualityValueName, backup.OriginalUnityGraphicsQuality, RegistryValueKind.DWord);
        }

        if (backup.OriginalScreenValues is not null)
        {
            foreach (var kv in backup.OriginalScreenValues)
            {
                key.SetValue(kv.Key, kv.Value, RegistryValueKind.DWord);
            }
        }
    }

    private void RestoreGpuPreferenceLocked(MainDesktopProfileBackup backup)
    {
        if (backup.HadGpuPreference && !string.IsNullOrWhiteSpace(backup.OriginalGpuPreference))
            SetGpuPreferenceLocked(backup.PetitPlanetExe, backup.OriginalGpuPreference);
        else
            DeleteGpuPreferenceLocked(backup.PetitPlanetExe);
    }

    private string ReadGpuPreferenceLocked(string exePath, out bool existed)
    {
        existed = false;
        using var key = Registry.CurrentUser.OpenSubKey(_gpuPrefRegSubKey, writable: false);
        if (key is null) return "";
        object? val = key.GetValue(exePath);
        if (val is string s)
        {
            existed = true;
            return s;
        }
        return "";
    }

    private void SetGpuPreferenceLocked(string exePath, string value)
    {
        using var key = Registry.CurrentUser.CreateSubKey(_gpuPrefRegSubKey);
        key?.SetValue(exePath, value, RegistryValueKind.String);
    }

    private void DeleteGpuPreferenceLocked(string exePath)
    {
        using var key = Registry.CurrentUser.OpenSubKey(_gpuPrefRegSubKey, writable: true);
        key?.DeleteValue(exePath, throwOnMissingValue: false);
    }

    private static string ExtractGraphicsItemsJson(byte[] rawBytes)
    {
        var root = ParsePlayerPrefsJsonObject(rawBytes);
        var items = root?["SaveDataItems"] as JsonArray;
        var outArr = new JsonArray();
        if (items is not null)
        {
            foreach (var node in items)
            {
                if (node is JsonObject item && TryGetItemKey(item, out int itemKey) && IsGraphicsSettingKey(itemKey))
                {
                    outArr.Add(item.DeepClone());
                }
            }
        }
        return outArr.ToJsonString(PrettyJsonOpts);
    }

    private static JsonObject? ParsePlayerPrefsJsonObject(byte[] rawBytes)
    {
        int len = rawBytes.Length;
        while (len > 0 && rawBytes[len - 1] == 0)
            len--;
        if (len == 0) return null;
        string text = Encoding.UTF8.GetString(rawBytes, 0, len);
        return JsonNode.Parse(text) as JsonObject;
    }

    private static byte[] EncodePlayerPrefsJsonBytes(JsonObject rootObj)
    {
        string json = rootObj.ToJsonString(PrettyJsonOpts).Replace("\r\n", "\n").Replace("\n", "\r\n");
        byte[] utf8 = Encoding.UTF8.GetBytes(json);
        byte[] result = new byte[utf8.Length + 1];
        Buffer.BlockCopy(utf8, 0, result, 0, utf8.Length);
        result[utf8.Length] = 0; // Unity Windows PlayerPrefs string NUL terminator
        return result;
    }

    private static bool TryGetItemKey(JsonObject item, out int key)
    {
        key = 0;
        var node = item["key"];
        if (node is JsonValue v && v.TryGetValue<int>(out int k))
        {
            key = k;
            return true;
        }
        return false;
    }

    private static bool IsPetitPlanetRunningOnMainDesktop(uint childSessionId)
    {
        uint hostSid = SystemEnvironment.GetCurrentSessionId();
        var procs = Process.GetProcessesByName("PetitPlanet");
        try
        {
            foreach (var p in procs)
            {
                try
                {
                    if ((uint)p.SessionId == hostSid && (uint)p.SessionId != childSessionId && !p.HasExited)
                        return true;
                }
                catch { }
            }
        }
        finally
        {
            foreach (var p in procs) p.Dispose();
        }
        return false;
    }

    private static bool IsPetitPlanetRunningInChildSessionForAtLeast(uint childSessionId, int minUptimeSeconds)
    {
        uint hostSid = SystemEnvironment.GetCurrentSessionId();
        var procs = Process.GetProcessesByName("PetitPlanet");
        try
        {
            DateTime now = DateTime.Now;
            foreach (var p in procs)
            {
                try
                {
                    uint pSid = (uint)p.SessionId;
                    if (pSid == childSessionId && pSid != hostSid && !p.HasExited)
                    {
                        if ((now - p.StartTime).TotalSeconds >= minUptimeSeconds)
                            return true;
                    }
                }
                catch { }
            }
        }
        finally
        {
            foreach (var p in procs) p.Dispose();
        }
        return false;
    }

    private static bool IsPetitPlanetRunningInAnyChildSession()
    {
        uint hostSid = SystemEnvironment.GetCurrentSessionId();
        var procs = Process.GetProcessesByName("PetitPlanet");
        try
        {
            foreach (var p in procs)
            {
                try
                {
                    if ((uint)p.SessionId != hostSid && !p.HasExited)
                        return true;
                }
                catch { }
            }
        }
        finally
        {
            foreach (var p in procs) p.Dispose();
        }
        return false;
    }

    private ChildGameProfileSettings LoadSettings()
    {
        try
        {
            if (File.Exists(_settingsPath))
            {
                string json = File.ReadAllText(_settingsPath, Encoding.UTF8);
                var loaded = JsonSerializer.Deserialize<ChildGameProfileSettings>(json);
                if (loaded is not null)
                    return loaded;
            }
        }
        catch { }
        return new ChildGameProfileSettings();
    }

    private void SaveSettingsLocked()
    {
        try
        {
            Directory.CreateDirectory(_configDir);
            string tmp = _settingsPath + ".tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(_settings, PrettyJsonOpts), new UTF8Encoding(false));
            File.Move(tmp, _settingsPath, overwrite: true);
        }
        catch { }
    }

    private MainDesktopProfileBackup? ReadBackupLocked()
    {
        try
        {
            if (!File.Exists(_backupPath)) return null;
            string json = File.ReadAllText(_backupPath, Encoding.UTF8);
            return JsonSerializer.Deserialize<MainDesktopProfileBackup>(json);
        }
        catch
        {
            return null;
        }
    }

    private void WriteBackupLocked(MainDesktopProfileBackup backup)
    {
        Directory.CreateDirectory(_configDir);
        string tmp = _backupPath + ".tmp";
        File.WriteAllText(tmp, JsonSerializer.Serialize(backup, PrettyJsonOpts), new UTF8Encoding(false));
        File.Move(tmp, _backupPath, overwrite: true);
    }

    private static ChildGraphicsQualityMode ParseQualityMode(string? raw) => (raw ?? "").Trim().ToLowerInvariant() switch
    {
        "middle" or "mid" or "medium" => ChildGraphicsQualityMode.Middle,
        "keep" or "none" or "off" or "main" => ChildGraphicsQualityMode.KeepMain,
        _ => ChildGraphicsQualityMode.Low,
    };

    private static string FormatQualityModeKey(ChildGraphicsQualityMode mode) => mode switch
    {
        ChildGraphicsQualityMode.Middle => "middle",
        ChildGraphicsQualityMode.KeepMain => "keep",
        _ => "low",
    };

    /// <summary>
    /// Isolated registry self-test using disposable temporary HKCU test keys (never touches live game settings).
    /// </summary>
    public static (bool Ok, string Summary) RunIsolatedSelfTest(string tempRootDir)
    {
        string testId = Guid.NewGuid().ToString("N")[..10];
        string testGameKey = $@"Software\miHoYo\_StarryCoastSuiteProfileTest_{testId}";
        string testGpuKey = $@"Software\Microsoft\DirectX\_StarryCoastSuiteGpuTest_{testId}";
        string fakeExe = Path.Combine(Path.GetTempPath(), "PetitPlanet.exe");

        try
        {
            // Seed fake Main Desktop Ultra+Custom graphics + 2560x1440 Fullscreen + no GPU pref (System Default)
            using (var gk = Registry.CurrentUser.CreateSubKey(testGameKey))
            {
                string origJson = "{\r\n  \"SaveDataItems\": [\r\n    {\r\n      \"key\": 1,\r\n      \"value\": true\r\n    },\r\n    {\r\n      \"key\": 2,\r\n      \"value\": 1073741827\r\n    },\r\n    {\r\n      \"key\": 27,\r\n      \"value\": 1073741827\r\n    },\r\n    {\r\n      \"key\": 202,\r\n      \"value\": false\r\n    },\r\n    {\r\n      \"key\": 300,\r\n      \"value\": 1073741826\r\n    }\r\n  ]\r\n}";
                byte[] utf8 = Encoding.UTF8.GetBytes(origJson);
                byte[] bin = new byte[utf8.Length + 1];
                Buffer.BlockCopy(utf8, 0, bin, 0, utf8.Length);
                gk!.SetValue(GeneralLocalData22ValueName, bin, RegistryValueKind.Binary);
                gk.SetValue(UnityQualityValueName, 3, RegistryValueKind.DWord);
                gk.SetValue("Screenmanager Fullscreen mode_h3630240806", 1, RegistryValueKind.DWord);
                gk.SetValue("Screenmanager Resolution Width_h182942802", 2560, RegistryValueKind.DWord);
                gk.SetValue("Screenmanager Resolution Height_h2627697771", 1440, RegistryValueKind.DWord);
                gk.SetValue("Screenmanager Resolution Use Native_h1405027254", 1, RegistryValueKind.DWord);
            }

            var mgr = new ChildGameProfileManager(tempRootDir, testGameKey, testGpuKey);

            // 1. Prepare Child Session launch (default: Low + AutoGpuIsolation=true)
            var prep1 = mgr.PrepareForChildLaunch(2, fakeExe, checkProcesses: false);
            if (!prep1.Applied) return (false, "PrepareForChildLaunch failed: " + prep1.Message);

            // Verify Low preset + iGPU written and non-graphics preserved
            using (var gk = Registry.CurrentUser.OpenSubKey(testGameKey, false))
            {
                var bin = gk!.GetValue(GeneralLocalData22ValueName) as byte[];
                if (bin is null || bin[^1] != 0) return (false, "Missing NUL terminator after apply");
                var root = ParsePlayerPrefsJsonObject(bin);
                var items = root?["SaveDataItems"] as JsonArray;
                if (items is null) return (false, "SaveDataItems missing after apply");
                int? g2 = null, g27 = null, g300 = null;
                foreach (var n in items)
                {
                    if (n is JsonObject o && TryGetItemKey(o, out int k))
                    {
                        if (k == 2) g2 = o["value"]?.GetValue<int>();
                        if (k == 27) g27 = o["value"]?.GetValue<int>();
                        if (k == 300) g300 = o["value"]?.GetValue<int>();
                    }
                }
                if (g2 != GradeLowValue) return (false, $"Expected Low ({GradeLowValue}), got {g2}");
                if (g27 is not null) return (false, $"Custom key 27 should be stripped in Low preset, got {g27}");
                if (g300 != 1073741826) return (false, $"Non-graphics key 300 corrupted: {g300}");
                if ((int?)gk.GetValue("Screenmanager Fullscreen mode_h3630240806") != 3)
                    return (false, "Expected Windowed (3) applied during Child Session");
                if ((int?)gk.GetValue("Screenmanager Resolution Width_h182942802") != 1280)
                    return (false, "Expected 1280 width applied during Child Session");
                if ((int?)gk.GetValue("Screenmanager Resolution Height_h2627697771") != 720)
                    return (false, "Expected 720 height applied during Child Session");
                if ((int?)gk.GetValue("Screenmanager Resolution Use Native_h1405027254") != 0)
                    return (false, "Expected Use Native=0 applied during Child Session");
            }
            if (mgr.ReadCurrentGpuPreference(fakeExe) != "GpuPreference=1;")
                return (false, "Expected GpuPreference=1; during Child Session");

            // 2. Simulate double-launch / crash before restore (must NOT overwrite original Ultra backup!)
            var prep2 = mgr.PrepareForChildLaunch(2, fakeExe, checkProcesses: false);
            if (!prep2.Applied) return (false, "Second Prepare failed");

            // 3. Simulate Unity exiting in Child Session: writes Low + 1280x720 windowed + new privacy flag 509=2!
            using (var gk = Registry.CurrentUser.CreateSubKey(testGameKey))
            {
                string childExitJson = "{\r\n  \"SaveDataItems\": [\r\n    {\r\n      \"key\": 1,\r\n      \"value\": true\r\n    },\r\n    {\r\n      \"key\": 2,\r\n      \"value\": 1073741824\r\n    },\r\n    {\r\n      \"key\": 202,\r\n      \"value\": false\r\n    },\r\n    {\r\n      \"key\": 300,\r\n      \"value\": 1073741826\r\n    },\r\n    {\r\n      \"key\": 509,\r\n      \"value\": 2\r\n    }\r\n  ]\r\n}";
                byte[] utf8 = Encoding.UTF8.GetBytes(childExitJson);
                byte[] bin = new byte[utf8.Length + 1];
                Buffer.BlockCopy(utf8, 0, bin, 0, utf8.Length);
                gk!.SetValue(GeneralLocalData22ValueName, bin, RegistryValueKind.Binary);
                gk.SetValue("Screenmanager Fullscreen mode_h3630240806", 3, RegistryValueKind.DWord);
                gk.SetValue("Screenmanager Resolution Width_h182942802", 1280, RegistryValueKind.DWord);
                gk.SetValue("Screenmanager Resolution Height_h2627697771", 720, RegistryValueKind.DWord);
            }

            // 4. Restore Main Desktop profile
            var rest = mgr.RestoreMainDesktopProfileIfNeeded(checkChildProcesses: false);
            if (!rest.Applied) return (false, "Restore failed: " + rest.Message);

            // Verify Ultra+Custom (2=VeryHigh, 27=VeryHigh) + 2560x1440 Fullscreen + GPU pref cleared + new non-graphics key 509=2 preserved!
            using (var gk = Registry.CurrentUser.OpenSubKey(testGameKey, false))
            {
                var bin = gk!.GetValue(GeneralLocalData22ValueName) as byte[];
                if (bin is null || bin[^1] != 0) return (false, "Missing NUL terminator after restore");
                var root = ParsePlayerPrefsJsonObject(bin);
                var items = root?["SaveDataItems"] as JsonArray;
                int? g2 = null, g27 = null, g509 = null;
                foreach (var n in items!)
                {
                    if (n is JsonObject o && TryGetItemKey(o, out int k))
                    {
                        if (k == 2) g2 = o["value"]?.GetValue<int>();
                        if (k == 27) g27 = o["value"]?.GetValue<int>();
                        if (k == 509) g509 = o["value"]?.GetValue<int>();
                    }
                }
                if (g2 != 1073741827) return (false, $"Expected VeryHigh (1073741827) restored, got {g2}");
                if (g27 != 1073741827) return (false, $"Expected custom key 27 restored, got {g27}");
                if (g509 != 2) return (false, $"Expected new non-graphics key 509=2 preserved, got {g509}");
                if ((int?)gk.GetValue("Screenmanager Fullscreen mode_h3630240806") != 1)
                    return (false, "Fullscreen mode not restored");
                if ((int?)gk.GetValue("Screenmanager Resolution Width_h182942802") != 2560)
                    return (false, "Width 2560 not restored");
                if ((int?)gk.GetValue("Screenmanager Resolution Use Native_h1405027254") != 1)
                    return (false, "Use Native=1 not restored");
                if ((int?)gk.GetValue(UnityQualityValueName) != 3)
                    return (false, "UnityGraphicsQuality not restored");
            }
            if (!string.IsNullOrEmpty(mgr.ReadCurrentGpuPreference(fakeExe)))
                return (false, "GPU preference was not cleared back to System Default!");

            // 5. Test dGPU Main Desktop (GpuPreference=2;) + early GPU restore while Child Session keeps iGPU & low graphics
            using (var pk = Registry.CurrentUser.CreateSubKey(testGpuKey))
            {
                pk!.SetValue(fakeExe, "GpuPreference=2;", RegistryValueKind.String);
            }
            var prepDgpu = mgr.PrepareForChildLaunch(2, fakeExe, checkProcesses: false);
            if (!prepDgpu.Applied) return (false, "PrepareForChildLaunch (dGPU) failed: " + prepDgpu.Message);
            if (mgr.ReadCurrentGpuPreference(fakeExe) != "GpuPreference=1;")
                return (false, "Expected GpuPreference=1; for Child Session when Main Desktop was GpuPreference=2;");
            if (!mgr.NeedsEarlyGpuRestore)
                return (false, "Expected NeedsEarlyGpuRestore=true right after PrepareForChildLaunch");

            var earlyRes = mgr.RestoreGpuPreferenceEarlyIfReady(2, minProcessUptimeSeconds: 0, checkProcesses: false);
            if (!earlyRes.Applied) return (false, "Early GPU restore failed: " + earlyRes.Message);
            if (mgr.ReadCurrentGpuPreference(fakeExe) != "GpuPreference=2;")
                return (false, "Expected GpuPreference=2; restored early while Child Session still running");
            if (!mgr.HasActiveBackup)
                return (false, "Backup must stay active for graphics restore after early GPU restore");
            if (mgr.NeedsEarlyGpuRestore)
                return (false, "NeedsEarlyGpuRestore should be false after early restore");
            using (var gk = Registry.CurrentUser.OpenSubKey(testGameKey, false))
            {
                if ((int?)gk!.GetValue("Screenmanager Resolution Width_h182942802") != 1280)
                    return (false, "Graphics resolution should remain 1280 during Child Session after early GPU restore");
            }

            // Re-launching Child Session must re-apply GpuPreference=1; without losing original dGPU backup
            var prepAgain = mgr.PrepareForChildLaunch(2, fakeExe, checkProcesses: false);
            if (!prepAgain.Applied) return (false, "Re-prepare failed");
            if (mgr.ReadCurrentGpuPreference(fakeExe) != "GpuPreference=1;")
                return (false, "Expected GpuPreference=1; on Child Session re-launch");
            if (!mgr.NeedsEarlyGpuRestore)
                return (false, "Expected NeedsEarlyGpuRestore reset to true on re-launch");

            var restDgpu = mgr.RestoreMainDesktopProfileIfNeeded(checkChildProcesses: false);
            if (!restDgpu.Applied) return (false, "Final dGPU restore failed: " + restDgpu.Message);
            if (mgr.ReadCurrentGpuPreference(fakeExe) != "GpuPreference=2;")
                return (false, "Expected GpuPreference=2; restored after Child Session exit!");

            return (true, "ALL_PROFILE_ISOLATION_TESTS_PASSED");
        }
        finally
        {
            try { Registry.CurrentUser.DeleteSubKeyTree(testGameKey, throwOnMissingSubKey: false); } catch { }
            try { Registry.CurrentUser.DeleteSubKeyTree(testGpuKey, throwOnMissingSubKey: false); } catch { }
        }
    }
}
