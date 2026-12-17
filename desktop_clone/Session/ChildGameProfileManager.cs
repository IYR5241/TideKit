using System.Diagnostics;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Win32;

namespace TideKit;

internal sealed class MainDesktopProfileBackup
{
    public bool Active { get; set; }
    public string CreatedUtc { get; set; } = "";
    public string RestoredUtc { get; set; } = "";
    public string PetitPlanetExe { get; set; } = "";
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
/// Strictly isolates 《星布谷地》(Petit Planet) between the Child Session and the Main Desktop:
/// - Inside Child Session: always enforces lowest graphics preset (EGradeEnum.Low + Unity quality 0
///   + 1280×720 windowed) AND power-saving integrated GPU (HKCU UserGpuPreferences = GpuPreference=1;).
/// - On Main Desktop: atomically snapshots and restores the user's original High/VeryHigh/Custom graphics,
///   native resolution/fullscreen settings, and discrete GPU preference (e.g. RTX 4060 GpuPreference=2;).
///
/// Backups are persisted atomically to <c>config\main_desktop_graphics_backup.json</c> so even an abrupt
/// power cut or kill is automatically recovered on the next launch or by the resident morning guardian.
/// </summary>
internal sealed class ChildGameProfileManager
{
    public const string DefaultGameRegSubKey = @"Software\miHoYo\星布谷地";
    public const string DefaultGpuPrefRegSubKey = @"Software\Microsoft\DirectX\UserGpuPreferences";
    public const string GeneralLocalData22ValueName = "GeneralLocalData_22_v1_h417940457";
    public const string UnityQualityValueName = "UnityGraphicsQuality_h1669003810";
    public const string IgpuPreferenceValue = "GpuPreference=1;";

    // Verified from EGradeEnum (Low=0, Middle=1, High=2, VeryHigh=3, Custom=4) with 0x40000000 enum flag.
    public const int GradeFlagBase = 0x40000000; // 1073741824
    public const int GradeLowValue = GradeFlagBase | 0; // 1073741824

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
    private readonly string _backupPath;
    private readonly string _gameRegSubKey;
    private readonly string _gpuPrefRegSubKey;
    private bool _earlyGpuRestoredMem;

    public ChildGameProfileManager(
        string rootDir,
        string gameRegSubKey = DefaultGameRegSubKey,
        string gpuPrefRegSubKey = DefaultGpuPrefRegSubKey)
    {
        _configDir = Path.Combine(rootDir, "config");
        Directory.CreateDirectory(_configDir);
        _backupPath = Path.Combine(_configDir, "main_desktop_graphics_backup.json");
        _gameRegSubKey = gameRegSubKey;
        _gpuPrefRegSubKey = gpuPrefRegSubKey;
    }

    public string BackupPath => _backupPath;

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
                if (b is null || !b.Active || b.GpuPreferenceRestoredEarly || string.IsNullOrWhiteSpace(b.PetitPlanetExe))
                {
                    _earlyGpuRestoredMem = true;
                    return false;
                }
                return true;
            }
        }
    }

    public static bool IsGraphicsSettingKey(int key)
    {
        // Verified from miHoYo.HYG.ESettingEntryType:
        //   1 = GraphicsSwitch, 2 = GraphicsGrade, 3..38 = custom graphics sub-items (DOF/FPS/Shadow/AA/DLSS/etc.)
        //   401 = DisplayMode, 402 = StreetMarketCrowdDensity, 403 = FullScreen, 404 = MainLandCrowdDensity
        return (key >= 1 && key <= 38) || (key >= 401 && key <= 404);
    }

    /// <summary>
    /// Snapshots the Main Desktop's current graphics + resolution + GPU preference (only when no active
    /// un-restored backup exists) and unconditionally enforces Lowest Graphics + 1280x720 + iGPU right
    /// before launching PetitPlanet.exe inside the Child Session.
    /// </summary>
    public ProfileOperationResult PrepareForChildLaunch(
        uint childSessionId,
        string? petitPlanetExe,
        bool checkProcesses = true)
    {
        lock (_sync)
        {
            if (checkProcesses && IsPetitPlanetRunningOnMainDesktop(childSessionId))
            {
                return new ProfileOperationResult(false, "检测到主桌面正在运行《星布谷地》，为保护主桌面画质与显卡设置暂不覆写注册表。");
            }

            try
            {
                string exePath = string.IsNullOrWhiteSpace(petitPlanetExe) ? "" : Path.GetFullPath(petitPlanetExe);
                var existingBackup = ReadBackupLocked();
                MainDesktopProfileBackup backup;
                if (existingBackup is not null && existingBackup.Active)
                {
                    // Never clobber an active Main Desktop backup with already-swapped Child Session values.
                    backup = existingBackup;
                }
                else
                {
                    backup = CaptureMainDesktopSnapshotLocked(exePath);
                    backup.Active = true;
                    backup.CreatedUtc = DateTime.UtcNow.ToString("O");
                    backup.RestoredUtc = "";
                }

                if (!string.IsNullOrWhiteSpace(exePath))
                    backup.PetitPlanetExe = exePath;

                backup.GpuPreferenceRestoredEarly = false;
                _earlyGpuRestoredMem = false;
                WriteBackupLocked(backup);

                ApplyChildLowestGraphicsLocked();

                bool gpuApplied = false;
                if (!string.IsNullOrWhiteSpace(backup.PetitPlanetExe))
                {
                    SetGpuPreferenceLocked(backup.PetitPlanetExe, IgpuPreferenceValue);
                    gpuApplied = string.Equals(
                        ReadGpuPreferenceLocked(backup.PetitPlanetExe, out _),
                        IgpuPreferenceValue,
                        StringComparison.OrdinalIgnoreCase);
                }

                string gpuNote = gpuApplied ? "强制核显（不影响独显）" : "未定位游戏可执行文件跳过核显偏好";
                return new ProfileOperationResult(
                    true,
                    $"已保护主桌面原配置，分身游戏将以「最低画质 1280×720 + {gpuNote}」启动（退出后自动还原）。");
            }
            catch (Exception ex)
            {
                return new ProfileOperationResult(false, $"切换分身画质/核显配置失败：{ex.Message}");
            }
        }
    }

    /// <summary>
    /// Restores the backed-up Main Desktop graphics, resolution, and GPU preference once PetitPlanet.exe
    /// is no longer running inside any Child Session. Safe to call repeatedly.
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
                return new ProfileOperationResult(false, "主桌面画质与显卡配置当前无需还原。");
            }

            if (checkChildProcesses && !force && IsPetitPlanetRunningInAnyChildSession())
            {
                return new ProfileOperationResult(false, "分身内《星布谷地》仍在运行，等待退出后再自动还原主桌面配置。");
            }

            try
            {
                RestoreGraphicsLocked(backup);

                if (!string.IsNullOrWhiteSpace(backup.PetitPlanetExe))
                {
                    RestoreGpuPreferenceLocked(backup);
                    backup.GpuPreferenceRestoredEarly = false;
                    _earlyGpuRestoredMem = false;
                }

                backup.Active = false;
                backup.RestoredUtc = DateTime.UtcNow.ToString("O");
                WriteBackupLocked(backup);

                return new ProfileOperationResult(true, "已自动还原主桌面原画质、分辨率与显卡偏好。");
            }
            catch (Exception ex)
            {
                return new ProfileOperationResult(false, $"还原主桌面画质/显卡配置失败：{ex.Message}");
            }
        }
    }

    /// <summary>
    /// Early-restores only HKCU\...\UserGpuPreferences once PetitPlanet.exe inside the Child Session has
    /// created its game window and run stably on iGPU for at least <paramref name="minProcessUptimeSeconds"/>.
    /// DXGI reads UserGpuPreferences only during initial adapter/device creation, so the running Child
    /// Session game stays permanently pinned to iGPU while Main Desktop immediately recovers its original
    /// discrete GPU preference (e.g. RTX 4060).
    /// </summary>
    public ProfileOperationResult RestoreGpuPreferenceEarlyIfReady(
        uint childSessionId,
        int minProcessUptimeSeconds = 35,
        bool checkProcesses = true)
    {
        lock (_sync)
        {
            var backup = ReadBackupLocked();
            if (backup is null || !backup.Active || string.IsNullOrWhiteSpace(backup.PetitPlanetExe))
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
                return new ProfileOperationResult(false, "等待分身游戏完全绑定核显后再提前还原主桌面显卡偏好。");
            }

            try
            {
                RestoreGpuPreferenceLocked(backup);
                backup.GpuPreferenceRestoredEarly = true;
                _earlyGpuRestoredMem = true;
                WriteBackupLocked(backup);
                return new ProfileOperationResult(true, "分身游戏已稳定绑定核显，已提前还原主桌面显卡偏好。");
            }
            catch (Exception ex)
            {
                return new ProfileOperationResult(false, $"提前还原主桌面显卡偏好失败：{ex.Message}");
            }
        }
    }

    public bool RestoreGpuPreferenceOnlyImmediately()
    {
        lock (_sync)
        {
            var backup = ReadBackupLocked();
            if (backup is null || !backup.Active || backup.GpuPreferenceRestoredEarly || string.IsNullOrWhiteSpace(backup.PetitPlanetExe))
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

                if (key.GetValue(UnityQualityValueName) is int uqInt)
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

    private void ApplyChildLowestGraphicsLocked()
    {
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

        // Apply pure Lowest preset (GraphicsSwitch=true, GraphicsGrade=Low); omitting custom sub-keys 3..38
        // and crowd density keys 401..404 ensures the game cleanly loads every lowest sub-option.
        updated.Add(new JsonObject
        {
            ["key"] = 1,
            ["value"] = true,
        });
        updated.Add(new JsonObject
        {
            ["key"] = 2,
            ["value"] = GradeLowValue,
        });

        rootObj["SaveDataItems"] = updated;
        byte[] encoded = EncodePlayerPrefsJsonBytes(rootObj);
        key.SetValue(GeneralLocalData22ValueName, encoded, RegistryValueKind.Binary);
        key.SetValue(UnityQualityValueName, 0, RegistryValueKind.DWord);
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
        if (key.GetValue(exePath) is string s)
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

    /// <summary>
    /// Isolated registry self-test using disposable temporary HKCU test keys (never touches live game settings).
    /// </summary>
    public static (bool Ok, string Summary) RunIsolatedSelfTest(string tempRootDir)
    {
        string testId = Guid.NewGuid().ToString("N")[..10];
        string testGameKey = $@"Software\miHoYo\_TideKitProfileTest_{testId}";
        string testGpuKey = $@"Software\Microsoft\DirectX\_TideKitGpuTest_{testId}";
        string fakeExe = Path.Combine(Path.GetTempPath(), "PetitPlanet.exe");

        try
        {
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
            using (var pk = Registry.CurrentUser.CreateSubKey(testGpuKey))
            {
                pk!.SetValue(fakeExe, "GpuPreference=2;", RegistryValueKind.String);
            }

            var mgr = new ChildGameProfileManager(tempRootDir, testGameKey, testGpuKey);

            // 1. Prepare Child Session launch (always Lowest + 1280x720 + iGPU)
            var prep1 = mgr.PrepareForChildLaunch(2, fakeExe, checkProcesses: false);
            if (!prep1.Applied) return (false, "PrepareForChildLaunch failed: " + prep1.Message);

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
                    return (false, "Expected Windowed (3)");
                if ((int?)gk.GetValue("Screenmanager Resolution Width_h182942802") != 1280)
                    return (false, "Expected 1280 width");
                if ((int?)gk.GetValue("Screenmanager Resolution Height_h2627697771") != 720)
                    return (false, "Expected 720 height");
            }
            if (mgr.ReadCurrentGpuPreference(fakeExe) != IgpuPreferenceValue)
                return (false, "Expected GpuPreference=1; during Child Session");

            // 2. Simulate double-launch before restore (must NOT overwrite original Ultra/dGPU backup)
            var prep2 = mgr.PrepareForChildLaunch(2, fakeExe, checkProcesses: false);
            if (!prep2.Applied) return (false, "Second Prepare failed");

            // 3. Early GPU restore while Child Session keeps low graphics
            var earlyRes = mgr.RestoreGpuPreferenceEarlyIfReady(2, minProcessUptimeSeconds: 0, checkProcesses: false);
            if (!earlyRes.Applied) return (false, "Early GPU restore failed: " + earlyRes.Message);
            if (mgr.ReadCurrentGpuPreference(fakeExe) != "GpuPreference=2;")
                return (false, "Expected GpuPreference=2; restored early");
            if (!mgr.HasActiveBackup)
                return (false, "Backup must stay active for graphics restore");

            // 4. Simulate Unity writing Low + new non-graphics key 509=2 on Child Session exit
            using (var gk = Registry.CurrentUser.CreateSubKey(testGameKey))
            {
                string childExitJson = "{\r\n  \"SaveDataItems\": [\r\n    {\r\n      \"key\": 1,\r\n      \"value\": true\r\n    },\r\n    {\r\n      \"key\": 2,\r\n      \"value\": 1073741824\r\n    },\r\n    {\r\n      \"key\": 202,\r\n      \"value\": false\r\n    },\r\n    {\r\n      \"key\": 300,\r\n      \"value\": 1073741826\r\n    },\r\n    {\r\n      \"key\": 509,\r\n      \"value\": 2\r\n    }\r\n  ]\r\n}";
                byte[] utf8 = Encoding.UTF8.GetBytes(childExitJson);
                byte[] bin = new byte[utf8.Length + 1];
                Buffer.BlockCopy(utf8, 0, bin, 0, utf8.Length);
                gk!.SetValue(GeneralLocalData22ValueName, bin, RegistryValueKind.Binary);
            }

            // 5. Final restore Main Desktop Ultra + 2560x1440 + dGPU + preserve key 509=2
            var rest = mgr.RestoreMainDesktopProfileIfNeeded(checkChildProcesses: false);
            if (!rest.Applied) return (false, "Restore failed: " + rest.Message);

            using (var gk = Registry.CurrentUser.OpenSubKey(testGameKey, false))
            {
                var bin = gk!.GetValue(GeneralLocalData22ValueName) as byte[];
                var root = ParsePlayerPrefsJsonObject(bin!);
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
                if (g2 != 1073741827) return (false, $"Expected VeryHigh restored, got {g2}");
                if (g27 != 1073741827) return (false, $"Expected custom key 27 restored, got {g27}");
                if (g509 != 2) return (false, $"Expected new non-graphics key 509=2 preserved, got {g509}");
                if ((int?)gk.GetValue("Screenmanager Resolution Width_h182942802") != 2560)
                    return (false, "Width 2560 not restored");
                if ((int?)gk.GetValue(UnityQualityValueName) != 3)
                    return (false, "UnityGraphicsQuality not restored");
            }
            if (mgr.ReadCurrentGpuPreference(fakeExe) != "GpuPreference=2;")
                return (false, "Expected GpuPreference=2; restored on exit");

            return (true, "ALL_PROFILE_ISOLATION_TESTS_PASSED");
        }
        finally
        {
            try { Registry.CurrentUser.DeleteSubKeyTree(testGameKey, throwOnMissingSubKey: false); } catch { }
            try { Registry.CurrentUser.DeleteSubKeyTree(testGpuKey, throwOnMissingSubKey: false); } catch { }
        }
    }
}
