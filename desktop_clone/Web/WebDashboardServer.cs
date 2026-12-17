using System.Diagnostics;
using System.Globalization;
using System.Net;
using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;

namespace TideKit;

internal sealed record WebRuntimeSnapshot(
    bool HostAttached,
    uint? ChildSessionId,
    bool GameRunning,
    int? RunnerPid,
    string TaskName,
    string TaskLabel,
    string State,
    string Message,
    string LastLog,
    string EnvBucket
);

internal sealed class WebDashboardServer : IDisposable
{
    private static readonly Encoding Utf8NoBom = new UTF8Encoding(false);
    private static readonly Regex EnvRegex = new(@"\benv=([a-z0-9_]+)", RegexOptions.Compiled | RegexOptions.IgnoreCase);
    private static readonly JsonSerializerOptions JsonOpts = new(JsonSerializerDefaults.Web) { WriteIndented = false };
    private static readonly JsonSerializerOptions PrettyJsonOpts = new(JsonSerializerOptions.Default) { WriteIndented = true };

    private readonly string _rootDir;
    private readonly Func<WebRuntimeSnapshot> _runtimeProvider;
    private readonly Func<string, (bool Ok, string Message)>? _startTaskHandler;
    private readonly Func<bool, (bool Ok, string Message)>? _stopTaskHandler;
    private readonly HttpListener _listener = new();
    private readonly CancellationTokenSource _cts = new();
    private Task? _loopTask;
    private bool _disposed;

    public int Port { get; private set; }
    public string BaseUrl => $"http://127.0.0.1:{Port}/";
    public bool IsRunning => _listener.IsListening;

    public WebDashboardServer(
        string rootDir,
        Func<WebRuntimeSnapshot> runtimeProvider,
        Func<string, (bool Ok, string Message)>? startTaskHandler = null,
        Func<bool, (bool Ok, string Message)>? stopTaskHandler = null)
    {
        _rootDir = rootDir;
        _runtimeProvider = runtimeProvider;
        _startTaskHandler = startTaskHandler;
        _stopTaskHandler = stopTaskHandler;
    }

    public bool Start(int preferredPort = 17860, int maxAttempts = 20)
    {
        if (_listener.IsListening) return true;
        for (int i = 0; i < maxAttempts; i++)
        {
            int port = preferredPort + i;
            var candidate = new HttpListener();
            candidate.Prefixes.Add($"http://127.0.0.1:{port}/");
            try
            {
                candidate.Start();
                candidate.Stop();
                candidate.Close();
                _listener.Prefixes.Clear();
                _listener.Prefixes.Add($"http://127.0.0.1:{port}/");
                _listener.Start();
                Port = port;
                _loopTask = Task.Run(() => AcceptLoopAsync(_cts.Token));
                return true;
            }
            catch
            {
                try { candidate.Close(); } catch { }
            }
        }
        return false;
    }

    public void OpenInBrowser()
    {
        if (!IsRunning && !Start()) return;
        try
        {
            Process.Start(new ProcessStartInfo(BaseUrl) { UseShellExecute = true });
        }
        catch { }
    }

    private async Task AcceptLoopAsync(CancellationToken ct)
    {
        while (!ct.IsCancellationRequested && _listener.IsListening)
        {
            HttpListenerContext ctx;
            try
            {
                ctx = await _listener.GetContextAsync().WaitAsync(ct);
            }
            catch (OperationCanceledException)
            {
                break;
            }
            catch (HttpListenerException)
            {
                break;
            }
            catch
            {
                continue;
            }

            _ = Task.Run(() => HandleRequestAsync(ctx), ct);
        }
    }

    private async Task HandleRequestAsync(HttpListenerContext ctx)
    {
        var req = ctx.Request;
        var res = ctx.Response;
        res.Headers["Cache-Control"] = "no-store, no-cache, must-revalidate";
        res.Headers["X-Content-Type-Options"] = "nosniff";

        try
        {
            string path = req.Url?.AbsolutePath ?? "/";
            string method = req.HttpMethod.ToUpperInvariant();

            if (method == "POST" && !IsLocalOrigin(req))
            {
                await WriteJsonAsync(res, 403, new { error = "Forbidden origin" });
                return;
            }

            if (method == "GET" && (path == "/" || path == "/index.html"))
            {
                await WriteBytesAsync(res, 200, "text/html; charset=utf-8", LoadDashboardHtml());
                return;
            }
            if (method == "GET" && path == "/icon.png")
            {
                string iconPath = Path.Combine(_rootDir, "resource", "icon.png");
                if (File.Exists(iconPath))
                    await WriteBytesAsync(res, 200, "image/png", await File.ReadAllBytesAsync(iconPath));
                else
                    res.StatusCode = 404;
                res.Close();
                return;
            }
            if (method == "GET" && path == "/api/overview")
            {
                string day = req.QueryString["day"] ?? "today";
                await WriteJsonAsync(res, 200, BuildOverviewPayload(day));
                return;
            }
            if (method == "GET" && path == "/api/logs")
            {
                string source = req.QueryString["source"] ?? "runner";
                int lines = int.TryParse(req.QueryString["lines"], out int n) ? Math.Clamp(n, 20, 1000) : 300;
                await WriteJsonAsync(res, 200, new { source, entries = ReadLogEntries(source, lines) });
                return;
            }
            if (method == "GET" && path == "/api/config")
            {
                string cfgPath = Path.Combine(_rootDir, "config", "suite_config.json");
                MainForm.EnsureConfigExists(cfgPath);
                string raw = await File.ReadAllTextAsync(cfgPath, Utf8NoBom);
                await WriteBytesAsync(res, 200, "application/json; charset=utf-8", Utf8NoBom.GetBytes(raw));
                return;
            }
            if (method == "POST" && path == "/api/config")
            {
                using var reader = new StreamReader(req.InputStream, Utf8NoBom);
                string body = await reader.ReadToEndAsync();
                var node = JsonNode.Parse(body)?.AsObject();
                if (node is null || node["tasks"] is not JsonObject)
                {
                    await WriteJsonAsync(res, 400, new { error = "配置格式无效" });
                    return;
                }
                string cfgPath = Path.Combine(_rootDir, "config", "suite_config.json");
                Directory.CreateDirectory(Path.GetDirectoryName(cfgPath)!);
                string tmp = cfgPath + ".tmp";
                await File.WriteAllTextAsync(tmp, node.ToJsonString(PrettyJsonOpts), Utf8NoBom);
                File.Move(tmp, cfgPath, true);
                await WriteJsonAsync(res, 200, new { ok = true });
                return;
            }
            if (method == "POST" && path == "/api/task/start")
            {
                if (_startTaskHandler is null)
                {
                    await WriteJsonAsync(res, 400, new { error = "当前为独立浏览模式，未连接桌面分身主窗口" });
                    return;
                }
                using var reader = new StreamReader(req.InputStream, Utf8NoBom);
                var body = JsonNode.Parse(await reader.ReadToEndAsync())?.AsObject();
                string task = body?["task"]?.GetValue<string>() ?? "";
                if (!RunnerProcess.Tasks.Contains(task))
                {
                    await WriteJsonAsync(res, 400, new { error = "未知任务名" });
                    return;
                }
                var (ok, msg) = _startTaskHandler(task);
                await WriteJsonAsync(res, ok ? 200 : 400, new { ok, message = msg, error = ok ? null : msg });
                return;
            }
            if (method == "POST" && (path == "/api/task/stop" || path == "/api/task/force-stop"))
            {
                if (_stopTaskHandler is null)
                {
                    await WriteJsonAsync(res, 400, new { error = "当前为独立浏览模式，未连接桌面分身主窗口" });
                    return;
                }
                var (ok, msg) = _stopTaskHandler(path.EndsWith("force-stop", StringComparison.Ordinal));
                await WriteJsonAsync(res, ok ? 200 : 400, new { ok, message = msg, error = ok ? null : msg });
                return;
            }
            if (method == "GET" && path == "/api/export/txt")
            {
                string day = req.QueryString["day"] ?? "today";
                bool download = req.QueryString["download"] == "1";
                string text = BuildExportText(day);
                if (download)
                {
                    string fname = $"tidekit_report_{day}.txt";
                    res.Headers["Content-Disposition"] = $"attachment; filename=\"{fname}\"";
                }
                await WriteBytesAsync(res, 200, "text/plain; charset=utf-8", Utf8NoBom.GetBytes(text));
                return;
            }

            await WriteJsonAsync(res, 404, new { error = "Not Found" });
        }
        catch (Exception ex)
        {
            try { await WriteJsonAsync(res, 500, new { error = ex.Message }); } catch { }
        }
    }

    private static bool IsLocalOrigin(HttpListenerRequest req)
    {
        string? origin = req.Headers["Origin"];
        if (string.IsNullOrEmpty(origin)) return true;
        if (!Uri.TryCreate(origin, UriKind.Absolute, out var uri)) return false;
        return uri.Host is "127.0.0.1" or "localhost";
    }

    private byte[] LoadDashboardHtml()
    {
        string diskPath = Path.Combine(_rootDir, "desktop_clone", "Web", "dashboard.html");
        if (File.Exists(diskPath))
            return File.ReadAllBytes(diskPath);

        using var stream = Assembly.GetExecutingAssembly().GetManifestResourceStream("TideKit.Web.dashboard.html");
        if (stream is not null)
        {
            using var ms = new MemoryStream();
            stream.CopyTo(ms);
            return ms.ToArray();
        }
        return Utf8NoBom.GetBytes("<html><body><h1>TideKit Dashboard</h1><p>dashboard.html missing</p></body></html>");
    }

    private object BuildOverviewPayload(string dayParam)
    {
        var rt = _runtimeProvider();
        string todayKey = FishingReportService.GameDay(DateTimeOffset.UtcNow);
        var prices = LoadPriceMap();
        var (availableDays, sessions) = ReadLedgerSessions();

        IEnumerable<LedgerSession> selected = dayParam switch
        {
            "all" => sessions,
            "" or "today" => sessions.Where(s => s.DayKey == todayKey),
            _ => sessions.Where(s => s.DayKey == dayParam)
        };
        var list = selected.OrderByDescending(s => s.StartedAt, StringComparer.Ordinal).ToList();
        string rangeLabel = dayParam switch
        {
            "all" => $"全部 {availableDays.Count} 个游戏日累计",
            "" or "today" => $"UTC+8 每日 06:00 刷新（今日 {todayKey}）",
            _ => $"历史游戏日 {dayParam}"
        };

        int totalCatches = 0, totalCasts = 0, goldRarity = 0, purple = 0, radiant = 0, newCnt = 0, eats = 0, duration = 0;
        var mergedFish = new Dictionary<string, int>(StringComparer.Ordinal);
        var mergedRarity = new Dictionary<string, string>(StringComparer.Ordinal);
        var mergedRadiant = new Dictionary<string, int>(StringComparer.Ordinal);
        var modeStats = new Dictionary<string, (int catches, int sessions, int duration)>
        {
            ["coastal"] = (0, 0, 0),
            ["river"] = (0, 0, 0),
            ["beach"] = (0, 0, 0),
        };

        foreach (var s in list)
        {
            totalCatches += s.Catches;
            totalCasts += s.Casts;
            goldRarity += s.GoldRarityCatches;
            purple += s.PurpleCatches;
            radiant += s.RadiantCatches;
            newCnt += s.NewCatches;
            eats += s.Eats;
            duration += s.DurationSecs;

            string mk = NormalizeModeBucket(s.Mode);
            if (modeStats.TryGetValue(mk, out var cur))
                modeStats[mk] = (cur.catches + s.Catches, cur.sessions + 1, cur.duration + s.DurationSecs);

            foreach (var kv in s.Fish)
                mergedFish[kv.Key] = mergedFish.GetValueOrDefault(kv.Key) + kv.Value;
            foreach (var kv in s.FishRarity)
                if (kv.Value == "gold" || !mergedRarity.ContainsKey(kv.Key))
                    mergedRarity[kv.Key] = kv.Value;
            foreach (var kv in s.RadiantFish)
                mergedRadiant[kv.Key] = mergedRadiant.GetValueOrDefault(kv.Key) + kv.Value;
        }

        int namedSum = mergedFish.Values.Sum();
        int unidentified = Math.Max(0, totalCatches - namedSum);
        long estimatedPrice = 0;
        int unpriced = unidentified;

        var species = new List<object>();
        foreach (var kv in mergedFish)
        {
            int unit = prices.GetValueOrDefault(kv.Key, 0);
            long sub = (long)unit * kv.Value;
            if (unit > 0) estimatedPrice += sub;
            else unpriced += kv.Value;
            species.Add(new
            {
                name = kv.Key,
                count = kv.Value,
                unitPrice = unit,
                totalPrice = sub,
                rarity = mergedRarity.GetValueOrDefault(kv.Key, ""),
                radiantCount = mergedRadiant.GetValueOrDefault(kv.Key, 0)
            });
        }

        double cph = duration >= 30 ? (totalCatches * 3600.0 / duration) : 0.0;
        return new
        {
            runtime = rt,
            todayKey,
            rangeLabel,
            availableDays,
            summary = new
            {
                totalCatches,
                totalCasts,
                estimatedPrice,
                unpriced,
                catchesPerHour = Math.Round(cph, 1),
                durationSecs = duration,
                goldRarityCatches = goldRarity,
                purpleCatches = purple,
                radiantCatches = radiant,
                newCatches = newCnt,
                unidentifiedCatches = unidentified,
                eats
            },
            byMode = modeStats.ToDictionary(
                kv => kv.Key,
                kv => new { catches = kv.Value.catches, sessions = kv.Value.sessions, durationSecs = kv.Value.duration }),
            species,
            sessions = list.Select(s => new
            {
                id = s.SessionId,
                mode = s.Mode,
                modeLabel = FormatMode(s.Mode),
                startedAt = s.StartedAt,
                startedShort = FormatShortTime(s.StartedAt),
                durationSecs = s.DurationSecs,
                catches = s.Catches,
                casts = s.Casts,
                status = s.Status
            }).ToList()
        };
    }

    private string BuildExportText(string dayParam)
    {
        var todayKey = FishingReportService.GameDay(DateTimeOffset.UtcNow);
        var (_, sessions) = ReadLedgerSessions();
        var prices = LoadPriceMap();
        var list = (dayParam switch
        {
            "all" => sessions,
            "" or "today" => sessions.Where(s => s.DayKey == todayKey),
            _ => sessions.Where(s => s.DayKey == dayParam)
        }).ToList();

        var sb = new StringBuilder();
        sb.AppendLine($"===== TideKit 产物统计 ({(dayParam == "today" ? todayKey : dayParam)}) =====");
        int catches = list.Sum(s => s.Catches);
        int casts = list.Sum(s => s.Casts);
        int dur = list.Sum(s => s.DurationSecs);
        var merged = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var s in list)
            foreach (var kv in s.Fish)
                merged[kv.Key] = merged.GetValueOrDefault(kv.Key) + kv.Value;

        long totalPrice = 0;
        foreach (var kv in merged)
            totalPrice += (long)prices.GetValueOrDefault(kv.Key, 0) * kv.Value;

        sb.AppendLine($"总收获：{catches} 条/件 | 抛竿：{casts} 次 | 耗时：{dur / 60} 分钟 | 估值：{totalPrice:N0}");
        sb.AppendLine("----------------------------------------");
        foreach (var kv in merged.OrderByDescending(x => x.Value).ThenBy(x => x.Key, StringComparer.Ordinal))
        {
            int p = prices.GetValueOrDefault(kv.Key, 0);
            sb.AppendLine($"  {kv.Key,-14} x{kv.Value,-5} (单价 {p}, 小计 {(long)p * kv.Value:N0})");
        }
        return sb.ToString();
    }

    private List<object> ReadLogEntries(string source, int maxLines)
    {
        string? file = source switch
        {
            "pipeline" => Path.Combine(_rootDir, "logs", "autofish_pipeline.log"),
            "autoenter" => Path.Combine(_rootDir, "logs", "auto_enter_game.log"),
            "framework" => Path.Combine(_rootDir, "logs", "framework", "maafw.log"),
            _ => FindLatestRunnerLog()
        };
        if (string.IsNullOrEmpty(file) || !File.Exists(file))
            return new List<object>();

        var rawLines = TailFile(file, maxLines);
        var list = new List<object>(rawLines.Count);
        foreach (var line in rawLines)
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            if (source == "runner" && line.StartsWith("{", StringComparison.Ordinal))
            {
                try
                {
                    using var doc = JsonDocument.Parse(line);
                    var r = doc.RootElement;
                    string ts = GetStr(r, "time");
                    if (ts.Length >= 19) ts = ts.Substring(11, 8);
                    string state = GetStr(r, "state");
                    string msg = GetStr(r, "message");
                    string last = GetStr(r, "last_log");
                    string text = !string.IsNullOrWhiteSpace(msg) ? msg : last;
                    if (!string.IsNullOrWhiteSpace(state) && state != "running")
                        text = $"[{state}] {text}".Trim();
                    string lvl = ClassifyLogLevel(state, text);
                    list.Add(new { time = ts, level = lvl, text });
                    continue;
                }
                catch { }
            }
            list.Add(new { time = "", level = ClassifyLogLevel("", line), text = line });
        }
        return list;
    }

    private string? FindLatestRunnerLog()
    {
        string logDir = Path.Combine(_rootDir, "logs");
        if (!Directory.Exists(logDir)) return null;
        return Directory.EnumerateFiles(logDir, "runner-*.log")
            .OrderByDescending(File.GetLastWriteTimeUtc)
            .FirstOrDefault();
    }

    private static List<string> TailFile(string path, int maxLines)
    {
        try
        {
            using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            long start = Math.Max(0, fs.Length - 256 * 1024);
            fs.Seek(start, SeekOrigin.Begin);
            using var sr = new StreamReader(fs, Encoding.UTF8, detectEncodingFromByteOrderMarks: true);
            if (start > 0) sr.ReadLine(); // drop partial first line
            var all = new List<string>();
            while (sr.ReadLine() is { } line) all.Add(line);
            if (all.Count > maxLines) return all.GetRange(all.Count - maxLines, maxLines);
            return all;
        }
        catch
        {
            return new List<string>();
        }
    }

    private static string ClassifyLogLevel(string state, string text)
    {
        if (state is "failed" || text.Contains("Traceback", StringComparison.OrdinalIgnoreCase)
            || text.Contains("ERR", StringComparison.Ordinal) || text.Contains("失败", StringComparison.Ordinal))
            return "err";
        if (text.Contains("WRN", StringComparison.Ordinal) || text.Contains("超时", StringComparison.Ordinal)
            || text.Contains("暂停", StringComparison.Ordinal))
            return "warn";
        if (text.Contains("光照", StringComparison.Ordinal) || text.Contains("env=", StringComparison.Ordinal))
            return "env";
        if (state is "connected" || text.Contains("钓获", StringComparison.Ordinal) || text.Contains("ALREADY_IN_GAME", StringComparison.Ordinal)
            || text.Contains("OK|1280", StringComparison.Ordinal))
            return "ok";
        return "info";
    }

    internal static string ExtractEnvBucket(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return "";
        var m = EnvRegex.Match(text);
        return m.Success ? m.Groups[1].Value : "";
    }

    private Dictionary<string, int> LoadPriceMap()
    {
        var map = new Dictionary<string, int>(StringComparer.Ordinal);
        string p = Path.Combine(_rootDir, "resource", "data", "material_prices.json");
        if (!File.Exists(p)) return map;
        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(p, Encoding.UTF8));
            if (doc.RootElement.TryGetProperty("items", out var items) && items.ValueKind == JsonValueKind.Array)
            {
                foreach (var row in items.EnumerateArray())
                {
                    if (row.TryGetProperty("sellPrices", out var tiers) && tiers.ValueKind == JsonValueKind.Array
                        && tiers.GetArrayLength() > 0 && tiers[0].TryGetInt32(out int price) && price > 0)
                    {
                        map.TryAdd(GetStr(row, "name"), price);
                    }
                }
            }
        }
        catch { }
        return map;
    }

    private sealed record LedgerSession(
        string DayKey, string SessionId, string Mode, string StartedAt, string Status,
        int Casts, int Catches, int PurpleCatches, int GoldRarityCatches, int RadiantCatches,
        int NewCatches, int Eats, int DurationSecs,
        Dictionary<string, int> Fish, Dictionary<string, string> FishRarity, Dictionary<string, int> RadiantFish
    );

    private (List<string> Days, List<LedgerSession> Sessions) ReadLedgerSessions()
    {
        var daysSet = new HashSet<string>(StringComparer.Ordinal);
        var sessions = new List<LedgerSession>();
        string statsDir = Path.Combine(_rootDir, "config", "fishing_stats");
        if (!Directory.Exists(statsDir)) return (new List<string>(), sessions);

        foreach (var file in Directory.EnumerateFiles(statsDir, "*.json"))
        {
            try
            {
                using var fs = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                using var doc = JsonDocument.Parse(fs);
                if (!doc.RootElement.TryGetProperty("days", out var daysEl) || daysEl.ValueKind != JsonValueKind.Object)
                    continue;
                foreach (var dayProp in daysEl.EnumerateObject())
                {
                    daysSet.Add(dayProp.Name);
                    if (!dayProp.Value.TryGetProperty("sessions", out var arr) || arr.ValueKind != JsonValueKind.Array)
                        continue;
                    foreach (var el in arr.EnumerateArray())
                    {
                        sessions.Add(new LedgerSession(
                            DayKey: dayProp.Name,
                            SessionId: GetStr(el, "session_id"),
                            Mode: GetStr(el, "mode"),
                            StartedAt: GetStr(el, "started_at"),
                            Status: GetStr(el, "status"),
                            Casts: GetInt(el, "casts"),
                            Catches: GetInt(el, "catches"),
                            PurpleCatches: GetInt(el, "purple_catches"),
                            GoldRarityCatches: GetInt(el, "gold_rarity_catches"),
                            RadiantCatches: GetInt(el, "radiant_catches"),
                            NewCatches: GetInt(el, "new_catches"),
                            Eats: GetInt(el, "eats"),
                            DurationSecs: GetInt(el, "duration_secs"),
                            Fish: ReadIntMap(el, "fish"),
                            FishRarity: ReadStrMap(el, "fish_rarity"),
                            RadiantFish: ReadIntMap(el, "radiant_fish")
                        ));
                    }
                }
            }
            catch { }
        }
        return (daysSet.OrderByDescending(d => d, StringComparer.Ordinal).ToList(), sessions);
    }

    private static string NormalizeModeBucket(string mode) => mode switch
    {
        "river" or "fishing_river" => "river",
        "beach" or "beachcombing" or "自动赶海" => "beach",
        _ => "coastal"
    };

    private static string FormatMode(string mode) => mode switch
    {
        "coastal" or "fishing_coastal" => "海岸巡逻钓海鱼",
        "river" or "fishing_river" => "河鱼渔场钓河鱼",
        "beach" or "beachcombing" or "自动赶海" => "海岸自动赶海",
        _ => string.IsNullOrWhiteSpace(mode) ? "自动钓鱼" : mode
    };

    private static string FormatShortTime(string iso)
    {
        if (DateTimeOffset.TryParse(iso, CultureInfo.InvariantCulture, DateTimeStyles.None, out var dt))
            return dt.ToString("MM-dd HH:mm", CultureInfo.InvariantCulture);
        return iso.Length >= 16 ? iso.Substring(5, 11).Replace('T', ' ') : iso;
    }

    private static string GetStr(JsonElement el, string prop) =>
        el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.String ? v.GetString() ?? "" : "";

    private static int GetInt(JsonElement el, string prop) =>
        el.TryGetProperty(prop, out var v) && v.ValueKind == JsonValueKind.Number && v.TryGetInt32(out int n) ? n : 0;

    private static Dictionary<string, int> ReadIntMap(JsonElement el, string prop)
    {
        var map = new Dictionary<string, int>(StringComparer.Ordinal);
        if (!el.TryGetProperty(prop, out var obj) || obj.ValueKind != JsonValueKind.Object) return map;
        foreach (var p in obj.EnumerateObject())
        {
            if (p.Value.ValueKind == JsonValueKind.Number && p.Value.TryGetInt32(out int n) && n > 0)
                map[p.Name] = n;
            else if (p.Value.ValueKind == JsonValueKind.Object && p.Value.TryGetProperty("count", out var c) && c.TryGetInt32(out int cn) && cn > 0)
                map[p.Name] = cn;
        }
        return map;
    }

    private static Dictionary<string, string> ReadStrMap(JsonElement el, string prop)
    {
        var map = new Dictionary<string, string>(StringComparer.Ordinal);
        if (!el.TryGetProperty(prop, out var obj) || obj.ValueKind != JsonValueKind.Object) return map;
        foreach (var p in obj.EnumerateObject())
            if (p.Value.ValueKind == JsonValueKind.String && !string.IsNullOrEmpty(p.Value.GetString()))
                map[p.Name] = p.Value.GetString()!;
        return map;
    }

    private static async Task WriteJsonAsync(HttpListenerResponse res, int statusCode, object payload)
    {
        byte[] data = Utf8NoBom.GetBytes(JsonSerializer.Serialize(payload, JsonOpts));
        await WriteBytesAsync(res, statusCode, "application/json; charset=utf-8", data);
    }

    private static async Task WriteBytesAsync(HttpListenerResponse res, int statusCode, string contentType, byte[] data)
    {
        res.StatusCode = statusCode;
        res.ContentType = contentType;
        res.ContentLength64 = data.Length;
        await res.OutputStream.WriteAsync(data, 0, data.Length);
        res.OutputStream.Close();
    }

    public static bool RunSelfTest(string rootDir, out string summary)
    {
        using var srv = new WebDashboardServer(
            rootDir,
            () => new WebRuntimeSnapshot(true, 2, true, 1234, "fishing_coastal", "海岸巡逻钓海鱼", "running", "测试运行中", "env=night_bright", "night_bright"));
        if (!srv.Start(preferredPort: 18960, maxAttempts: 20))
        {
            summary = "Failed to bind local loopback port";
            return false;
        }
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
        var html = http.GetStringAsync(srv.BaseUrl).GetAwaiter().GetResult();
        var ov = http.GetStringAsync(srv.BaseUrl + "api/overview?day=today").GetAwaiter().GetResult();
        var logs = http.GetStringAsync(srv.BaseUrl + "api/logs?source=runner&lines=20").GetAwaiter().GetResult();
        var cfg = http.GetStringAsync(srv.BaseUrl + "api/config").GetAwaiter().GetResult();
        bool ok = html.Contains("TideKit 控制台") && ov.Contains("night_bright") && logs.Contains("entries") && cfg.Contains("fishing_coastal");
        summary = $"port={srv.Port} htmlLen={html.Length} ovLen={ov.Length} logsLen={logs.Length} cfgLen={cfg.Length}";
        return ok;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try { _cts.Cancel(); } catch { }
        try { _listener.Stop(); } catch { }
        try { _listener.Close(); } catch { }
        try { _loopTask?.Wait(800); } catch { }
        _cts.Dispose();
    }
}
