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
    private static readonly Regex MonthRegex = new(@"^\d{4}-\d{2}$", RegexOptions.Compiled);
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
            if (method == "GET" && path == "/api/diary")
            {
                string month = req.QueryString["month"] ?? "";
                await WriteJsonAsync(res, 200, BuildDiaryPayload(month));
                return;
            }
            if (method == "GET" && path == "/api/logs")
            {
                string source = req.QueryString["source"] ?? "runner";
                int lines = int.TryParse(req.QueryString["lines"], out int n) ? Math.Clamp(n, 20, 1000) : 300;
                await WriteJsonAsync(res, 200, new { source, entries = ReadLogEntries(source, lines) });
                return;
            }
            if (method == "GET" && path == "/api/morning")
            {
                var mc = MorningGuardSettings.Load(_rootDir);
                await WriteJsonAsync(res, 200, new
                {
                    task = mc.Task,
                    taskLabel = MorningGuardSettings.GetTaskLabel(mc.Task),
                    paused = mc.Paused,
                    shutdownOnBattery = mc.ShutdownOnBattery
                });
                return;
            }
            if (method == "POST" && path == "/api/morning")
            {
                using var reader = new StreamReader(req.InputStream, Utf8NoBom);
                var body = JsonNode.Parse(await reader.ReadToEndAsync())?.AsObject();
                if (body is null)
                {
                    await WriteJsonAsync(res, 400, new { error = "参数格式无效" });
                    return;
                }
                string? task = body["task"]?.GetValue<string>();
                bool? paused = body["paused"]?.GetValue<bool>();
                bool? shutdown = body["shutdownOnBattery"]?.GetValue<bool>();
                var saved = MorningGuardSettings.Save(_rootDir, task: task, paused: paused, shutdownOnBattery: shutdown);
                await WriteJsonAsync(res, 200, new
                {
                    ok = true,
                    task = saved.Task,
                    taskLabel = MorningGuardSettings.GetTaskLabel(saved.Task),
                    paused = saved.Paused,
                    shutdownOnBattery = saved.ShutdownOnBattery
                });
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
                if (node is null || node["tasks"] is not JsonObject tasksObj)
                {
                    await WriteJsonAsync(res, 400, new { error = "配置格式无效" });
                    return;
                }
                foreach (var kv in tasksObj)
                {
                    if (kv.Value is JsonObject taskObj)
                    {
                        taskObj.Remove("auto_claim_footprints");
                        taskObj.Remove("close_game");
                    }
                }
                string cfgPath = Path.Combine(_rootDir, "config", "suite_config.json");
                Directory.CreateDirectory(Path.GetDirectoryName(cfgPath)!);
                string tmp = cfgPath + ".tmp";
                await File.WriteAllTextAsync(tmp, node.ToJsonString(PrettyJsonOpts), Utf8NoBom);
                File.Move(tmp, cfgPath, true);
                await WriteJsonAsync(res, 200, new { ok = true });
                return;
            }
            if (method == "POST" && path == "/api/stats/clear")
            {
                var rt = _runtimeProvider();
                if (rt.State is "running" or "starting" or "connecting" or "stopping")
                {
                    await WriteJsonAsync(res, 409, new { error = "当前有任务正在运行，请先安全停止后再清空记录" });
                    return;
                }
                var (ok, msg, backupPath) = ClearStatsWithBackup();
                await WriteJsonAsync(res, ok ? 200 : 400, new { ok, message = msg, backupPath, error = ok ? null : msg });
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
                string month = req.QueryString["month"] ?? "";
                bool download = req.QueryString["download"] == "1";
                string text = BuildExportText(day, month);
                if (download)
                {
                    string tag = MonthRegex.IsMatch(month) ? month : day;
                    string fname = $"tidekit_report_{tag}.txt";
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
        var ledger = ReadLedger();

        IEnumerable<LedgerSession> selected = dayParam switch
        {
            "all" => ledger.Sessions,
            "" or "today" => ledger.Sessions.Where(s => s.DayKey == todayKey),
            _ => ledger.Sessions.Where(s => s.DayKey == dayParam)
        };
        var list = selected.OrderByDescending(s => s.StartedAt, StringComparer.Ordinal).ToList();
        string rangeLabel = dayParam switch
        {
            "all" => $"全部 {ledger.Days.Count} 个游戏日累计",
            "" or "today" => $"UTC+8 每日 06:00 刷新（今日 {todayKey}）",
            _ => $"历史游戏日 {dayParam}"
        };

        int totalCatches = 0, totalCasts = 0, goldRarity = 0, purple = 0, radiant = 0, newCnt = 0, eats = 0, duration = 0;
        var mergedFish = new Dictionary<string, int>(StringComparer.Ordinal);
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
        }

        int namedSum = mergedFish.Values.Sum();
        int unidentified = Math.Max(0, totalCatches - namedSum);
        long estimatedPrice = 0;
        int unpriced = unidentified;

        foreach (var kv in mergedFish)
        {
            int unit = prices.GetValueOrDefault(kv.Key, 0);
            if (unit > 0) estimatedPrice += (long)unit * kv.Value;
            else unpriced += kv.Value;
        }

        double cph = duration >= 30 ? (totalCatches * 3600.0 / duration) : 0.0;
        return new
        {
            runtime = rt,
            todayKey,
            rangeLabel,
            availableDays = ledger.Days,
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
                newCatches = newCnt
            },
            byMode = modeStats.ToDictionary(
                kv => kv.Key,
                kv => new { catches = kv.Value.catches, sessions = kv.Value.sessions, durationSecs = kv.Value.duration })
        };
    }

    private object BuildDiaryPayload(string monthParam)
    {
        string todayKey = FishingReportService.GameDay(DateTimeOffset.UtcNow);
        string todayMonth = todayKey.Length >= 7 ? todayKey.Substring(0, 7) : DateTime.Now.ToString("yyyy-MM", CultureInfo.InvariantCulture);
        string month = MonthRegex.IsMatch(monthParam) ? monthParam : todayMonth;
        var ledger = ReadLedger();

        var availableMonths = ledger.Days
            .Where(d => d.Length >= 7)
            .Select(d => d.Substring(0, 7))
            .Append(todayMonth)
            .Distinct(StringComparer.Ordinal)
            .OrderByDescending(m => m, StringComparer.Ordinal)
            .ToList();

        // Full-cycle (all-time) aggregation
        int allCatches = 0, allCasts = 0, allGoldRarity = 0, allPurple = 0, allRadiant = 0, allGoldEdge = 0, allNew = 0;
        int allEscaped = 0, allTimeouts = 0, allDuration = 0;
        double bestSessionRate = ledger.BestCatchesPerHour;
        var allSpeciesCount = new Dictionary<string, int>(StringComparer.Ordinal);
        var allSpeciesRarity = new Dictionary<string, string>(StringComparer.Ordinal);
        var allSpeciesRadiant = new Dictionary<string, int>(StringComparer.Ordinal);
        var allSpeciesLast = new Dictionary<string, string>(StringComparer.Ordinal);
        var allActiveDaySet = new HashSet<string>(StringComparer.Ordinal);

        foreach (var kv in ledger.TotalFishMeta)
        {
            if (!string.IsNullOrEmpty(kv.Value.Rarity))
                allSpeciesRarity[kv.Key] = kv.Value.Rarity;
            if (!string.IsNullOrEmpty(kv.Value.LastCaughtAt))
                allSpeciesLast[kv.Key] = kv.Value.LastCaughtAt;
        }

        foreach (var s in ledger.Sessions)
        {
            allCatches += s.Catches;
            allCasts += s.Casts;
            allGoldRarity += s.GoldRarityCatches;
            allPurple += s.PurpleCatches;
            allRadiant += s.RadiantCatches;
            allGoldEdge += s.GoldCatches;
            allNew += s.NewCatches;
            allEscaped += s.Escaped;
            allTimeouts += s.Timeouts;
            allDuration += s.DurationSecs;
            if (s.Catches > 0 || s.Casts > 0) allActiveDaySet.Add(s.DayKey);

            if (s.DurationSecs >= 180 && s.Catches > 0)
            {
                double r = s.Catches * 3600.0 / s.DurationSecs;
                if (r > bestSessionRate) bestSessionRate = r;
            }

            string sessionTs = !string.IsNullOrEmpty(s.UpdatedAt) ? s.UpdatedAt : (!string.IsNullOrEmpty(s.EndedAt) ? s.EndedAt : s.StartedAt);
            foreach (var fk in s.Fish)
            {
                allSpeciesCount[fk.Key] = allSpeciesCount.GetValueOrDefault(fk.Key) + fk.Value;
                if (!string.IsNullOrEmpty(sessionTs) &&
                    (!allSpeciesLast.TryGetValue(fk.Key, out var prevTs) || string.CompareOrdinal(sessionTs, prevTs) > 0))
                {
                    allSpeciesLast[fk.Key] = sessionTs;
                }
            }
            foreach (var rk in s.FishRarity)
            {
                if (rk.Value == "gold" || !allSpeciesRarity.ContainsKey(rk.Key))
                    allSpeciesRarity[rk.Key] = rk.Value;
            }
            foreach (var rad in s.RadiantFish)
            {
                allSpeciesRadiant[rad.Key] = allSpeciesRadiant.GetValueOrDefault(rad.Key) + rad.Value;
            }
        }

        int identifiedCatches = allSpeciesCount.Values.Sum();
        int goldSpeciesCount = allSpeciesCount.Keys.Count(k => allSpeciesRarity.GetValueOrDefault(k) == "gold");
        int purpleSpeciesCount = allSpeciesCount.Keys.Count(k => allSpeciesRarity.GetValueOrDefault(k) == "purple");
        double allRate = allDuration >= 30 ? (allCatches * 3600.0 / allDuration) : 0.0;
        int allCatchRatePct = allCasts > 0 ? (int)Math.Round(allCatches * 100.0 / allCasts) : 0;
        int goldEdgePct = allCatches > 0 ? (int)Math.Round(allGoldEdge * 100.0 / allCatches) : 0;

        int denom = Math.Max(1, identifiedCatches);
        var allTimeRanking = allSpeciesCount
            .Select(kv =>
            {
                string lastIso = allSpeciesLast.GetValueOrDefault(kv.Key, "");
                return new
                {
                    name = kv.Key,
                    count = kv.Value,
                    pct = Math.Round(kv.Value * 100.0 / denom, 1),
                    rarity = allSpeciesRarity.GetValueOrDefault(kv.Key, ""),
                    radiantCount = allSpeciesRadiant.GetValueOrDefault(kv.Key, 0),
                    lastCaughtAt = lastIso,
                    lastCaughtDisplay = FormatFullDateTime(lastIso)
                };
            })
            .OrderByDescending(x => x.count)
            .ThenBy(x => x.name, StringComparer.Ordinal)
            .ToList();

        // Month-scoped aggregation
        var monthSessionsRaw = ledger.Sessions
            .Where(s => s.DayKey.StartsWith(month + "-", StringComparison.Ordinal))
            .OrderByDescending(s => s.StartedAt, StringComparer.Ordinal)
            .ToList();

        int mCatches = 0, mCasts = 0, mGoldRarity = 0, mPurple = 0, mRadiant = 0, mGoldEdge = 0, mNew = 0;
        int mEscaped = 0, mTimeouts = 0, mDuration = 0;
        var mFish = new Dictionary<string, int>(StringComparer.Ordinal);
        var mActiveDays = new HashSet<string>(StringComparer.Ordinal);
        var byDay = new Dictionary<string, DayBucket>(StringComparer.Ordinal);

        foreach (var s in monthSessionsRaw)
        {
            mCatches += s.Catches;
            mCasts += s.Casts;
            mGoldRarity += s.GoldRarityCatches;
            mPurple += s.PurpleCatches;
            mRadiant += s.RadiantCatches;
            mGoldEdge += s.GoldCatches;
            mNew += s.NewCatches;
            mEscaped += s.Escaped;
            mTimeouts += s.Timeouts;
            mDuration += s.DurationSecs;
            if (s.Catches > 0 || s.Casts > 0) mActiveDays.Add(s.DayKey);

            if (!byDay.TryGetValue(s.DayKey, out var b))
            {
                b = new DayBucket();
                byDay[s.DayKey] = b;
            }
            b.Catches += s.Catches;
            b.Casts += s.Casts;
            b.GoldRarity += s.GoldRarityCatches;
            b.Purple += s.PurpleCatches;
            b.Radiant += s.RadiantCatches;
            b.DurationSecs += s.DurationSecs;

            foreach (var fk in s.Fish)
            {
                mFish[fk.Key] = mFish.GetValueOrDefault(fk.Key) + fk.Value;
                b.Species[fk.Key] = b.Species.GetValueOrDefault(fk.Key) + fk.Value;
            }
        }

        var topSpecies = mFish
            .OrderByDescending(kv => kv.Value)
            .ThenBy(kv => kv.Key, StringComparer.Ordinal)
            .FirstOrDefault();

        double mRate = mDuration >= 30 ? (mCatches * 3600.0 / mDuration) : 0.0;
        int mCatchRatePct = mCasts > 0 ? (int)Math.Round(mCatches * 100.0 / mCasts) : 0;

        int year = int.Parse(month.Substring(0, 4), CultureInfo.InvariantCulture);
        int mon = int.Parse(month.Substring(5, 2), CultureInfo.InvariantCulture);
        int daysInMonth = DateTime.DaysInMonth(year, mon);

        var calendarDays = new List<object>(daysInMonth);
        for (int d = 1; d <= daysInMonth; d++)
        {
            string dk = $"{month}-{d:00}";
            byDay.TryGetValue(dk, out var b);
            int catches = b?.Catches ?? 0;
            int dur = b?.DurationSecs ?? 0;
            int gold = b?.GoldRarity ?? 0;
            int purp = b?.Purple ?? 0;
            int rad = b?.Radiant ?? 0;
            double rate = dur >= 30 ? Math.Round(catches * 3600.0 / dur, 1) : 0.0;
            calendarDays.Add(new
            {
                date = dk,
                day = d,
                catches,
                purpleGold = gold + purp,
                goldRarity = gold,
                purple = purp,
                radiant = rad,
                durationSecs = dur,
                rate,
                species = b?.Species ?? new Dictionary<string, int>()
            });
        }

        var monthSessions = monthSessionsRaw.Select(s =>
        {
            double sRate = s.DurationSecs >= 30 ? Math.Round(s.Catches * 3600.0 / s.DurationSecs, 1) : 0.0;
            var spList = s.Fish
                .Select(kv => new
                {
                    name = kv.Key,
                    count = kv.Value,
                    rarity = s.FishRarity.GetValueOrDefault(kv.Key, allSpeciesRarity.GetValueOrDefault(kv.Key, "")),
                    radiantCount = s.RadiantFish.GetValueOrDefault(kv.Key, 0)
                })
                .OrderByDescending(x => x.rarity == "gold" ? 2 : x.rarity == "purple" ? 1 : 0)
                .ThenByDescending(x => x.count)
                .ThenBy(x => x.name, StringComparer.Ordinal)
                .ToList();

            return new
            {
                dayKey = s.DayKey,
                id = s.SessionId,
                mode = s.Mode,
                modeBucket = NormalizeModeBucket(s.Mode),
                modeLabel = FormatShortMode(s.Mode),
                startedAt = s.StartedAt,
                startedTime = FormatClockTime(s.StartedAt),
                status = s.Status,
                catches = s.Catches,
                casts = s.Casts,
                durationSecs = s.DurationSecs,
                rate = sRate,
                goldRarity = s.GoldRarityCatches,
                purple = s.PurpleCatches,
                radiant = s.RadiantCatches,
                goldEdge = s.GoldCatches,
                newCatches = s.NewCatches,
                eats = s.Eats,
                escaped = s.Escaped,
                timeouts = s.Timeouts,
                species = spList
            };
        }).ToList();

        return new
        {
            todayKey,
            month,
            year,
            monthNum = mon,
            firstWeekdayMon0 = ((int)new DateTime(year, mon, 1).DayOfWeek + 6) % 7,
            daysInMonth,
            availableMonths,
            availableDays = ledger.Days,
            monthSummary = new
            {
                catches = mCatches,
                casts = mCasts,
                catchRate = mCatchRatePct,
                goldRarity = mGoldRarity,
                purple = mPurple,
                radiant = mRadiant,
                goldEdge = mGoldEdge,
                newCatches = mNew,
                escaped = mEscaped,
                timeouts = mTimeouts,
                durationSecs = mDuration,
                catchesPerHour = Math.Round(mRate, 1),
                activeDays = mActiveDays.Count,
                topSpeciesName = topSpecies.Key ?? "",
                topSpeciesCount = topSpecies.Value,
                monthSpeciesCount = mFish.Count,
                totalKnownSpecies = allSpeciesCount.Count
            },
            calendarDays,
            monthSessions,
            allTime = new
            {
                catches = allCatches,
                casts = allCasts,
                catchRate = allCatchRatePct,
                goldRarity = allGoldRarity,
                purple = allPurple,
                radiant = allRadiant,
                goldEdge = allGoldEdge,
                goldEdgePct,
                newCatches = allNew,
                escaped = allEscaped,
                timeouts = allTimeouts,
                durationSecs = allDuration,
                catchesPerHour = Math.Round(allRate, 1),
                bestCatchesPerHour = Math.Round(bestSessionRate, 1),
                totalSessions = ledger.Sessions.Count,
                recordedDays = ledger.Days.Count,
                activeDays = allActiveDaySet.Count,
                speciesTotal = allSpeciesCount.Count,
                goldSpeciesCount,
                purpleSpeciesCount,
                identifiedCatches
            },
            allTimeRanking
        };
    }

    private (bool Ok, string Message, string BackupPath) ClearStatsWithBackup()
    {
        string statsDir = Path.Combine(_rootDir, "config", "fishing_stats");
        if (!Directory.Exists(statsDir))
            return (true, "当前暂无渔获记录", "");

        var files = Directory.EnumerateFiles(statsDir, "*.json").ToList();
        if (files.Count == 0)
            return (true, "当前暂无渔获记录", "");

        string stamp = DateTime.Now.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
        string backupDir = Path.Combine(_rootDir, "cache", $"fishing_stats_backup_{stamp}");
        Directory.CreateDirectory(backupDir);
        foreach (var file in files)
        {
            string dest = Path.Combine(backupDir, Path.GetFileName(file));
            File.Copy(file, dest, true);
            File.Delete(file);
        }
        return (true, $"已清空记录（原数据已自动备份至 cache/fishing_stats_backup_{stamp}）", backupDir);
    }

    private string BuildExportText(string dayParam, string monthParam)
    {
        var todayKey = FishingReportService.GameDay(DateTimeOffset.UtcNow);
        var ledger = ReadLedger();
        var prices = LoadPriceMap();
        bool useMonth = MonthRegex.IsMatch(monthParam);

        var list = (useMonth
            ? ledger.Sessions.Where(s => s.DayKey.StartsWith(monthParam + "-", StringComparison.Ordinal))
            : dayParam switch
            {
                "all" => ledger.Sessions,
                "" or "today" => ledger.Sessions.Where(s => s.DayKey == todayKey),
                _ => ledger.Sessions.Where(s => s.DayKey == dayParam)
            }).ToList();

        string label = useMonth ? monthParam : (dayParam is "" or "today" ? todayKey : dayParam);
        var sb = new StringBuilder();
        sb.AppendLine($"===== TideKit 渔获日报 ({label}) =====");
        int catches = list.Sum(s => s.Catches);
        int casts = list.Sum(s => s.Casts);
        int gold = list.Sum(s => s.GoldRarityCatches);
        int purple = list.Sum(s => s.PurpleCatches);
        int radiant = list.Sum(s => s.RadiantCatches);
        int dur = list.Sum(s => s.DurationSecs);
        var merged = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (var s in list)
            foreach (var kv in s.Fish)
                merged[kv.Key] = merged.GetValueOrDefault(kv.Key) + kv.Value;

        long totalPrice = 0;
        foreach (var kv in merged)
            totalPrice += (long)prices.GetValueOrDefault(kv.Key, 0) * kv.Value;

        string rateTxt = dur >= 30 ? $"{(catches * 3600.0 / dur):F1} 条/小时" : "-";
        sb.AppendLine($"总收获：{catches} 条 | 抛竿：{casts} 次 | 金色：{gold} · 紫色：{purple} · 焕彩：{radiant}");
        sb.AppendLine($"累计耗时：{dur / 3600} 小时 {(dur % 3600) / 60} 分钟 | 平均效率：{rateTxt} | 估值：{totalPrice:N0}");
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
            if (start > 0) sr.ReadLine();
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

    private sealed class DayBucket
    {
        public int Catches;
        public int Casts;
        public int GoldRarity;
        public int Purple;
        public int Radiant;
        public int DurationSecs;
        public Dictionary<string, int> Species = new(StringComparer.Ordinal);
    }

    private sealed record FishMeta(string Rarity, string LastCaughtAt);

    private sealed record LedgerSession(
        string DayKey, string SessionId, string Mode, string StartedAt, string UpdatedAt, string EndedAt, string Status,
        int Casts, int Catches, int GoldCatches, int PurpleCatches, int GoldRarityCatches, int RadiantCatches,
        int NewCatches, int Eats, int Escaped, int Timeouts, int DurationSecs,
        Dictionary<string, int> Fish, Dictionary<string, string> FishRarity, Dictionary<string, int> RadiantFish
    );

    private sealed record LedgerSnapshot(
        List<string> Days,
        List<LedgerSession> Sessions,
        Dictionary<string, FishMeta> TotalFishMeta,
        double BestCatchesPerHour
    );

    private LedgerSnapshot ReadLedger()
    {
        var daysSet = new HashSet<string>(StringComparer.Ordinal);
        var sessions = new List<LedgerSession>();
        var totalFishMeta = new Dictionary<string, FishMeta>(StringComparer.Ordinal);
        double bestCph = 0.0;

        string statsDir = Path.Combine(_rootDir, "config", "fishing_stats");
        if (!Directory.Exists(statsDir))
            return new LedgerSnapshot(new List<string>(), sessions, totalFishMeta, 0.0);

        foreach (var file in Directory.EnumerateFiles(statsDir, "*.json"))
        {
            try
            {
                using var fs = new FileStream(file, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                using var doc = JsonDocument.Parse(fs);

                if (doc.RootElement.TryGetProperty("totals", out var totalsEl) && totalsEl.ValueKind == JsonValueKind.Object)
                {
                    if (totalsEl.TryGetProperty("best_catches_per_hour", out var bestEl) && bestEl.ValueKind == JsonValueKind.Number && bestEl.TryGetDouble(out double b) && b > bestCph)
                        bestCph = b;

                    if (totalsEl.TryGetProperty("fish", out var tf) && tf.ValueKind == JsonValueKind.Object)
                    {
                        foreach (var prop in tf.EnumerateObject())
                        {
                            if (prop.Value.ValueKind != JsonValueKind.Object) continue;
                            string rar = GetStr(prop.Value, "rarity");
                            string last = GetStr(prop.Value, "last_caught_at");
                            if (!totalFishMeta.TryGetValue(prop.Name, out var prev))
                            {
                                totalFishMeta[prop.Name] = new FishMeta(rar, last);
                            }
                            else
                            {
                                string mergedRar = rar == "gold" ? "gold" : (!string.IsNullOrEmpty(prev.Rarity) ? prev.Rarity : rar);
                                string mergedLast = string.CompareOrdinal(last, prev.LastCaughtAt) > 0 ? last : prev.LastCaughtAt;
                                totalFishMeta[prop.Name] = new FishMeta(mergedRar, mergedLast);
                            }
                        }
                    }
                }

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
                            UpdatedAt: GetStr(el, "updated_at"),
                            EndedAt: GetStr(el, "ended_at"),
                            Status: GetStr(el, "status"),
                            Casts: GetInt(el, "casts"),
                            Catches: GetInt(el, "catches"),
                            GoldCatches: GetInt(el, "gold_catches"),
                            PurpleCatches: GetInt(el, "purple_catches"),
                            GoldRarityCatches: GetInt(el, "gold_rarity_catches"),
                            RadiantCatches: GetInt(el, "radiant_catches"),
                            NewCatches: GetInt(el, "new_catches"),
                            Eats: GetInt(el, "eats"),
                            Escaped: GetInt(el, "escaped"),
                            Timeouts: GetInt(el, "timeouts"),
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
        return new LedgerSnapshot(
            daysSet.OrderByDescending(d => d, StringComparer.Ordinal).ToList(),
            sessions,
            totalFishMeta,
            bestCph
        );
    }

    private static string NormalizeModeBucket(string mode) => mode switch
    {
        "river" or "fishing_river" => "river",
        "beach" or "beachcombing" or "自动赶海" => "beach",
        _ => "coastal"
    };

    private static string FormatShortMode(string mode) => mode switch
    {
        "coastal" or "fishing_coastal" => "海岸巡逻",
        "river" or "fishing_river" => "河鱼渔场",
        "beach" or "beachcombing" or "自动赶海" => "海岸赶海",
        _ => string.IsNullOrWhiteSpace(mode) ? "自动钓鱼" : mode
    };

    private static string FormatClockTime(string iso)
    {
        if (DateTimeOffset.TryParse(iso, CultureInfo.InvariantCulture, DateTimeStyles.None, out var dt))
            return dt.ToString("HH:mm:ss", CultureInfo.InvariantCulture);
        return iso.Length >= 19 ? iso.Substring(11, 8) : iso;
    }

    private static string FormatFullDateTime(string iso)
    {
        if (string.IsNullOrWhiteSpace(iso)) return "";
        if (DateTimeOffset.TryParse(iso, CultureInfo.InvariantCulture, DateTimeStyles.None, out var dt))
            return dt.ToString("yyyy/MM/dd HH:mm:ss", CultureInfo.InvariantCulture);
        return iso.Replace('-', '/').Replace('T', ' ');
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
        var diary = http.GetStringAsync(srv.BaseUrl + "api/diary").GetAwaiter().GetResult();
        var logs = http.GetStringAsync(srv.BaseUrl + "api/logs?source=runner&lines=20").GetAwaiter().GetResult();
        var cfg = http.GetStringAsync(srv.BaseUrl + "api/config").GetAwaiter().GetResult();
        var morning = http.GetStringAsync(srv.BaseUrl + "api/morning").GetAwaiter().GetResult();
        bool ok = html.Contains("TideKit 控制台")
            && html.Contains("渔获日报")
            && ov.Contains("night_bright")
            && diary.Contains("monthSummary")
            && diary.Contains("allTimeRanking")
            && logs.Contains("entries")
            && cfg.Contains("fishing_coastal")
            && morning.Contains("taskLabel")
            && !cfg.Contains("auto_claim_footprints")
            && !cfg.Contains("close_game");
        summary = $"port={srv.Port} htmlLen={html.Length} ovLen={ov.Length} diaryLen={diary.Length} logsLen={logs.Length} cfgLen={cfg.Length}";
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
