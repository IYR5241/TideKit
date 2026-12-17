using System.Text;
using System.Text.Json;

namespace StarryCoastSuite;

internal sealed record FishItemSummary(
    string Name,
    int Count,
    string Rarity, // "gold", "purple", ""
    int RadiantCount
);

internal sealed record FishingHarvestReport(
    string Title,
    string TriggerSource,
    string TimeRangeText,
    string ModesText,
    int TotalCatches,
    int TotalCasts,
    long EstimatedPrice,
    int Unpriced,
    int GoldRarityCatches,
    int PurpleCatches,
    int RadiantCatches,
    int NewCatches,
    int UnidentifiedCatches,
    int Eats,
    int DurationSecs,
    List<FishItemSummary> Species,
    string PlainText,
    string? SavedFilePath
);

internal sealed class FishingReportService
{
    private sealed record SessionRecord(
        string Key,
        string SessionId,
        string Mode,
        string StartedAt,
        string EndedAt,
        string Status,
        string StopReason,
        int Casts,
        int Catches,
        int PurpleCatches,
        int GoldRarityCatches,
        int RadiantCatches,
        int NewCatches,
        int Eats,
        int DurationSecs,
        Dictionary<string, int> Fish,
        Dictionary<string, string> FishRarity,
        Dictionary<string, int> RadiantFish
    );

    private readonly string _suiteRoot;
    private readonly string _statsDir;
    private readonly string _reportsDir;
    private readonly object _sync = new();
    private Dictionary<string, SessionRecord> _committedSnapshot = new(StringComparer.Ordinal);
    private bool _baselineInitialized;

    public string ReportsDir => _reportsDir;

    public FishingReportService(string suiteRoot)
    {
        _suiteRoot = suiteRoot;
        _statsDir = Path.Combine(suiteRoot, "config", "fishing_stats");
        _reportsDir = Path.Combine(suiteRoot, "钓鱼产物记录");
    }

    public void CaptureBaseline()
    {
        lock (_sync)
        {
            _committedSnapshot = ReadAllSessions();
            _baselineInitialized = true;
        }
    }

    /// <summary>
    /// Collect unreported catches since the baseline/last report.
    /// Returns null if total new catches == 0 (never pops up when no fish were caught).
    /// </summary>
    public FishingHarvestReport? CollectDeltaReport(
        string triggerSource,
        bool onlyFinishedSessions,
        bool saveToFile,
        bool commitSnapshot = true)
    {
        lock (_sync)
        {
            if (!_baselineInitialized)
            {
                _committedSnapshot = ReadAllSessions();
                _baselineInitialized = true;
                return null;
            }

            var current = ReadAllSessions();
            var changed = new List<(SessionRecord Current, SessionRecord? Prev)>();

            foreach (var kv in current)
            {
                var cur = kv.Value;
                _committedSnapshot.TryGetValue(kv.Key, out var prev);

                int prevCatches = prev?.Catches ?? 0;
                int deltaCatches = cur.Catches - prevCatches;
                if (deltaCatches <= 0)
                    continue;

                if (onlyFinishedSessions && cur.Status.Equals("running", StringComparison.OrdinalIgnoreCase))
                    continue;

                changed.Add((cur, prev));
            }

            if (changed.Count == 0)
                return null;

            var report = BuildReportFromDeltas(
                title: "本次钓鱼与赶海产物汇总",
                triggerSource: triggerSource,
                changed: changed,
                saveToFile: saveToFile);

            if (report is null || report.TotalCatches <= 0)
                return null;

            if (commitSnapshot)
            {
                foreach (var (cur, _) in changed)
                {
                    _committedSnapshot[cur.Key] = cur;
                }
            }

            return report;
        }
    }

    /// <summary>
    /// Build a full report for today's game-day ledger (06:00 server day reset), for on-demand viewing.
    /// </summary>
    public FishingHarvestReport? BuildTodayReport(bool saveToFile = false)
    {
        string dayKey = GameDay(DateTimeOffset.UtcNow);

        var all = ReadAllSessions(filterDayKey: dayKey);
        var entries = all.Values
            .Where(s => s.Catches > 0)
            .Select(s => (Current: s, Prev: (SessionRecord?)null))
            .ToList();

        if (entries.Count == 0)
            return null;

        return BuildReportFromDeltas(
            title: $"今日钓鱼与赶海产物汇总（游戏日 {dayKey}）",
            triggerSource: "手动查看今日产物",
            changed: entries,
            saveToFile: saveToFile);
    }

    internal static string GameDay(DateTimeOffset instant) =>
        instant.ToOffset(TimeSpan.FromHours(8)).AddHours(-6).ToString("yyyy-MM-dd",
            System.Globalization.CultureInfo.InvariantCulture);

    // Only the shared session ledger contributes quantities. The additional
    // beach file contains the same catches, so adding it would double count.
    private (long Amount, int Missing) Estimate(List<FishItemSummary> items, int unidentified)
    {
        var prices = new Dictionary<string, int>(StringComparer.Ordinal);
        using var doc = TryReadJsonWithRetry(Path.Combine(_suiteRoot, "resource", "data", "material_prices.json"));
        if (doc != null && doc.RootElement.TryGetProperty("items", out var rows))
        {
            foreach (var row in rows.EnumerateArray())
            {
                if (row.TryGetProperty("sellPrices", out var tiers) && tiers.ValueKind == JsonValueKind.Array &&
                    tiers.GetArrayLength() > 0 && tiers[0].TryGetInt32(out int price) && price > 0)
                    prices.TryAdd(GetStr(row, "name"), price);
            }
        }
        long total = 0;
        foreach (var item in items)
        {
            if (prices.TryGetValue(item.Name, out var price)) total += (long)item.Count * price;
            else unidentified += item.Count;
        }
        return (total, unidentified);
    }

    private FishingHarvestReport? BuildReportFromDeltas(
        string title,
        string triggerSource,
        List<(SessionRecord Current, SessionRecord? Prev)> changed,
        bool saveToFile)
    {
        int totalCatches = 0;
        int totalCasts = 0;
        int totalPurple = 0;
        int totalGoldRarity = 0;
        int totalRadiant = 0;
        int totalNew = 0;
        int totalEats = 0;
        int totalDuration = 0;

        var mergedFish = new Dictionary<string, int>(StringComparer.Ordinal);
        var mergedRarity = new Dictionary<string, string>(StringComparer.Ordinal);
        var mergedRadiant = new Dictionary<string, int>(StringComparer.Ordinal);
        var modes = new HashSet<string>(StringComparer.Ordinal);
        string? earliestStart = null;
        string? latestEnd = null;

        foreach (var (cur, prev) in changed)
        {
            int dCatches = Math.Max(0, cur.Catches - (prev?.Catches ?? 0));
            if (dCatches <= 0) continue;

            totalCatches += dCatches;
            totalCasts += Math.Max(0, cur.Casts - (prev?.Casts ?? 0));
            totalPurple += Math.Max(0, cur.PurpleCatches - (prev?.PurpleCatches ?? 0));
            totalGoldRarity += Math.Max(0, cur.GoldRarityCatches - (prev?.GoldRarityCatches ?? 0));
            totalRadiant += Math.Max(0, cur.RadiantCatches - (prev?.RadiantCatches ?? 0));
            totalNew += Math.Max(0, cur.NewCatches - (prev?.NewCatches ?? 0));
            totalEats += Math.Max(0, cur.Eats - (prev?.Eats ?? 0));
            totalDuration += Math.Max(0, cur.DurationSecs - (prev?.DurationSecs ?? 0));
            modes.Add(FormatMode(cur.Mode));

            if (!string.IsNullOrWhiteSpace(cur.StartedAt) &&
                (earliestStart is null || string.CompareOrdinal(cur.StartedAt, earliestStart) < 0))
            {
                earliestStart = cur.StartedAt;
            }
            var endCandidate = !string.IsNullOrWhiteSpace(cur.EndedAt) ? cur.EndedAt : DateTime.Now.ToString("yyyy-MM-ddTHH:mm:ss");
            if (latestEnd is null || string.CompareOrdinal(endCandidate, latestEnd) > 0)
            {
                latestEnd = endCandidate;
            }

            foreach (var fk in cur.Fish)
            {
                int prevCount = prev is not null && prev.Fish.TryGetValue(fk.Key, out var pc) ? pc : 0;
                int dCount = fk.Value - prevCount;
                if (dCount > 0)
                {
                    mergedFish[fk.Key] = mergedFish.GetValueOrDefault(fk.Key) + dCount;
                }
            }

            foreach (var rk in cur.FishRarity)
            {
                if (rk.Value == "gold" || !mergedRarity.ContainsKey(rk.Key))
                    mergedRarity[rk.Key] = rk.Value;
            }

            foreach (var rad in cur.RadiantFish)
            {
                int prevRad = prev is not null && prev.RadiantFish.TryGetValue(rad.Key, out var pr) ? pr : 0;
                int dRad = rad.Value - prevRad;
                if (dRad > 0)
                {
                    mergedRadiant[rad.Key] = mergedRadiant.GetValueOrDefault(rad.Key) + dRad;
                }
            }
        }

        if (totalCatches <= 0)
            return null;

        int namedSum = mergedFish.Values.Sum();
        int unidentified = Math.Max(0, totalCatches - namedSum);

        var species = mergedFish
            .Select(kv => new FishItemSummary(
                Name: kv.Key,
                Count: kv.Value,
                Rarity: mergedRarity.GetValueOrDefault(kv.Key, ""),
                RadiantCount: mergedRadiant.GetValueOrDefault(kv.Key, 0)))
            .OrderByDescending(f => f.RadiantCount > 0 ? 1 : 0)
            .ThenByDescending(f => f.Rarity == "gold" ? 2 : f.Rarity == "purple" ? 1 : 0)
            .ThenByDescending(f => f.Count)
            .ThenBy(f => f.Name, StringComparer.Ordinal)
            .ToList();

        var (amount, unpriced) = Estimate(species, unidentified);
        string modesText = modes.Count > 0 ? string.Join(" / ", modes) : "自动钓鱼";
        string timeRange = $"{FormatShortTime(earliestStart)} ~ {FormatShortTime(latestEnd)}（耗时 {FormatDuration(totalDuration)}）";
        string plainText = FormatPlainTextReport(
            title, triggerSource, timeRange, modesText,
            totalCatches, totalCasts, totalGoldRarity, totalPurple, totalRadiant, totalNew, unidentified, totalEats, totalDuration, species, amount, unpriced);

        string? savedPath = null;
        if (saveToFile)
        {
            savedPath = SaveReportTextFile(modesText, totalCatches, plainText);
        }

        return new FishingHarvestReport(
            Title: title,
            TriggerSource: triggerSource,
            TimeRangeText: timeRange,
            ModesText: modesText,
            TotalCatches: totalCatches,
            TotalCasts: totalCasts,
            EstimatedPrice: amount,
            Unpriced: unpriced,
            GoldRarityCatches: totalGoldRarity,
            PurpleCatches: totalPurple,
            RadiantCatches: totalRadiant,
            NewCatches: totalNew,
            UnidentifiedCatches: unidentified,
            Eats: totalEats,
            DurationSecs: totalDuration,
            Species: species,
            PlainText: plainText,
            SavedFilePath: savedPath);
    }

    private string? SaveReportTextFile(string modesText, int totalCatches, string content)
    {
        try
        {
            Directory.CreateDirectory(_reportsDir);
            string safeMode = modesText.Replace("/", "_").Replace("\\", "_").Replace(" ", "");
            string fileName = $"{DateTime.Now:yyyy-MM-dd_HH-mm-ss}_{safeMode}_共{totalCatches}件.txt";
            string fullPath = Path.Combine(_reportsDir, fileName);
            // UTF-8 with BOM so Windows Notepad opens Chinese cleanly
            File.WriteAllText(fullPath, content, new UTF8Encoding(encoderShouldEmitUTF8Identifier: true));
            return fullPath;
        }
        catch
        {
            return null;
        }
    }

    private static string FormatPlainTextReport(
        string title,
        string triggerSource,
        string timeRange,
        string modesText,
        int totalCatches,
        int totalCasts,
        int goldRarity,
        int purple,
        int radiant,
        int newCatches,
        int unidentified,
        int eats,
        int durationSecs,
        List<FishItemSummary> species, long amount, int unpriced)
    {
        var sb = new StringBuilder();
        sb.AppendLine("========================================");
        sb.AppendLine($"🎣 StarryCoastSuite · {title}");
        sb.AppendLine("========================================");
        sb.AppendLine($"触发时机：{triggerSource}");
        sb.AppendLine($"任务模式：{modesText}");
        sb.AppendLine($"统计时段：{timeRange}");

        string rateText = durationSecs >= 60
            ? $" · 约 {totalCatches / (durationSecs / 3600.0):F1} 件/小时"
            : "";
        sb.AppendLine($"总计产物：{totalCatches} 件（操作 {totalCasts} 次{rateText} · 吃食物 {eats} 次）");

        sb.AppendLine($"按基础售价估算收益 {amount}，未计价 {unpriced} 件");
        var rareParts = new List<string>();
        if (goldRarity > 0) rareParts.Add($"金品 {goldRarity} 件");
        if (purple > 0) rareParts.Add($"紫品 {purple} 件");
        if (radiant > 0) rareParts.Add($"焕彩 {radiant} 件");
        if (newCatches > 0) rareParts.Add($"新图鉴 {newCatches} 种");
        if (rareParts.Count > 0)
            sb.AppendLine($"稀有亮点：{string.Join(" · ", rareParts)}");

        sb.AppendLine();
        sb.AppendLine("【产物明细（按稀有度与数量排序）】");
        if (species.Count == 0 && unidentified > 0)
        {
            sb.AppendLine($"  · 未识别产物 × {unidentified}");
        }
        else
        {
            foreach (var item in species)
            {
                string prefix = item.Rarity == "gold" ? "★ [金]" : item.Rarity == "purple" ? "◆ [紫]" : "·";
                string radTag = item.RadiantCount > 0 ? $" [焕彩×{item.RadiantCount}]" : "";
                sb.AppendLine($"  {prefix}{radTag} {item.Name} × {item.Count}");
            }
            if (unidentified > 0)
            {
                sb.AppendLine($"  · 未识别产物 × {unidentified}");
            }
        }
        sb.AppendLine("========================================");
        return sb.ToString();
    }

    private Dictionary<string, SessionRecord> ReadAllSessions(string? filterDayKey = null)
    {
        var result = new Dictionary<string, SessionRecord>(StringComparer.Ordinal);
        if (!Directory.Exists(_statsDir))
            return result;

        IEnumerable<string> files;
        try
        {
            files = Directory.EnumerateFiles(_statsDir, "*.json", SearchOption.AllDirectories);
        }
        catch
        {
            return result;
        }

        foreach (var file in files)
        {
            var doc = TryReadJsonWithRetry(file);
            if (doc is null) continue;
            using (doc)
            {
                if (!doc.RootElement.TryGetProperty("days", out var daysElem) || daysElem.ValueKind != JsonValueKind.Object)
                    continue;

                foreach (var dayProp in daysElem.EnumerateObject())
                {
                    if (filterDayKey is not null && !dayProp.Name.Equals(filterDayKey, StringComparison.Ordinal))
                        continue;

                    if (dayProp.Value.ValueKind != JsonValueKind.Object ||
                        !dayProp.Value.TryGetProperty("sessions", out var sessionsElem) ||
                        sessionsElem.ValueKind != JsonValueKind.Array)
                        continue;

                    foreach (var s in sessionsElem.EnumerateArray())
                    {
                        if (s.ValueKind != JsonValueKind.Object) continue;
                        string sid = GetStr(s, "session_id");
                        if (string.IsNullOrEmpty(sid)) continue;

                        string key = $"{file}|{dayProp.Name}|{sid}";
                        var rec = new SessionRecord(
                            Key: key,
                            SessionId: sid,
                            Mode: GetStr(s, "mode", "未知"),
                            StartedAt: GetStr(s, "started_at"),
                            EndedAt: GetStr(s, "ended_at"),
                            Status: GetStr(s, "status", "running"),
                            StopReason: GetStr(s, "stop_reason"),
                            Casts: GetInt(s, "casts"),
                            Catches: GetInt(s, "catches"),
                            PurpleCatches: GetInt(s, "purple_catches"),
                            GoldRarityCatches: GetInt(s, "gold_rarity_catches"),
                            RadiantCatches: GetInt(s, "radiant_catches"),
                            NewCatches: GetInt(s, "new_catches"),
                            Eats: GetInt(s, "eats"),
                            DurationSecs: GetInt(s, "duration_secs"),
                            Fish: GetIntMap(s, "fish"),
                            FishRarity: GetStrMap(s, "fish_rarity"),
                            RadiantFish: GetIntMap(s, "radiant_fish"));
                        result[key] = rec;
                    }
                }
            }
        }

        return result;
    }

    private static JsonDocument? TryReadJsonWithRetry(string path)
    {
        for (int attempt = 0; attempt < 4; attempt++)
        {
            try
            {
                using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                return JsonDocument.Parse(fs);
            }
            catch
            {
                Thread.Sleep(40);
            }
        }
        return null;
    }

    private static string GetStr(JsonElement el, string name, string fallback = "")
    {
        if (el.TryGetProperty(name, out var prop) && prop.ValueKind == JsonValueKind.String)
            return prop.GetString() ?? fallback;
        return fallback;
    }

    private static int GetInt(JsonElement el, string name)
    {
        if (el.TryGetProperty(name, out var prop) && prop.TryGetInt32(out var v))
            return Math.Max(0, v);
        return 0;
    }

    private static Dictionary<string, int> GetIntMap(JsonElement el, string name)
    {
        var map = new Dictionary<string, int>(StringComparer.Ordinal);
        if (el.TryGetProperty(name, out var prop) && prop.ValueKind == JsonValueKind.Object)
        {
            foreach (var p in prop.EnumerateObject())
            {
                if (p.Value.TryGetInt32(out var v) && v > 0)
                    map[p.Name] = v;
            }
        }
        return map;
    }

    private static Dictionary<string, string> GetStrMap(JsonElement el, string name)
    {
        var map = new Dictionary<string, string>(StringComparer.Ordinal);
        if (el.TryGetProperty(name, out var prop) && prop.ValueKind == JsonValueKind.Object)
        {
            foreach (var p in prop.EnumerateObject())
            {
                if (p.Value.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(p.Value.GetString()))
                    map[p.Name] = p.Value.GetString()!;
            }
        }
        return map;
    }

    private static string FormatMode(string mode) => mode switch
    {
        "coastal" => "海岸巡逻",
        "river" => "河鱼渔场巡逻",
        "beachcombing" or "自动赶海" => "海岸赶海",
        _ => mode
    };

    private static string FormatShortTime(string? iso)
    {
        if (string.IsNullOrWhiteSpace(iso)) return DateTime.Now.ToString("HH:mm:ss");
        if (DateTimeOffset.TryParse(iso, out var dto))
            return dto.LocalDateTime.ToString("MM-dd HH:mm:ss");
        return iso;
    }

    private static string FormatDuration(int secs)
    {
        if (secs <= 0) return "<1分钟";
        var ts = TimeSpan.FromSeconds(secs);
        if (ts.TotalHours >= 1)
            return $"{(int)ts.TotalHours}小时{ts.Minutes}分{ts.Seconds}秒";
        if (ts.Minutes >= 1)
            return $"{ts.Minutes}分{ts.Seconds}秒";
        return $"{ts.Seconds}秒";
    }
}
