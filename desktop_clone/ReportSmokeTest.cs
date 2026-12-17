using System.Text.Json;

namespace StarryCoastSuite;

internal static class ReportSmokeTest
{
    public static int Run()
    {
        var boundary = new DateTimeOffset(2026, 1, 1, 22, 0, 0, TimeSpan.Zero);
        if (FishingReportService.GameDay(boundary) != "2026-01-02" ||
            FishingReportService.GameDay(boundary.AddSeconds(-1)) != "2026-01-01") return 1;

        var root = SystemEnvironment.DetectPaths().RootDir;
        var temp = Directory.CreateTempSubdirectory("StarryCoastReport-");
        try { return CheckReport(root, temp.FullName); }
        finally { temp.Delete(recursive: true); }
    }

    private static int CheckReport(string root, string temp)
    {
        var stats = Directory.CreateDirectory(Path.Combine(temp, "config", "fishing_stats"));
        var data = Directory.CreateDirectory(Path.Combine(temp, "resource", "data"));
        File.Copy(Path.Combine(root, "resource", "data", "material_prices.json"),
                  Path.Combine(data.FullName, "material_prices.json"));
        var svc = new FishingReportService(temp);
        svc.CaptureBaseline();
        var sessions = new[]
        {
            new { session_id = "a", mode = "river", catches = 2, fish = new Dictionary<string, int> { ["草鱼"] = 2 } },
            new { session_id = "b", mode = "自动赶海", catches = 1, fish = new Dictionary<string, int> { ["海胆"] = 1 } }
        };
        var ledger = new { days = new Dictionary<string, object> {
            [FishingReportService.GameDay(DateTimeOffset.UtcNow)] = new { sessions } } };
        File.WriteAllText(Path.Combine(stats.FullName, "default.json"), JsonSerializer.Serialize(ledger));
        var today = svc.BuildTodayReport(saveToFile: true);
        var delta = svc.CollectDeltaReport("fixture", false, false);
        return today is { TotalCatches: 3, EstimatedPrice: 52, Unpriced: 0 } &&
               today.Species.Count == 2 && File.ReadAllText(today.SavedFilePath!) == today.PlainText &&
               delta?.TotalCatches == 3 && svc.CollectDeltaReport("fixture", false, false) is null ? 0 : 1;
    }
}
