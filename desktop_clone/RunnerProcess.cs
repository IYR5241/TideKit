using System.Diagnostics;
using System.Text;
using System.Text.Json;

namespace StarryCoastSuite;

// SessionAgent serializes commands. The process handle is the sole authority for force stop.
internal sealed class RunnerProcess
{
    internal static readonly string[] Tasks = ["fishing_coastal", "fishing_river", "beachcombing"];
    internal static readonly string[] Labels = ["海岸巡逻钓海鱼", "河鱼渔场钓河鱼", "海岸自动赶海"];
    private Process? _child;
    private string? _stop;
    public bool Active => _child is { HasExited: false };
    internal static string Snapshot(string root, uint sid) =>
        Path.Combine(root, "cache", $"runner-{sid}.json");

    private Guid _request;

    public string CancelStart(Guid request) =>
        request == _request ? Stop(force: false) : "OK|IDLE";

    public string Start(string task, Guid request)
    {
        if (!Tasks.Contains(task)) return "ERR|未知任务";
        if (Active) return "ERR|已有任务运行";
        var root = SystemEnvironment.DetectPaths().RootDir;
        var status = Snapshot(root, SystemEnvironment.GetCurrentSessionId());
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(status)!);
            File.Delete(status);
            _request = request;
            var signal = Path.Combine(root, "cache", $"stop-{request:N}.flag");
            _stop = signal;
            var info = new ProcessStartInfo(Path.Combine(root, "python", "python.exe"))
            {
                WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
                RedirectStandardOutput = true, RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8
            };
            info.Environment["STARRY_CHILD_SESSION"] = "1";
            foreach (var arg in new[] { "-B", "-X", "utf8", "-u", "agent/standalone_runner.py", "--task", task,
                         "--config", "config/suite_config.json", "--status-file", status, "--stop-file", _stop })
                info.ArgumentList.Add(arg);
            _child?.Dispose();
            _child = null;
            var process = new Process { StartInfo = info };
            var log = Path.Combine(root, "logs", $"runner-{DateTime.Now:yyyyMMdd}.log");
            Directory.CreateDirectory(Path.GetDirectoryName(log)!);
            void Log(object sender, DataReceivedEventArgs e)
            {
                if (e.Data is not null)
                    try { lock (process) File.AppendAllText(log, e.Data + Environment.NewLine); }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
            }
            process.EnableRaisingEvents = true;
            process.Exited += (_, _) =>
            {
                try { File.Delete(signal); }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { }
            };
            process.ErrorDataReceived += Log;
            process.OutputDataReceived += Log;
            if (!process.Start()) return "ERR|启动失败";
            _child = process;
            process.BeginOutputReadLine();
            process.BeginErrorReadLine();
            return $"OK|{process.Id}";
        }
        catch (Exception ex) { return "ERR|" + ex.Message; }
    }

    public string Stop(bool force, int waitMs = 0)
    {
        try
        {
            if (!Active) return "OK|IDLE";
            if (force)
            {
                _child!.Kill();
                _child.WaitForExit(2000);
            }
            else
            {
                File.WriteAllText(_stop!, "stop");
                if (waitMs > 0) _child!.WaitForExit(waitMs);
            }
            if (!Active) File.Delete(_stop!);
            return Active ? "OK|STOPPING" : "OK|STOPPED";
        }
        catch (Exception ex) { return "ERR|" + ex.Message; }
    }

    public static RunnerSnapshot? Read(string root, uint sid)
    {
        try
        {
            using var stream = new FileStream(Snapshot(root, sid), FileMode.Open, FileAccess.Read,
                FileShare.ReadWrite | FileShare.Delete);
            using var doc = JsonDocument.Parse(stream);
            var data = doc.RootElement;
            string Get(string key) => data.GetProperty(key).GetString() ?? "";
            return new RunnerSnapshot(data.GetProperty("pid").GetInt32(), Get("task"), Get("state"),
                                      Get("message"), Get("last_log"));
        }
        catch (Exception ex) when (ex is IOException or JsonException or KeyNotFoundException
                                   or InvalidOperationException or UnauthorizedAccessException) { return null; }
    }
}

internal record RunnerSnapshot(int Pid, string TaskName, string State, string Message, string LastLog);
