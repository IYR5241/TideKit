using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace TideKit;

internal sealed partial class MainForm
{
    private readonly ComboBox _task = new()
    {
        Width = 156,
        DropDownStyle = ComboBoxStyle.DropDownList,
        Margin = new Padding(0, 2, 6, 0),
        BackColor = BtnNeutral,
        ForeColor = TextPrimary,
        FlatStyle = FlatStyle.Flat
    };
    private readonly Label _taskLog = new()
    {
        AutoEllipsis = true,
        Dock = DockStyle.Fill,
        Padding = new Padding(8, 0, 8, 0),
        TextAlign = ContentAlignment.MiddleLeft,
        Text = "任务待命",
        ForeColor = TextMuted,
        BackColor = ToolbarBg,
        Cursor = Cursors.Hand
    };
    private readonly Panel _taskPanel = new()
    {
        Dock = DockStyle.Top,
        Height = 34,
        Padding = new Padding(8, 3, 8, 3),
        BackColor = ToolbarBg
    };
    private bool _loading;
    private string _lastRunnerEnv = "";
    private string ConfigPath => Path.Combine(_paths.RootDir, "config", "suite_config.json");

    internal static void EnsureConfigExists(string path)
    {
        if (!File.Exists(path))
            File.Copy(Path.Combine(Path.GetDirectoryName(path)!, "suite_config.example.json"), path);
    }

    private JsonObject ReadOptions()
    {
        EnsureConfigExists(ConfigPath);
        return JsonNode.Parse(File.ReadAllText(ConfigPath))!.AsObject();
    }

    private void AddTaskPanel()
    {
        _task.Items.AddRange(RunnerProcess.Labels);
        var leftBar = new FlowLayoutPanel
        {
            Dock = DockStyle.Left,
            AutoSize = true,
            AutoSizeMode = AutoSizeMode.GrowAndShrink,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = false,
            BackColor = Color.Transparent
        };
        var force = MakeToolbarButton("强停", AccentRed, 54);
        force.Height = 26;
        force.Margin = new Padding(0, 1, 6, 0);
        force.Click += (_, _) => StopTask(true);
        _toolTip.SetToolTip(force, "强制终止当前运行中的 Python 任务进程（应急使用）");

        leftBar.Controls.Add(_task);
        leftBar.Controls.Add(force);

        _taskLog.Click += (_, _) => OpenWebDashboard();
        _toolTip.SetToolTip(_taskLog, "点击在浏览器打开 Web 控制台查看完整日志与渔获统计");

        _task.SelectedIndexChanged += (_, _) =>
        {
            if (!_loading && LoadTask(_task.SelectedIndex)) SaveSelectedTask();
        };

        _taskPanel.Controls.Add(_taskLog);
        _taskPanel.Controls.Add(leftBar);
        Controls.Add(_taskPanel);
        LoadTask(-1);
    }

    private bool LoadTask(int index)
    {
        _loading = true;
        try
        {
            var cfg = ReadOptions();
            if (index < 0) index = Math.Max(0, Array.IndexOf(RunnerProcess.Tasks, (string?)cfg["selected_task"]));
            _task.SelectedIndex = index;
            return true;
        }
        catch (Exception e) { _taskLog.Text = "配置加载失败 " + e.Message; return false; }
        finally { _loading = false; }
    }

    private void SaveSelectedTask()
    {
        if (_loading || _task.SelectedIndex < 0) return;
        try
        {
            var cfg = ReadOptions();
            var name = RunnerProcess.Tasks[_task.SelectedIndex];
            cfg["selected_task"] = name;
            // Ensure auto_eat and record_harvest stay enabled by default unless explicitly configured otherwise
            if (cfg["tasks"]?[name] is JsonObject taskObj)
            {
                if (taskObj["auto_eat"] is null) taskObj["auto_eat"] = true;
                if (taskObj["record_harvest"] is null) taskObj["record_harvest"] = true;
            }
            var tmp = ConfigPath + ".tmp";
            File.WriteAllText(tmp, cfg.ToJsonString(new JsonSerializerOptions(JsonSerializerOptions.Default) { WriteIndented = true }));
            File.Move(tmp, ConfigPath, true);
        }
        catch (Exception e) { _taskLog.Text = "配置未保存 " + e.Message; }
    }

    private void StopTask(bool force = false)
    {
        if (force && MessageBox.Show("强停可能丢失尚未写盘的记录，确定继续？", "强停本次任务",
                MessageBoxButtons.YesNo, MessageBoxIcon.Warning) != DialogResult.Yes) return;
        if (_autoFishRunning) CancelAutoFishPipeline("已取消启动");
        if (!EnsureChildSessionId(out uint sid)) return;
        if (SessionAgent.TrySendCommand(sid, force ? "FORCE_TASK" : "STOP_TASK", out var reply, 3200))
            _taskLog.Text = reply == "OK|STOPPING" ? "正在安全停止，等待统计写入" : "已停止";
        else _taskLog.Text = "停止失败 " + reply;
    }

    private void StartTask(int index, bool hide = false)
    {
        if (_autoFishRunning || _teardownInProgress || !LoadTask(index)) return;
        _autoFishCts?.Dispose();
        _autoFishCts = new CancellationTokenSource();
        _startup = RunAutoFishPipelineAsync(_task.SelectedIndex, hide, _autoFishCts.Token);
    }

    private static int TriggerIndex(string command) => command switch
    {
        "AUTO_BEACH" => 2, "AUTO_RIVER_FISH" => 1, _ => 0
    };

    private bool RefreshTask(uint sid)
    {
        var info = RunnerProcess.Read(_paths.RootDir, sid);
        if (info == null) return false;
        var index = Array.IndexOf(RunnerProcess.Tasks, info.TaskName);
        string label = index < 0 ? info.TaskName : RunnerProcess.Labels[index];
        bool active = info.State is "starting" or "connected" or "connecting" or "running" or "stopping";
        if (active)
        {
            try
            {
                using var child = Process.GetProcessById(info.Pid);
                active = child.SessionId == sid && !child.HasExited;
            }
            catch { active = false; }
        }
        string env = WebDashboardServer.ExtractEnvBucket(info.LastLog);
        if (!string.IsNullOrEmpty(env)) _lastRunnerEnv = env;
        string state = info.State switch
        {
            "failed" => "失败", "stopped" => "已停止", "completed" => "已完成",
            _ when !active => "已退出", "running" => "运行中", "stopping" => "正在停止", _ => "启动中"
        };
        string detail = info.Message == info.LastLog ? info.Message : $"{info.Message}  {info.LastLog}";
        _taskLog.Text = $"{label} · {state} · {detail}".Replace("\n", " ");
        _toolTip.SetToolTip(_taskLog, _taskLog.Text + "\n（点击打开 Web 控制台）");
        return active;
    }

    private async Task ManageGameAsync(bool restart)
    {
        if (_teardownInProgress || !EnsureChildSessionId(out var sid)) return;
        _teardownInProgress = true;
        SetToolbarBusyForTeardown(true);
        try
        {
            if (await CloseChildAppsCleanlyAsync(sid) && restart)
                LaunchPetitPlanetInChild(1280, 720);
        }
        finally
        {
            _teardownInProgress = false;
            if (!IsDisposed) SetToolbarBusyForTeardown(false);
        }
    }
}
