using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace StarryCoastSuite;

internal sealed partial class MainForm
{
    private readonly ComboBox _task = new() { Width = 160, DropDownStyle = ComboBoxStyle.DropDownList };
    private readonly ComboBox _quality = new() { Width = 108, DropDownStyle = ComboBoxStyle.DropDownList };
    private readonly NumericUpDown _limit = new() { Width = 72, Maximum = int.MaxValue };
    private readonly CheckBox _eat = new() { Text = "自动吃食物", AutoSize = true };
    private readonly CheckBox _record = new() { Text = "记录产物", AutoSize = true };
    private readonly CheckBox _claim = new() { Text = "自动领足迹", AutoSize = true };
    private readonly CheckBox _close = new() { Text = "完成关游戏", AutoSize = true };
    private readonly Label _taskLog = new() { AutoEllipsis = true, Dock = DockStyle.Top, Height = 24,
        Padding = new Padding(10, 2, 10, 0), Text = "任务待命", BackColor = ToolbarBg };
    private readonly FlowLayoutPanel _taskPanel = new() { Dock = DockStyle.Top, Height = 50, AutoScroll = true,
        WrapContents = false, Padding = new Padding(6, 4, 6, 0), BackColor = ToolbarBg };
    private bool _loading;
    private string ConfigPath => Path.Combine(_paths.RootDir, "config", "suite_config.json");
    private static readonly string[] Qualities = ["all", "gold_priority", "gold_only"];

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
        _quality.Items.AddRange(["全部鱼影", "金影优先", "只钓金影"]);
        var edit = MakeToolbarButton("完整配置", BtnNeutral, 86);
        var reload = MakeToolbarButton("重载", BtnNeutral, 56);
        var force = MakeToolbarButton("强停", AccentRed, 56);
        edit.Click += (_, _) =>
        {
            try
            {
                // Keep malformed JSON editable so the user can repair it.
                EnsureConfigExists(ConfigPath);
                Process.Start(new ProcessStartInfo("notepad.exe") { ArgumentList = { ConfigPath } });
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.ComponentModel.Win32Exception)
            {
                MessageBox.Show(this, "无法打开完整配置 " + ex.Message);
            }
        };
        reload.Click += (_, _) => LoadTask(_task.SelectedIndex);
        force.Click += (_, _) => StopTask(true);
        _taskPanel.Controls.AddRange([_task, new Label { Text = "数量 (0 无限)", AutoSize = true,
            Padding = new Padding(0, 6, 0, 0) }, _limit, _quality, _eat, _record, _claim, _close, edit, reload, force]);
        foreach (Control box in new Control[] { _eat, _record, _claim, _close })
            box.Margin = new Padding(6, 7, 4, 0);
        _task.SelectedIndexChanged += (_, _) =>
        {
            if (!_loading && LoadTask(_task.SelectedIndex)) SaveChange("selected_task", null);
        };
        _limit.ValueChanged += (_, _) => SaveChange("max_catches", (int)_limit.Value);
        _quality.SelectedIndexChanged += (_, _) =>
        {
            if (_quality.SelectedIndex >= 0) SaveChange("target_quality", Qualities[_quality.SelectedIndex]);
        };
        _eat.CheckedChanged += (_, _) => SaveChange("auto_eat", _eat.Checked);
        _record.CheckedChanged += (_, _) => SaveChange("record_harvest", _record.Checked);
        _claim.CheckedChanged += (_, _) => SaveChange("auto_claim_footprints", _claim.Checked);
        _close.CheckedChanged += (_, _) => SaveChange("close_game", _close.Checked);
        Controls.Add(_taskLog);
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
            var p = cfg["tasks"]![RunnerProcess.Tasks[index]]!;
            _task.SelectedIndex = index;
            _quality.Enabled = index != 2;
            _quality.SelectedIndex = index == 2 ? -1 : Array.IndexOf(Qualities, (string?)p["target_quality"]);
            _limit.Value = (int)p[(bool)p["custom_stop"]! ? "custom_target_catches" : "max_catches"]!;
            _eat.Checked = (bool)p["auto_eat"]!;
            _record.Checked = (bool)p["record_harvest"]!;
            _claim.Checked = (bool)p["auto_claim_footprints"]!;
            _close.Checked = (bool)p["close_game"]!;
            return true;
        }
        catch (Exception e) { _taskLog.Text = "配置加载失败 " + e.Message; return false; }
        finally { _loading = false; }
    }

    private void SaveChange(string key, JsonNode? value)
    {
        if (_loading || _task.SelectedIndex < 0) return;
        try
        {
            var cfg = ReadOptions();
            var name = RunnerProcess.Tasks[_task.SelectedIndex];
            var p = cfg["tasks"]![name]!;
            cfg["selected_task"] = name;
            if (key == "max_catches")
            {
                var count = (int)value!;
                bool timed = (bool)p["custom_stop"]! && (int)p["custom_max_duration_minutes"]! > 0;
                p["custom_stop"] = timed || count > 500;
                p["custom_target_catches"] = timed || count > 500 ? count : 0;
                p["max_catches"] = timed || count > 500 ? 0 : count;
            }
            else if (key != "selected_task") p[key] = value;
            var tmp = ConfigPath + ".tmp";
            File.WriteAllText(tmp, cfg.ToJsonString(new JsonSerializerOptions(JsonSerializerOptions.Default) { WriteIndented = true }));
            File.Move(tmp, ConfigPath, true);
            _taskLog.Text = "配置已保存，下次启动任务时生效";
        }
        catch (Exception e) { MessageBox.Show("配置未保存 " + e.Message); LoadTask(_task.SelectedIndex); }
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
        string state = info.State switch
        {
            "failed" => "失败", "stopped" => "已停止", "completed" => "已完成",
            _ when !active => "已退出", "running" => "运行中", "stopping" => "正在停止", _ => "启动中"
        };
        string detail = info.Message == info.LastLog ? info.Message : $"{info.Message}  {info.LastLog}";
        _taskLog.Text = $"{label}  ·  {state}  ·  {detail}".Replace("\n", " ");
        _toolTip.SetToolTip(_taskLog, _taskLog.Text);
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
