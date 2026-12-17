using System.Security.Principal;

namespace TideKit;

/// <summary>
/// Launches our elevated --session-agent directly inside a Child Session via the official Windows
/// Task Scheduler 2.0 COM API (Schedule.Service):
///   1) RegisterTransientTrigger: arms Logon + RemoteConnect triggers before RDP connects.
///   2) LaunchInSession: invokes IRegisteredTask.RunEx(..., TASK_RUN_USE_SESSION_ID=4, targetSessionId)
///      so Task Scheduler (SYSTEM) spawns the elevated agent immediately inside an already-active
///      Child Session without hitting Win32 ERROR 1346 (TokenLinkedToken identification level).
/// </summary>
internal static class SessionAgentBootstrap
{
    private const string TaskName = "TideKit_ChildAgentBootstrap";

    // Task Scheduler 2.0 constants
    private const int TASK_TRIGGER_LOGON = 9;
    private const int TASK_TRIGGER_SESSION_STATE_CHANGE = 11;
    private const int TASK_SESSION_REMOTE_CONNECT = 3;
    private const int TASK_ACTION_EXEC = 0;
    private const int TASK_LOGON_INTERACTIVE_TOKEN = 3;
    private const int TASK_RUNLEVEL_HIGHEST = 1;
    private const int TASK_CREATE_OR_UPDATE = 6;
    private const int TASK_INSTANCES_PARALLEL = 0;
    private const int TASK_RUN_USE_SESSION_ID = 4;

    private static readonly object _sync = new();

    public static bool RegisterTransientTrigger(string exePath, string workDir, out string error)
    {
        lock (_sync)
        {
            return RegisterTaskLocked(exePath, workDir, includeEventTriggers: true, out _, out error);
        }
    }

    public static bool LaunchInSession(uint targetSessionId, string exePath, string workDir, out string error)
    {
        lock (_sync)
        {
            error = string.Empty;
            if (targetSessionId == 0 || targetSessionId == 0xFFFFFFFFu)
            {
                error = $"无效的目标会话 ID: {targetSessionId}";
                return false;
            }
            try
            {
                if (!RegisterTaskLocked(exePath, workDir, includeEventTriggers: false, out dynamic? regTask, out error)
                    || regTask is null)
                {
                    return false;
                }
                regTask.RunEx(null, TASK_RUN_USE_SESSION_ID, (int)targetSessionId, null);
                return true;
            }
            catch (Exception ex)
            {
                error = $"RunEx(Session {targetSessionId}) 失败：{ex.Message}";
                return false;
            }
        }
    }

    private static bool RegisterTaskLocked(
        string exePath,
        string workDir,
        bool includeEventTriggers,
        out dynamic? registeredTask,
        out string error)
    {
        registeredTask = null;
        error = string.Empty;
        try
        {
            var schedulerType = Type.GetTypeFromProgID("Schedule.Service");
            if (schedulerType is null)
            {
                error = "无法创建 Schedule.Service COM 对象。";
                return false;
            }

            dynamic service = Activator.CreateInstance(schedulerType)!;
            service.Connect();

            dynamic rootFolder = service.GetFolder(@"\");
            dynamic taskDef = service.NewTask(0);

            string userId = WindowsIdentity.GetCurrent().Name;

            taskDef.RegistrationInfo.Description = "Transient helper to attach TideKit Desktop Clone session agent into Child Session";
            taskDef.Principal.UserId = userId;
            taskDef.Principal.LogonType = TASK_LOGON_INTERACTIVE_TOKEN;
            taskDef.Principal.RunLevel = TASK_RUNLEVEL_HIGHEST;

            taskDef.Settings.Enabled = true;
            taskDef.Settings.Hidden = true;
            taskDef.Settings.DisallowStartIfOnBatteries = false;
            taskDef.Settings.StopIfGoingOnBatteries = false;
            taskDef.Settings.ExecutionTimeLimit = "PT0S";
            taskDef.Settings.MultipleInstances = TASK_INSTANCES_PARALLEL;
            taskDef.Settings.AllowDemandStart = true;

            if (includeEventTriggers)
            {
                dynamic logonTrigger = taskDef.Triggers.Create(TASK_TRIGGER_LOGON);
                logonTrigger.UserId = userId;
                logonTrigger.Enabled = true;

                dynamic trigger = taskDef.Triggers.Create(TASK_TRIGGER_SESSION_STATE_CHANGE);
                trigger.StateChange = TASK_SESSION_REMOTE_CONNECT;
                trigger.UserId = userId;
                trigger.Enabled = true;
            }

            dynamic action = taskDef.Actions.Create(TASK_ACTION_EXEC);
            action.Path = exePath;
            action.Arguments = "--session-agent";
            action.WorkingDirectory = workDir;

            registeredTask = rootFolder.RegisterTaskDefinition(
                TaskName,
                taskDef,
                TASK_CREATE_OR_UPDATE,
                userId,
                null,
                TASK_LOGON_INTERACTIVE_TOKEN,
                null);

            return true;
        }
        catch (Exception ex)
        {
            error = ex.Message;
            return false;
        }
    }

    public static void RemoveTransientTrigger()
    {
        lock (_sync)
        {
            try
            {
                var schedulerType = Type.GetTypeFromProgID("Schedule.Service");
                if (schedulerType is null) return;
                dynamic service = Activator.CreateInstance(schedulerType)!;
                service.Connect();
                dynamic rootFolder = service.GetFolder(@"\");
                rootFolder.DeleteTask(TaskName, 0);
            }
            catch
            {
            }
        }
    }
}
