using System.Security.Principal;

namespace StarryCoastSuite;

/// <summary>
/// Registers a short-lived Windows Task Scheduler SessionStateChange (RemoteConnect) task
/// using the official Schedule.Service COM API so Windows natively launches our elevated
/// --session-agent directly inside the newly connected Child Session, then deletes the task.
/// </summary>
internal static class SessionAgentBootstrap
{
    private const string TaskName = "StarryCoastSuite_ChildAgentBootstrap";

    // Task Scheduler 2.0 constants
    private const int TASK_TRIGGER_LOGON = 9;
    private const int TASK_TRIGGER_SESSION_STATE_CHANGE = 11;
    private const int TASK_SESSION_REMOTE_CONNECT = 3;
    private const int TASK_ACTION_EXEC = 0;
    private const int TASK_LOGON_INTERACTIVE_TOKEN = 3;
    private const int TASK_RUNLEVEL_HIGHEST = 1;
    private const int TASK_CREATE_OR_UPDATE = 6;
    private const int TASK_INSTANCES_PARALLEL = 0;

    public static bool RegisterTransientTrigger(string exePath, string workDir, out string error)
    {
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

            taskDef.RegistrationInfo.Description = "Transient helper to attach StarryCoastSuite Desktop Clone session agent into Child Session";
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

            dynamic logonTrigger = taskDef.Triggers.Create(TASK_TRIGGER_LOGON);
            logonTrigger.UserId = userId;
            logonTrigger.Enabled = true;

            dynamic trigger = taskDef.Triggers.Create(TASK_TRIGGER_SESSION_STATE_CHANGE);
            trigger.StateChange = TASK_SESSION_REMOTE_CONNECT;
            trigger.UserId = userId;
            trigger.Enabled = true;

            dynamic action = taskDef.Actions.Create(TASK_ACTION_EXEC);
            action.Path = exePath;
            action.Arguments = "--session-agent";
            action.WorkingDirectory = workDir;

            rootFolder.RegisterTaskDefinition(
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
