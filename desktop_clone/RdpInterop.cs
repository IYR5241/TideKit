using System.Runtime.InteropServices;

namespace StarryCoastSuite;

[ComImport]
[Guid("302D8188-0052-4807-806A-362B628F9AC5")]
[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
internal interface IMsRdpExtendedSettings
{
    void set_Property(
        [In, MarshalAs(UnmanagedType.BStr)] string bstrPropertyName,
        [In, MarshalAs(UnmanagedType.Struct)] ref object pValue);

    [return: MarshalAs(UnmanagedType.Struct)]
    object get_Property(
        [In, MarshalAs(UnmanagedType.BStr)] string bstrPropertyName);
}

[ComImport]
[Guid("336D5562-EFA8-482E-8CB3-C5C0FC7A7DB6")]
[InterfaceType(ComInterfaceType.InterfaceIsIDispatch)]
public interface IMsTscAxEvents
{
    [DispId(1)] void OnConnecting();
    [DispId(2)] void OnConnected();
    [DispId(3)] void OnLoginComplete();
    [DispId(4)] void OnDisconnected(int discReason);
    [DispId(5)] void OnEnterFullScreenMode();
    [DispId(6)] void OnLeaveFullScreenMode();
    [DispId(10)] void OnFatalError(int errorCode);
    [DispId(11)] void OnWarning(int warningCode);
    [DispId(12)] void OnRemoteDesktopSizeChange(int width, int height);
    [DispId(22)] void OnLogonError(int lError);
    [DispId(26)] void OnMouseInputModeChanged([MarshalAs(UnmanagedType.VariantBool)] bool fMouseModeRelative);
}

internal sealed class AxRdpClient : AxHost
{
    // Verified CLSIDs in mstscax.dll
    private const string ClsidMsRdpClient11 = "1DF7C823-B2D4-4B54-975A-F2AC5D7CF8B8";
    private const string ClsidMsRdpClient9 = "8B918B82-7985-4C24-89DF-C33AD2BBFBCD";

    private ConnectionPointCookie? _cookie;
    private RdpEventSink? _sink;
    private object? _ocx;

    public event Action? Connecting;
    public event Action? Connected;
    public event Action? LoginComplete;
    public event Action<int>? Disconnected;
    public event Action<int>? FatalError;
    public event Action<int>? LogonError;
    public event Action<bool>? MouseInputModeChanged;

    public bool IsConnected
    {
        get
        {
            try
            {
                if (_ocx is null) return false;
                dynamic rdp = _ocx;
                return (short)rdp.Connected != 0;
            }
            catch
            {
                return false;
            }
        }
    }

    private AxRdpClient(string clsid) : base(clsid)
    {
        Dock = DockStyle.Fill;
        TabStop = true;
    }

    public static AxRdpClient CreateBest()
    {
        var clsid = Type.GetTypeFromCLSID(new Guid(ClsidMsRdpClient11)) is not null
            ? ClsidMsRdpClient11
            : ClsidMsRdpClient9;
        return new AxRdpClient(clsid);
    }

    protected override void AttachInterfaces()
    {
        _ocx = GetOcx();
    }

    protected override void CreateSink()
    {
        try
        {
            var ocx = GetOcx();
            if (ocx is null) return;
            _sink = new RdpEventSink(this);
            _cookie = new ConnectionPointCookie(ocx, _sink, typeof(IMsTscAxEvents));
        }
        catch
        {
            // Continue even if sink fails on unexpected COM host state
        }
    }

    protected override void DetachSink()
    {
        try
        {
            _cookie?.Disconnect();
        }
        catch
        {
        }
        finally
        {
            _cookie = null;
            _sink = null;
        }
    }

    public void ConnectChildSession(int desktopWidth, int desktopHeight, bool muteAudio, string? initialProgram = null, string? workDir = null)
    {
        var ocx = _ocx ?? GetOcx() ?? throw new InvalidOperationException("RDP ActiveX 控件尚未初始化。");
        dynamic rdp = ocx;

        rdp.Server = "localhost";
        rdp.DesktopWidth = desktopWidth;
        rdp.DesktopHeight = desktopHeight;
        rdp.ColorDepth = 32;

        // Extended settings: ConnectToChildSession = true (official Windows Child Sessions API)
        if (ocx is IMsRdpExtendedSettings ext)
        {
            object valTrue = true;
            ext.set_Property("ConnectToChildSession", ref valTrue);
            // Force native 100% DPI scaling inside Child Session so a 150%/200% host laptop
            // doesn't shrink a 1920x1080 child desktop down to tiny/blurry logical pixels.
            try
            {
                object scale100 = 100u;
                ext.set_Property("DesktopScaleFactor", ref scale100);
                ext.set_Property("DeviceScaleFactor", ref scale100);
            }
            catch
            {
            }
            try
            {
                object dynRes = true;
                ext.set_Property("DynamicResolutionUpdate", ref dynRes);
            }
            catch
            {
            }
            try
            {
                object disableUdp = 0;
                ext.set_Property("DisableUDPTransport", ref disableUdp);
            }
            catch
            {
            }
        }
        else
        {
            throw new InvalidOperationException("当前系统的 mstscax.dll 不支持 IMsRdpExtendedSettings 接口。");
        }

        // Advanced settings (LAN lossless quality + ClearType + 100% crispness on local loopback)
        dynamic adv = rdp.AdvancedSettings9;
        adv.SmartSizing = true;
        adv.EnableCredSspSupport = true;
        adv.AuthenticationLevel = 0;
        adv.NegotiateSecurityLayer = true;
        try
        {
            adv.NetworkConnectionType = 6;   // CONNECTION_TYPE_LAN (enables ClearType & full fidelity)
            adv.BandwidthDetection = false;  // Local loopback: never downgrade quality
            // Disable wallpaper (0x1), full-window drag (0x2), menu animations (0x4) to save DWM/RDP GPU,
            // while keeping ClearType font smoothing (0x80) and desktop composition (0x100, needed by WGC).
            adv.PerformanceFlags = 0x00000187;
            adv.Compress = 0;                // Disable lossy/heavy compression on loopback
        }
        catch
        {
        }
        // 0 = Bring to this computer, 2 = Do not play (mute)
        adv.AudioRedirectionMode = muteAudio ? 2 : 0;
        adv.AudioCaptureRedirectionMode = false;
        adv.RedirectClipboard = true;
        adv.RedirectDrives = false;
        adv.RedirectPrinters = false;
        adv.RedirectPorts = false;
        adv.RedirectSmartCards = false;
        adv.DisplayConnectionBar = false;
        adv.PinConnectionBar = false;
        adv.GrabFocusOnConnect = false;
        adv.EnableWindowsKey = 1;
        adv.BitmapPeristence = 1;
        adv.KeepAliveInterval = 60000;
        adv.ContainerHandledFullScreen = 0;
        // Keep mstscax in standard absolute mode for crisp 2D UI; 3D relative camera motion
        // is bridged 1:1 directly via RawMouseBridge (WM_INPUT -> SessionAgent SendInput).
        try { adv.RelativeMouseMode = false; } catch { }

        // Forward Alt+Tab / Win key combinations INTO the Child Session even in windowed mode!
        // KeyboardHookMode: 0 = local only, 1 = remote always (windowed + fullscreen), 2 = fullscreen only (default)
        try
        {
            if ((int)rdp.SecuredSettingsEnabled != 0)
            {
                dynamic sec = rdp.SecuredSettings2;
                sec.KeyboardHookMode = 1;
                if (!string.IsNullOrWhiteSpace(initialProgram))
                {
                    sec.StartProgram = initialProgram;
                    if (!string.IsNullOrWhiteSpace(workDir))
                        sec.WorkDir = workDir;
                }
            }
        }
        catch
        {
        }

        rdp.Connect();
    }

    public void UpdateSessionDisplaySize(uint width, uint height)
    {
        try
        {
            var ocx = _ocx ?? GetOcx();
            if (ocx is null || !IsConnected) return;
            dynamic rdp = ocx;
            // Physical size in mm (~24" 16:9) + 100% DesktopScaleFactor / 100% DeviceScaleFactor
            uint physW = Math.Max(200u, width * 254u / 960u);
            uint physH = Math.Max(200u, height * 254u / 960u);
            rdp.UpdateSessionDisplaySettings(width, height, physW, physH, 0u, 100u, 100u);
        }
        catch
        {
        }
    }

    public void DisconnectSafe()
    {
        try
        {
            var ocx = _ocx ?? GetOcx();
            if (ocx is null) return;
            dynamic rdp = ocx;
            if ((short)rdp.Connected != 0)
                rdp.Disconnect();
        }
        catch
        {
        }
    }

    public static string DescribeDisconnectReason(int reason) => reason switch
    {
        0 => "正常断开",
        1 => "本地主动断开",
        2 => "分身会话已注销",
        3 => "管理员已断开分身",
        260 => "DNS 解析失败",
        262 => "内存不足",
        264 => "连接超时",
        516 => "无法连接到本地远程桌面服务（TermService）",
        1800 => "无法建立同用户回环会话（请确认 Child Sessions 已开启）",
        2055 => "登录验证失败",
        2308 => "本地连接已关闭",
        2825 => "本地 NLA / CredSSP 认证被拒绝",
        3334 => "内部协议错误",
        _ => $"断开代码 {reason}"
    };

    [ClassInterface(ClassInterfaceType.None)]
    private sealed class RdpEventSink : IMsTscAxEvents
    {
        private readonly AxRdpClient _owner;
        public RdpEventSink(AxRdpClient owner) => _owner = owner;

        private void Dispatch(Action action)
        {
            if (_owner.IsDisposed) return;
            if (_owner.InvokeRequired)
                _owner.BeginInvoke(action);
            else
                action();
        }

        public void OnConnecting() => Dispatch(() => _owner.Connecting?.Invoke());
        public void OnConnected() => Dispatch(() => _owner.Connected?.Invoke());
        public void OnLoginComplete() => Dispatch(() => _owner.LoginComplete?.Invoke());
        public void OnDisconnected(int discReason) => Dispatch(() => _owner.Disconnected?.Invoke(discReason));
        public void OnEnterFullScreenMode() { }
        public void OnLeaveFullScreenMode() { }
        public void OnFatalError(int errorCode) => Dispatch(() => _owner.FatalError?.Invoke(errorCode));
        public void OnWarning(int warningCode) { }
        public void OnRemoteDesktopSizeChange(int width, int height) { }
        public void OnLogonError(int lError) => Dispatch(() => _owner.LogonError?.Invoke(lError));
        public void OnMouseInputModeChanged(bool fMouseModeRelative) => Dispatch(() => _owner.MouseInputModeChanged?.Invoke(fMouseModeRelative));
    }
}
