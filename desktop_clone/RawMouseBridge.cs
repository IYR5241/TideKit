using System.Buffers.Binary;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;

namespace StarryCoastSuite;

/// <summary>
/// High-frequency (1000Hz) 1:1 raw hardware mouse bridge from Host (Session 1) to Child Session (Session 2).
/// When engaged during 3D gameplay:
/// - Installs a temporary WH_MOUSE_LL hook to keep the host cursor pinned at the center of the Child Session
///   viewport (zero edge wall, zero escape, zero conflicting absolute moves to mstscax.dll).
/// - Receives unaccelerated physical mouse deltas and button/wheel events via WM_INPUT (Raw Input pipeline,
///   which bypasses WH_MOUSE_LL on Windows 10/11) and forwards 20-byte UDP packets over 127.0.0.1 directly
///   to SessionAgent's SendInput inside Session 2 (<0.1ms latency, native 1:1 feel).
/// - Immediately disarms on Alt (呼出鼠标), Right Ctrl, window focus loss, or cursor becoming visible,
///   and releases any held mouse buttons so nothing ever gets stuck.
/// </summary>
internal sealed class RawMouseBridge : IDisposable
{
    public const int PacketSize = 20;

    private readonly IntPtr _hostHwnd;
    private readonly UdpClient _udp;
    private readonly byte[] _sendBuf = new byte[PacketSize];
    private readonly NativeMethods.LowLevelMouseProc _hookProc;
    private IntPtr _rawBuf = IntPtr.Zero;
    private uint _rawBufSize;

    private IntPtr _hHook = IntPtr.Zero;
    private IPEndPoint? _targetEndpoint;
    private uint _sessionToken;
    private volatile bool _active;
    private ushort _heldButtonMask; // bit 0=L, 1=R, 2=M, 3=X1, 4=X2
    private bool _rawInputRegistered;
    private int _pinX;
    private int _pinY;
    private long _lastWmInputMs;
    private long _armedAtMs;

    public bool IsActive => _active;
    public bool HasEndpoint => _targetEndpoint is not null;

    public RawMouseBridge(IntPtr hostHwnd)
    {
        _hostHwnd = hostHwnd;
        _udp = new UdpClient(AddressFamily.InterNetwork);
        _hookProc = HookCallback;
    }

    public bool RegisterRawInput()
    {
        if (_rawInputRegistered) return true;
        var rid = new[]
        {
            new NativeMethods.RAWINPUTDEVICE
            {
                usUsagePage = 0x01, // HID_USAGE_PAGE_GENERIC
                usUsage = 0x02,     // HID_USAGE_GENERIC_MOUSE
                dwFlags = NativeMethods.RIDEV_INPUTSINK,
                hwndTarget = _hostHwnd
            }
        };
        _rawInputRegistered = NativeMethods.RegisterRawInputDevices(rid, 1, (uint)Marshal.SizeOf<NativeMethods.RAWINPUTDEVICE>());
        return _rawInputRegistered;
    }

    public void SetEndpoint(int port, uint token)
    {
        if (port <= 0 || port > 65535 || token == 0)
        {
            _targetEndpoint = null;
            _sessionToken = 0;
            return;
        }
        _targetEndpoint = new IPEndPoint(IPAddress.Loopback, port);
        _sessionToken = token;
    }

    public void ClearEndpoint()
    {
        Disarm();
        _targetEndpoint = null;
        _sessionToken = 0;
    }

    public bool Arm(Rectangle rdpScreenRect)
    {
        if (_active) return true;
        if (_targetEndpoint is null || _sessionToken == 0) return false;
        if (!_rawInputRegistered && !RegisterRawInput()) return false;

        // Pin physical host cursor at center of the RDP screen so mstscax keeps the game's hidden cursor
        _pinX = rdpScreenRect.Left + rdpScreenRect.Width / 2;
        _pinY = rdpScreenRect.Top + rdpScreenRect.Height / 2;
        NativeMethods.SetCursorPos(_pinX, _pinY);

        // Also confine cursor strictly to RDP rect as belt-and-suspenders safety
        var clip = new NativeMethods.RECT
        {
            Left = rdpScreenRect.Left + 2,
            Top = rdpScreenRect.Top + 2,
            Right = rdpScreenRect.Right - 2,
            Bottom = rdpScreenRect.Bottom - 2
        };
        if (clip.Right > clip.Left + 20 && clip.Bottom > clip.Top + 20)
            NativeMethods.ClipCursor(ref clip);

        if (_hHook == IntPtr.Zero)
        {
            IntPtr hMod = NativeMethods.GetModuleHandleW(null);
            _hHook = NativeMethods.SetWindowsHookExW(NativeMethods.WH_MOUSE_LL, _hookProc, hMod, 0);
            if (_hHook == IntPtr.Zero)
                return false;
        }

        _heldButtonMask = 0;
        _armedAtMs = Environment.TickCount64;
        _active = true;
        return true;
    }

    public void Disarm()
    {
        bool wasActive = _active;
        _active = false;

        if (_hHook != IntPtr.Zero)
        {
            NativeMethods.UnhookWindowsHookEx(_hHook);
            _hHook = IntPtr.Zero;
        }

        if (wasActive && _heldButtonMask != 0)
        {
            // Release any mouse buttons that were pressed down while raw bridge was active
            ushort upFlags = 0;
            if ((_heldButtonMask & 0x01) != 0) upFlags |= NativeMethods.RI_MOUSE_LEFT_BUTTON_UP;
            if ((_heldButtonMask & 0x02) != 0) upFlags |= NativeMethods.RI_MOUSE_RIGHT_BUTTON_UP;
            if ((_heldButtonMask & 0x04) != 0) upFlags |= NativeMethods.RI_MOUSE_MIDDLE_BUTTON_UP;
            if ((_heldButtonMask & 0x08) != 0) upFlags |= NativeMethods.RI_MOUSE_BUTTON_4_UP;
            if ((_heldButtonMask & 0x10) != 0) upFlags |= NativeMethods.RI_MOUSE_BUTTON_5_UP;
            _heldButtonMask = 0;
            if (upFlags != 0)
                SendPacket(0, 0, upFlags, 0);
        }
    }

    public void HandleWmInput(IntPtr hRawInput)
    {
        if (!_active || _targetEndpoint is null) return;

        // Instant zero-latency failsafe: never forward if Alt/RightCtrl is held or window lost focus
        if ((NativeMethods.GetAsyncKeyState(NativeMethods.VK_MENU) & 0x8000) != 0 ||
            (NativeMethods.GetAsyncKeyState(NativeMethods.VK_RCONTROL) & 0x8000) != 0 ||
            NativeMethods.GetForegroundWindow() != _hostHwnd)
        {
            Disarm();
            return;
        }

        uint headerSize = (uint)Marshal.SizeOf<NativeMethods.RAWINPUTHEADER>();
        uint dataSize = 0;
        if (NativeMethods.GetRawInputData(hRawInput, NativeMethods.RID_INPUT, IntPtr.Zero, ref dataSize, headerSize) != 0 || dataSize < headerSize + 24)
            return;

        if (dataSize > _rawBufSize)
        {
            if (_rawBuf != IntPtr.Zero) Marshal.FreeHGlobal(_rawBuf);
            _rawBuf = Marshal.AllocHGlobal((int)dataSize);
            _rawBufSize = dataSize;
        }

        if (NativeMethods.GetRawInputData(hRawInput, NativeMethods.RID_INPUT, _rawBuf, ref dataSize, headerSize) == unchecked((uint)-1))
            return;

        var header = Marshal.PtrToStructure<NativeMethods.RAWINPUTHEADER>(_rawBuf);
        if (header.dwType != NativeMethods.RIM_TYPEMOUSE)
            return;

        var mouse = Marshal.PtrToStructure<NativeMethods.RAWMOUSE>(IntPtr.Add(_rawBuf, (int)headerSize));

        int dx = 0, dy = 0;
        if ((mouse.usFlags & NativeMethods.MOUSE_MOVE_ABSOLUTE) == 0)
        {
            dx = mouse.lLastX;
            dy = mouse.lLastY;
        }

        ushort btnFlags = mouse.usButtonFlags;
        int wheelDelta = (btnFlags & NativeMethods.RI_MOUSE_WHEEL) != 0 ? unchecked((short)mouse.usButtonData) : 0;

        if (dx == 0 && dy == 0 && btnFlags == 0)
            return;

        _lastWmInputMs = Environment.TickCount64;
        UpdateHeldMask(btnFlags);
        SendPacket(dx, dy, btnFlags, wheelDelta);
    }

    private void UpdateHeldMask(ushort btnFlags)
    {
        if ((btnFlags & NativeMethods.RI_MOUSE_LEFT_BUTTON_DOWN) != 0) _heldButtonMask |= 0x01;
        if ((btnFlags & NativeMethods.RI_MOUSE_LEFT_BUTTON_UP) != 0) _heldButtonMask &= unchecked((ushort)~0x01);
        if ((btnFlags & NativeMethods.RI_MOUSE_RIGHT_BUTTON_DOWN) != 0) _heldButtonMask |= 0x02;
        if ((btnFlags & NativeMethods.RI_MOUSE_RIGHT_BUTTON_UP) != 0) _heldButtonMask &= unchecked((ushort)~0x02);
        if ((btnFlags & NativeMethods.RI_MOUSE_MIDDLE_BUTTON_DOWN) != 0) _heldButtonMask |= 0x04;
        if ((btnFlags & NativeMethods.RI_MOUSE_MIDDLE_BUTTON_UP) != 0) _heldButtonMask &= unchecked((ushort)~0x04);
        if ((btnFlags & NativeMethods.RI_MOUSE_BUTTON_4_DOWN) != 0) _heldButtonMask |= 0x08;
        if ((btnFlags & NativeMethods.RI_MOUSE_BUTTON_4_UP) != 0) _heldButtonMask &= unchecked((ushort)~0x08);
        if ((btnFlags & NativeMethods.RI_MOUSE_BUTTON_5_DOWN) != 0) _heldButtonMask |= 0x10;
        if ((btnFlags & NativeMethods.RI_MOUSE_BUTTON_5_UP) != 0) _heldButtonMask &= unchecked((ushort)~0x10);
    }

    private IntPtr HookCallback(int nCode, IntPtr wParam, IntPtr lParam)
    {
        if (nCode >= 0 && _active)
        {
            // Never swallow injected events, and immediately pass through if Alt/RightCtrl pressed or focus lost
            var info = Marshal.PtrToStructure<NativeMethods.MSLLHOOKSTRUCT>(lParam);
            if ((info.flags & NativeMethods.LLMHF_INJECTED) == 0)
            {
                if ((NativeMethods.GetAsyncKeyState(NativeMethods.VK_MENU) & 0x8000) != 0 ||
                    (NativeMethods.GetAsyncKeyState(NativeMethods.VK_RCONTROL) & 0x8000) != 0 ||
                    NativeMethods.GetForegroundWindow() != _hostHwnd)
                {
                    return NativeMethods.CallNextHookEx(_hHook, nCode, wParam, lParam);
                }

                int msg = wParam.ToInt32();
                if (msg == NativeMethods.WM_MOUSEMOVE ||
                    msg == NativeMethods.WM_LBUTTONDOWN || msg == (int)NativeMethods.WM_LBUTTONUP ||
                    msg == NativeMethods.WM_RBUTTONDOWN || msg == NativeMethods.WM_RBUTTONUP ||
                    msg == NativeMethods.WM_MBUTTONDOWN || msg == NativeMethods.WM_MBUTTONUP ||
                    msg == NativeMethods.WM_XBUTTONDOWN || msg == NativeMethods.WM_XBUTTONUP ||
                    msg == NativeMethods.WM_MOUSEWHEEL)
                {
                    // Fallback for devices (e.g. certain touchpads) that do not emit WM_INPUT while hooked:
                    // if no WM_INPUT arrived for 150ms after arming, compute relative delta from pinned center.
                    long nowMs = Environment.TickCount64;
                    if (nowMs - _armedAtMs > 150 && nowMs - _lastWmInputMs > 150)
                    {
                        int fdx = 0, fdy = 0, fwheel = 0;
                        ushort fbtn = 0;
                        if (msg == NativeMethods.WM_MOUSEMOVE)
                        {
                            fdx = info.pt.X - _pinX;
                            fdy = info.pt.Y - _pinY;
                        }
                        else if (msg == NativeMethods.WM_LBUTTONDOWN) fbtn = NativeMethods.RI_MOUSE_LEFT_BUTTON_DOWN;
                        else if (msg == (int)NativeMethods.WM_LBUTTONUP) fbtn = NativeMethods.RI_MOUSE_LEFT_BUTTON_UP;
                        else if (msg == NativeMethods.WM_RBUTTONDOWN) fbtn = NativeMethods.RI_MOUSE_RIGHT_BUTTON_DOWN;
                        else if (msg == NativeMethods.WM_RBUTTONUP) fbtn = NativeMethods.RI_MOUSE_RIGHT_BUTTON_UP;
                        else if (msg == NativeMethods.WM_MBUTTONDOWN) fbtn = NativeMethods.RI_MOUSE_MIDDLE_BUTTON_DOWN;
                        else if (msg == NativeMethods.WM_MBUTTONUP) fbtn = NativeMethods.RI_MOUSE_MIDDLE_BUTTON_UP;
                        else if (msg == NativeMethods.WM_MOUSEWHEEL)
                        {
                            fbtn = NativeMethods.RI_MOUSE_WHEEL;
                            fwheel = unchecked((short)((info.mouseData >> 16) & 0xFFFF));
                        }
                        if (fdx != 0 || fdy != 0 || fbtn != 0)
                        {
                            UpdateHeldMask(fbtn);
                            SendPacket(fdx, fdy, fbtn, fwheel);
                        }
                    }

                    // Swallow legacy mouse move/click on host so cursor stays frozen in center and
                    // mstscax doesn't send competing absolute mouse packets while WM_INPUT streams 1:1 raw deltas.
                    return (IntPtr)1;
                }
            }
        }
        return NativeMethods.CallNextHookEx(_hHook, nCode, wParam, lParam);
    }

    private void SendPacket(int dx, int dy, uint buttonFlags, int wheelDelta)
    {
        var ep = _targetEndpoint;
        if (ep is null) return;
        try
        {
            EncodePacket(_sendBuf, _sessionToken, dx, dy, buttonFlags, wheelDelta);
            _udp.Send(_sendBuf, PacketSize, ep);
        }
        catch
        {
        }
    }

    public static void EncodePacket(Span<byte> dest, uint token, int dx, int dy, uint buttonFlags, int wheelDelta)
    {
        BinaryPrimitives.WriteUInt32LittleEndian(dest[0..4], token);
        BinaryPrimitives.WriteInt32LittleEndian(dest[4..8], dx);
        BinaryPrimitives.WriteInt32LittleEndian(dest[8..12], dy);
        BinaryPrimitives.WriteUInt32LittleEndian(dest[12..16], buttonFlags);
        BinaryPrimitives.WriteInt32LittleEndian(dest[16..20], wheelDelta);
    }

    public static bool TryDecodePacket(ReadOnlySpan<byte> src, uint expectedToken, out int dx, out int dy, out uint buttonFlags, out int wheelDelta)
    {
        dx = dy = wheelDelta = 0;
        buttonFlags = 0;
        if (src.Length < PacketSize) return false;
        uint token = BinaryPrimitives.ReadUInt32LittleEndian(src[0..4]);
        if (token != expectedToken) return false;
        dx = BinaryPrimitives.ReadInt32LittleEndian(src[4..8]);
        dy = BinaryPrimitives.ReadInt32LittleEndian(src[8..12]);
        buttonFlags = BinaryPrimitives.ReadUInt32LittleEndian(src[12..16]);
        wheelDelta = BinaryPrimitives.ReadInt32LittleEndian(src[16..20]);
        return true;
    }

    public void Dispose()
    {
        Disarm();
        if (_rawBuf != IntPtr.Zero)
        {
            Marshal.FreeHGlobal(_rawBuf);
            _rawBuf = IntPtr.Zero;
            _rawBufSize = 0;
        }
        _udp.Dispose();
    }
}
