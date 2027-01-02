// Build with the 64-bit .NET Framework compiler. The shell never parses user input.
using System;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Windows.Forms;

[assembly: AssemblyTitle("AeroWorld-Agent Studio")]
[assembly: AssemblyProduct("AeroWorld-Agent Studio")]
[assembly: AssemblyVersion("3.13.0.0")]

internal static class Native
{
    internal delegate bool Visitor(IntPtr window, IntPtr context);
    [DllImport("user32.dll")] internal static extern bool EnumWindows(Visitor cb, IntPtr context);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    internal static extern IntPtr GetProp(IntPtr window, string key);
    [DllImport("user32.dll")] internal static extern bool IsIconic(IntPtr window);
    [DllImport("user32.dll")] internal static extern bool ShowWindowAsync(IntPtr window, int mode);
    [DllImport("user32.dll")] internal static extern bool SetForegroundWindow(IntPtr window);
    [DllImport("user32.dll")] internal static extern bool FlashWindow(IntPtr window, bool invert);
    [DllImport("kernel32.dll")] internal static extern bool AttachConsole(int processId);
    [DllImport("kernel32.dll")] internal static extern bool AllocConsole();
    [DllImport("kernel32.dll")] internal static extern IntPtr GetStdHandle(int index);
    [DllImport("kernel32.dll")] internal static extern bool GetConsoleMode(IntPtr handle, out uint mode);
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    internal static extern int MessageBox(IntPtr owner, string message, string title, uint flags);

    internal static IntPtr Find(string key)
    {
        IntPtr match = IntPtr.Zero;
        EnumWindows(delegate(IntPtr hwnd, IntPtr context)
        {
            if (GetProp(hwnd, key) == IntPtr.Zero) return true;
            match = hwnd;
            return false;
        }, IntPtr.Zero);
        return match;
    }

    internal static void Activate(string key)
    {
        IntPtr window = Find(key);
        if (window == IntPtr.Zero) return; // primary is still showing its splash
        if (IsIconic(window)) ShowWindowAsync(window, 9);
        if (!SetForegroundWindow(window)) FlashWindow(window, true);
    }
}

internal sealed class Splash : Form
{
    readonly EventWaitHandle ready;
    readonly string key;
    readonly Process process;
    readonly System.Windows.Forms.Timer timer = new System.Windows.Forms.Timer();
    readonly Stopwatch elapsed = Stopwatch.StartNew();
    readonly Image badge;
    readonly float scale;
    bool fading;

    internal Splash(EventWaitHandle signal, string name, Process child)
    {
        ready = signal;
        key = name;
        process = child;
        Text = "AeroWorld-Agent Studio";
        StartPosition = FormStartPosition.CenterScreen;
        FormBorderStyle = FormBorderStyle.None;
        ShowInTaskbar = false;
        DoubleBuffered = true;
        TopMost = true;
        BackColor = Color.FromArgb(6, 29, 64);
        using (Graphics g = CreateGraphics()) scale = g.DpiX / 96f;
        ClientSize = new Size((int)(480 * scale), (int)(150 * scale));
        badge = LoadBadge();
        timer.Interval = 30;
        timer.Tick += Tick;
        timer.Start();
    }

    static Bitmap LoadBadge()
    {
        // Framework Icon.ToBitmap assumes an uncompressed DIB for some sizes.
        // Decode the original PNG frame directly, preserving alpha at high DPI.
        string path = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "desktop_app", "assets", "aeroworld.ico");
        try
        {
            using (var file = File.OpenRead(path))
            using (var reader = new BinaryReader(file))
            {
                if (reader.ReadUInt16() != 0 || reader.ReadUInt16() != 1 || reader.ReadUInt16() != 6)
                    throw new InvalidDataException();
                file.Position = 6 + 16 * 4 + 8; // fifth directory entry, 128 px
                int size = reader.ReadInt32();
                int offset = reader.ReadInt32();
                if (size < 8 || size > 256 * 1024 || offset < 102 || offset > file.Length - size)
                    throw new InvalidDataException();
                file.Position = offset;
                using (var png = new MemoryStream(reader.ReadBytes(size)))
                using (Image image = Image.FromStream(png))
                    return new Bitmap(image);
            }
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
        catch (ArgumentException) { }
        catch (InvalidDataException) { }
        return SystemIcons.Application.ToBitmap();
    }

    void Tick(object sender, EventArgs args)
    {
        if (process.HasExited) { Close(); return; }
        if (!fading && (ready.WaitOne(0) || Native.Find(key) != IntPtr.Zero)) fading = true;
        if (fading)
        {
            if (Opacity < .22) { Close(); return; }
            Opacity -= .2;
        }
        Invalidate();
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        Graphics g = e.Graphics;
        g.ScaleTransform(scale, scale);
        g.InterpolationMode = InterpolationMode.HighQualityBicubic;
        g.DrawImage(badge, 24, 38, 72, 72);
        using (Font title = new Font("Segoe UI", 23, FontStyle.Bold, GraphicsUnit.Pixel))
        using (Font status = new Font("Microsoft YaHei UI", 15, FontStyle.Regular, GraphicsUnit.Pixel))
        using (Brush aqua = new SolidBrush(Color.FromArgb(99, 251, 226)))
        using (Brush pale = new SolidBrush(Color.FromArgb(208, 231, 251)))
        {
            g.DrawString(Text, title, Brushes.White, 114, 41);
            string message = elapsed.Elapsed.TotalSeconds < 15
                ? "正在载入本地科研工作区…" : "仍在加载本地组件，请稍候…";
            g.DrawString(message, status, pale, 116, 82);
            g.FillRectangle(aqua, (int)(elapsed.ElapsedMilliseconds / 3 % 600) - 120, 146, 120, 4);
        }
    }

    protected override void Dispose(bool managed)
    {
        if (managed)
        {
            timer.Dispose();
            if (badge != null) badge.Dispose();
        }
        base.Dispose(managed);
    }
}

// Closing this handle also reaps helper processes if the UI exits abnormally.
internal sealed class ProcessTree : IDisposable
{
    [DllImport("kernel32.dll")] static extern IntPtr CreateJobObjectW(IntPtr attr, IntPtr name);
    [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr proc);
    [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr job, int kind, IntPtr data, int size);
    [DllImport("kernel32.dll")] static extern bool CloseHandle(IntPtr handle);
    IntPtr job;
    public ProcessTree(Process child)
    {
        job = CreateJobObjectW(IntPtr.Zero, IntPtr.Zero);
        if (job == IntPtr.Zero) return;
        // x64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION, BasicLimitInformation.LimitFlags.
        const int size = 144;
        IntPtr limits = Marshal.AllocHGlobal(size);
        try {
            Marshal.Copy(new byte[size], 0, limits, size);
            Marshal.WriteInt32(limits, 16, 0x2000); // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if (!SetInformationJobObject(job, 9, limits, size) ||
                !AssignProcessToJobObject(job, child.Handle)) Dispose();
        } finally { Marshal.FreeHGlobal(limits); }
    }
    public void Dispose()
    {
        if (job != IntPtr.Zero) CloseHandle(job);
        job = IntPtr.Zero;
    }
}

internal static class Studio
{
    const string Title = "AeroWorld-Agent Studio";
    static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;

    static int Error(string detail, bool diagnostic, int code)
    {
        string message = detail + "\r\n\r\n项目目录：" + Root +
            "\r\n请运行 Launch_AeroWorld_Studio.bat 查看 Python 环境与依赖诊断。";
        if (diagnostic) Console.Error.WriteLine(message);
        else Native.MessageBox(IntPtr.Zero, message, Title, 0x10);
        return code;
    }

    static void ConnectConsole(bool interactive)
    {
        IntPtr output = Native.GetStdHandle(-11);
        if (output == IntPtr.Zero || output == new IntPtr(-1))
        {
            if (!Native.AttachConsole(-1) && interactive) Native.AllocConsole();
        }
        // Do not change the user's console code page. A redirected WinExe
        // has pipes but no console on which SetConsoleOutputCP could succeed.
        uint mode;
        if (!Native.GetConsoleMode(Native.GetStdHandle(-11), out mode))
            Console.SetOut(new StreamWriter(Console.OpenStandardOutput(), new UTF8Encoding(false)) { AutoFlush = true });
        if (!Native.GetConsoleMode(Native.GetStdHandle(-12), out mode))
            Console.SetError(new StreamWriter(Console.OpenStandardError(), new UTF8Encoding(false)) { AutoFlush = true });
    }

    static string Quote(string arg)
    {
        StringBuilder quoted = new StringBuilder("\"");
        int slashes = 0;
        foreach (char ch in arg)
        {
            if (ch == '\\') { slashes++; continue; }
            quoted.Append('\\', ch == '"' ? slashes * 2 + 1 : slashes);
            quoted.Append(ch);
            slashes = 0;
        }
        return quoted.Append('\\', slashes * 2).Append('"').ToString();
    }

    static string Runtime()
    {
        string local = Path.Combine(Root, ".venv", "Scripts");
        string configured = Environment.GetEnvironmentVariable("AEROWORLD_PYTHON");
        string active = Environment.GetEnvironmentVariable("VIRTUAL_ENV");
        string[] folders = new string[] {
            local, String.IsNullOrEmpty(configured) ? null : Path.GetDirectoryName(configured),
            String.IsNullOrEmpty(active) ? null : Path.Combine(active, "Scripts")
        };
        foreach (string folder in folders.Concat((Environment.GetEnvironmentVariable("PATH") ?? "").Split(';')))
        {
            if (String.IsNullOrWhiteSpace(folder) || !Path.IsPathRooted(folder) ||
                folder.IndexOf(@"\Microsoft\WindowsApps", StringComparison.OrdinalIgnoreCase) >= 0) continue;
            string exe = Path.Combine(folder, "pythonw.exe");
            if (!File.Exists(exe) || !File.Exists(Path.Combine(folder, "python.exe"))) continue;
            var version = FileVersionInfo.GetVersionInfo(exe);
            if (version.FileMajorPart != 3 || version.FileMinorPart != 12) continue;
            using (var input = new BinaryReader(File.OpenRead(exe))) {
                input.BaseStream.Position = 0x3c;
                input.BaseStream.Position = input.ReadInt32() + 4;
                if (input.ReadUInt16() != 0x8664) continue;
            }
            return exe;
        }
        return null;
    }

    static void BindEnvironment(ProcessStartInfo start)
    {
        // Preserve CPython's venv prefix while bypassing the waiting redirector.
        string directory = Path.GetDirectoryName(start.FileName);
        string cfg = Path.Combine(directory, "..", "pyvenv.cfg");
        if (!File.Exists(cfg)) return;
        foreach (string line in File.ReadLines(cfg)) {
            string[] pair = line.Split(new char[] {'='}, 2);
            if (pair.Length != 2 || pair[0].Trim() != "home") continue;
            string home = pair[1].Trim();
            if (!Path.IsPathRooted(home)) return;
            string host = Path.Combine(home, Path.GetFileName(start.FileName));
            if (!File.Exists(host)) return;
            start.EnvironmentVariables["__PYVENV_LAUNCHER__"] = start.FileName;
            start.FileName = host;
            return;
        }
    }

    static int Run(string[] args, bool diagnostic, string key)
    {
        if (!File.Exists(Path.Combine(Root, "desktop_app", "__main__.py")))
            return Error(@"请将启动器放在含 desktop_app 和 .venv\Scripts\python.exe 的完整项目目录。", diagnostic, 2);
        // Diagnostic output uses redirected pipes, so it also needs no console host.
        string python = Runtime();
        if (python == null)
            return Error(@"请创建 .venv\Scripts\python.exe，或设置 AEROWORLD_PYTHON 为 Python 3.12 x64 解释器绝对路径，或激活对应环境。", diagnostic, 2);

        string flags = String.Join(" ", args.Where(arg => arg != "--console").Select(Quote));
        var start = new ProcessStartInfo(python, "-B -m desktop_app " + flags) {
            WorkingDirectory = Root, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardOutput = diagnostic, RedirectStandardError = diagnostic
        };
        if (diagnostic)
        {
            start.StandardOutputEncoding = Encoding.UTF8;
            start.StandardErrorEncoding = Encoding.UTF8;
        }
        BindEnvironment(start);
        if (!diagnostic) start.EnvironmentVariables["AW_STUDIO_LAUNCHED"] = "1";
        if (key != null) start.EnvironmentVariables["AW_STUDIO_READY"] = key;
        start.EnvironmentVariables["PYTHONUTF8"] = "1";
        start.EnvironmentVariables["PYTHONIOENCODING"] = "utf-8";
        start.EnvironmentVariables["HF_HUB_OFFLINE"] = "1";
        start.EnvironmentVariables["TRANSFORMERS_OFFLINE"] = "1";
        start.EnvironmentVariables["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128";

        using (var ready = new EventWaitHandle(false, EventResetMode.ManualReset, key))
        using (Process child = Process.Start(start))
        using (var tree = new ProcessTree(child))
        {
            if (diagnostic)
            {
                child.OutputDataReceived += (s, line) => { if (line.Data != null) Console.Out.WriteLine(line.Data); };
                child.ErrorDataReceived += (s, line) => { if (line.Data != null) Console.Error.WriteLine(line.Data); };
                child.BeginOutputReadLine();
                child.BeginErrorReadLine();
            }
            else
            {
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                using (var splash = new Splash(ready, key, child)) Application.Run(splash);
            }
            child.WaitForExit();
            int code = child.ExitCode;
            if (code != 0 && !diagnostic)
                return Error("Studio 异常退出，退出码为 " + code + "。", false, code);
            return code;
        }
    }

    [STAThread]
    static int Main(string[] args)
    {
        bool selfTest = args.Contains("--self-test");
        bool diagnostic = selfTest || args.Contains("--console");
        try
        {
            if (diagnostic) ConnectConsole(!selfTest);
            if (selfTest) return Run(args, true, null);
            string key;
            using (var hash = SHA256.Create())
                key = @"Local\AeroWorld_" + BitConverter.ToString(
                    hash.ComputeHash(Encoding.Unicode.GetBytes(Root.ToUpperInvariant())), 0, 16);
            bool owner;
            using (var mutex = new Mutex(true, key, out owner))
            {
                if (!owner) { Native.Activate(key + "_Ready"); return 0; }
                try { return Run(args, diagnostic, key + "_Ready"); }
                finally { mutex.ReleaseMutex(); }
            }
        }
        catch (Exception ex)
        {
            return Error("无法启动 Studio。\r\n" + ex.Message, diagnostic, 1);
        }
    }
}
