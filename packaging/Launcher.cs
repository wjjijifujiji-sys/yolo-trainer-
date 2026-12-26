using System;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;

internal static class Launcher
{
    [STAThread]
    static int Main(string[] args)
    {
        bool test = args.Length == 1 && args[0] == "--smoke-test";
#if INSTALLER
        bool check = args.Length == 1 && args[0] == "--check";
        bool cpu = args.Length == 1 && args[0] == "--cpu";
        if (args.Length > 0 && !test && !check && !cpu) return 2;
        string command = check ? "-m utils.install_inference --check" :
            "-m ui.installer" + (test ? " --smoke-test" : cpu ? " --cpu" : "");
#else
        string command = test ? "main.py --smoke-test" : "main.py";
#endif
        try
        {
            string app = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "app");
            string runtime = Path.Combine(app, "runtime");
            string python = Path.Combine(runtime, "python.exe");
            if (!File.Exists(python))
                throw new FileNotFoundException("未找到内置 Python，请完整解压软件并保留 app 文件夹。");
            var info = new ProcessStartInfo(python, command);
            info.WorkingDirectory = app;
            info.UseShellExecute = false;
            var env = info.EnvironmentVariables;
            foreach (string name in new[] {"PYTHONPATH", "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH",
                                           "CONDA_PREFIX", "VIRTUAL_ENV", "PIP_TARGET", "PIP_PREFIX", "PIP_ROOT"})
                env.Remove(name);
            env["PYTHONHOME"] = runtime;
            env["PYTHONNOUSERSITE"] = "1";
            env["PYTHONUTF8"] = "1";
            env["PYTHONDONTWRITEBYTECODE"] = "1";
            env["PATH"] = runtime + ";" + Path.Combine(runtime, "Scripts") + ";" + env["PATH"];
            env["YOLO_TRAINER_PORTABLE"] = "1";
#if INSTALLER
            env["PIP_USER"] = "0";
            env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1";
            env["PIP_CONFIG_FILE"] = "nul";
            FileShare share = FileShare.None;
#else
            FileShare share = FileShare.Read;
#endif
            info.CreateNoWindow = true;
            info.RedirectStandardError = true;
            info.StandardErrorEncoding = Encoding.UTF8;
            if (test) env["QT_QPA_PLATFORM"] = "offscreen";
            // Release the exclusive lock before starting the main window.
            using (File.Open(Path.Combine(app, "runtime.lock"), FileMode.Open, FileAccess.Read, share))
            using (var process = Process.Start(info))
            {
                string errors = process.StandardError.ReadToEnd();
                process.WaitForExit();
                if (process.ExitCode == 0) return 0;
#if INSTALLER
                if (process.ExitCode != 42)
#endif
                    throw new Exception("退出代码 " + process.ExitCode + Environment.NewLine + errors);
            }
#if INSTALLER
            Process.Start(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "启动.exe"));
            return 0;
#endif
        }
        catch (Exception error)
        {
            string message = error.Message;
            if ((error.HResult & 0xffff) == 32)
                message = "请先关闭正在运行的 YOLO Trainer 或等待推理环境安装结束。";
            if (test) Console.Error.WriteLine(message);
            else MessageBox.Show(message, "YOLO Trainer", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
