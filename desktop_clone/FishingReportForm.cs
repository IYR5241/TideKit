using System.Diagnostics;
using System.Drawing;

namespace StarryCoastSuite;

internal sealed class FishingReportForm : Form
{
    private static readonly Color BgDark = Color.FromArgb(24, 27, 34);
    private static readonly Color CardBg = Color.FromArgb(32, 37, 47);
    private static readonly Color BorderColor = Color.FromArgb(52, 59, 74);
    private static readonly Color TextPrimary = Color.FromArgb(238, 242, 248);
    private static readonly Color TextMuted = Color.FromArgb(156, 166, 184);
    private static readonly Color GoldColor = Color.FromArgb(251, 191, 36);
    private static readonly Color PurpleColor = Color.FromArgb(192, 132, 252);
    private static readonly Color RadiantColor = Color.FromArgb(56, 189, 248);
    private static readonly Color AccentBlue = Color.FromArgb(56, 132, 244);
    private static readonly Color BtnNeutral = Color.FromArgb(48, 55, 69);

    public FishingReportForm(FishingHarvestReport report, string reportsDir, Icon? appIcon = null)
    {
        Text = $"🎣 {report.Title}（共 {report.TotalCatches} 件）";
        StartPosition = FormStartPosition.CenterScreen;
        Size = new Size(560, 520);
        MinimumSize = new Size(460, 380);
        BackColor = BgDark;
        ForeColor = TextPrimary;
        Font = new Font("Microsoft YaHei UI", 9.5F, FontStyle.Regular, GraphicsUnit.Point);
        TopMost = true;
        if (appIcon is not null) Icon = appIcon;

        // Top summary card
        var header = new Panel
        {
            Dock = DockStyle.Top,
            Height = 108,
            BackColor = CardBg,
            Padding = new Padding(16, 12, 16, 10)
        };

        var titleLbl = new Label
        {
            Dock = DockStyle.Top,
            Height = 28,
            Font = new Font("Microsoft YaHei UI", 12F, FontStyle.Bold, GraphicsUnit.Point),
            ForeColor = TextPrimary,
            Text = $"🎣 {report.Title} · 共收获 {report.TotalCatches} 件"
        };

        var metaLbl = new Label
        {
            Dock = DockStyle.Top,
            Height = 22,
            ForeColor = TextMuted,
            Text = $"{report.ModesText} · {report.TimeRangeText}"
        };

        var statsText = $"操作 {report.TotalCasts} 次";
        if (report.GoldRarityCatches > 0) statsText += $"  |  ★ 金品 {report.GoldRarityCatches}";
        if (report.PurpleCatches > 0) statsText += $"  |  ◆ 紫品 {report.PurpleCatches}";
        if (report.RadiantCatches > 0) statsText += $"  |  ✦ 焕彩 {report.RadiantCatches}";
        if (report.NewCatches > 0) statsText += $"  |  🆕 新图鉴 {report.NewCatches}";
        if (report.Eats > 0) statsText += $"  |  🍱 进食 {report.Eats}";

        var statsLbl = new Label
        {
            Dock = DockStyle.Top,
            Height = 24,
            ForeColor = report.GoldRarityCatches > 0 ? GoldColor : (report.PurpleCatches > 0 ? PurpleColor : Color.FromArgb(134, 239, 172)),
            Font = new Font("Microsoft YaHei UI", 9.5F, FontStyle.Bold, GraphicsUnit.Point),
            Text = statsText
        };

        var triggerLbl = new Label
        {
            Dock = DockStyle.Top,
            Height = 18,
            ForeColor = TextMuted,
            Font = new Font("Microsoft YaHei UI", 8.5F, FontStyle.Regular, GraphicsUnit.Point),
            Text = $"来源：{report.TriggerSource}" + (report.SavedFilePath is not null ? $" · 已自动保存文本记录" : "")
        };

        header.Controls.Add(triggerLbl);
        header.Controls.Add(statsLbl);
        header.Controls.Add(metaLbl);
        header.Controls.Add(titleLbl);

        // Species rich list (colored by rarity, fully selectable)
        var richBox = new RichTextBox
        {
            Dock = DockStyle.Fill,
            ReadOnly = true,
            BorderStyle = BorderStyle.None,
            BackColor = BgDark,
            ForeColor = TextPrimary,
            Font = new Font("Microsoft YaHei UI", 10.5F, FontStyle.Regular, GraphicsUnit.Point),
            ScrollBars = RichTextBoxScrollBars.Vertical,
            Padding = new Padding(12)
        };

        PopulateRichList(richBox, report);

        var bodyWrap = new Panel
        {
            Dock = DockStyle.Fill,
            Padding = new Padding(16, 12, 16, 10),
            BackColor = BgDark
        };
        bodyWrap.Controls.Add(richBox);

        // Bottom button bar
        var footer = new Panel
        {
            Dock = DockStyle.Bottom,
            Height = 52,
            BackColor = CardBg,
            Padding = new Padding(14, 10, 14, 10)
        };

        var btnCopy = MakeButton("📋 复制清单", BtnNeutral, 102);
        btnCopy.Click += (_, _) =>
        {
            try
            {
                Clipboard.SetText(report.PlainText);
                btnCopy.Text = "✅ 已复制";
            }
            catch { }
        };

        var btnOpenFile = MakeButton("📄 打开文本", BtnNeutral, 102);
        btnOpenFile.Enabled = !string.IsNullOrEmpty(report.SavedFilePath) && File.Exists(report.SavedFilePath);
        btnOpenFile.Click += (_, _) =>
        {
            if (!string.IsNullOrEmpty(report.SavedFilePath) && File.Exists(report.SavedFilePath))
            {
                try { Process.Start(new ProcessStartInfo { FileName = report.SavedFilePath, UseShellExecute = true }); } catch { }
            }
        };

        var btnOpenFolder = MakeButton("📁 记录目录", BtnNeutral, 102);
        btnOpenFolder.Click += (_, _) =>
        {
            try
            {
                Directory.CreateDirectory(reportsDir);
                Process.Start(new ProcessStartInfo { FileName = reportsDir, UseShellExecute = true });
            }
            catch { }
        };

        var btnClose = MakeButton("知道了", AccentBlue, 90);
        btnClose.Dock = DockStyle.Right;
        btnClose.Click += (_, _) => Close();

        var leftFlow = new FlowLayoutPanel
        {
            Dock = DockStyle.Fill,
            FlowDirection = FlowDirection.LeftToRight,
            WrapContents = false,
            BackColor = Color.Transparent
        };
        leftFlow.Controls.AddRange(new Control[] { btnCopy, btnOpenFile, btnOpenFolder });

        footer.Controls.Add(leftFlow);
        footer.Controls.Add(btnClose);

        Controls.Add(bodyWrap);
        Controls.Add(header);
        Controls.Add(footer);

        AcceptButton = btnClose;
        CancelButton = btnClose;
    }

    private static void PopulateRichList(RichTextBox box, FishingHarvestReport report)
    {
        void AppendColored(string text, Color color, bool bold = false)
        {
            box.SelectionStart = box.TextLength;
            box.SelectionLength = 0;
            box.SelectionColor = color;
            box.SelectionFont = new Font(box.Font, bold ? FontStyle.Bold : FontStyle.Regular);
            box.AppendText(text);
        }

        AppendColored($"按基础售价估算收益 {report.EstimatedPrice}，未计价 {report.Unpriced} 件\n\n", TextPrimary, true);
        if (report.Species.Count == 0 && report.UnidentifiedCatches > 0)
        {
            AppendColored($"  · 未识别产物 × {report.UnidentifiedCatches}\n", TextMuted);
            return;
        }

        foreach (var item in report.Species)
        {
            if (item.Rarity == "gold")
            {
                AppendColored("  ★ [金] ", GoldColor, bold: true);
                if (item.RadiantCount > 0)
                    AppendColored($"[焕彩×{item.RadiantCount}] ", RadiantColor, bold: true);
                AppendColored($"{item.Name}", GoldColor, bold: true);
                AppendColored($"  × {item.Count}\n", TextPrimary, bold: true);
            }
            else if (item.Rarity == "purple")
            {
                AppendColored("  ◆ [紫] ", PurpleColor, bold: true);
                if (item.RadiantCount > 0)
                    AppendColored($"[焕彩×{item.RadiantCount}] ", RadiantColor, bold: true);
                AppendColored($"{item.Name}", PurpleColor, bold: true);
                AppendColored($"  × {item.Count}\n", TextPrimary, bold: true);
            }
            else
            {
                AppendColored("  · ", TextMuted);
                if (item.RadiantCount > 0)
                    AppendColored($"[焕彩×{item.RadiantCount}] ", RadiantColor, bold: true);
                AppendColored($"{item.Name}", TextPrimary);
                AppendColored($"  × {item.Count}\n", TextMuted);
            }
        }

        if (report.UnidentifiedCatches > 0)
        {
            AppendColored($"\n  · 未识别产物 × {report.UnidentifiedCatches}\n", TextMuted);
        }

        if (!string.IsNullOrEmpty(report.SavedFilePath))
        {
            AppendColored($"\n已保存：{report.SavedFilePath}", TextMuted);
        }

        box.SelectionStart = 0;
        box.SelectionLength = 0;
    }

    private static Button MakeButton(string text, Color bg, int width)
    {
        var btn = new Button
        {
            Text = text,
            Width = width,
            Height = 32,
            Margin = new Padding(0, 0, 8, 0),
            FlatStyle = FlatStyle.Flat,
            BackColor = bg,
            ForeColor = TextPrimary,
            Cursor = Cursors.Hand
        };
        btn.FlatAppearance.BorderSize = 1;
        btn.FlatAppearance.BorderColor = BorderColor;
        return btn;
    }
}
