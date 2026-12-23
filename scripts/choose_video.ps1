$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Title = 'VLM-VAD - Chọn video'
$dialog.InitialDirectory = Join-Path (Split-Path $PSScriptRoot) 'data'
$dialog.Filter = 'Video|*.mp4;*.webm;*.mkv;*.mov;*.avi;*.m4v|All files|*.*'
if ($dialog.ShowDialog() -ne 'OK') { exit 0 }
$root = Split-Path $PSScriptRoot
$linuxRoot = wsl.exe -d Ubuntu-24.04 -- wslpath -a -u ($root.Replace('\','/'))
$video = wsl.exe -d Ubuntu-24.04 -- wslpath -a -u ($dialog.FileName.Replace('\','/'))
if (!$linuxRoot -or !$video) { throw 'Cannot map the selected path to Ubuntu.' }
$name = 'review_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
$window = New-Object System.Windows.Forms.Form
$window.Text = 'VLM-VAD'
$window.ClientSize = New-Object System.Drawing.Size(580,220)
$window.Font = New-Object System.Drawing.Font('Segoe UI',11)
$window.StartPosition = 'CenterScreen'
$window.FormBorderStyle = 'FixedDialog'
$window.MaximizeBox = $false
$caption = New-Object System.Windows.Forms.Label
$caption.SetBounds(20,16,535,34)
$caption.AutoEllipsis = $true
$caption.Text = [IO.Path]::GetFileName($dialog.FileName)
$mode = New-Object System.Windows.Forms.ComboBox
$mode.DropDownStyle = 'DropDownList'
$mode.SetBounds(20,54,535,36)
$mode.Items.AddRange([object[]]@('Xung đột và tai nạn 7B (toàn cảnh)', 'Xung đột và tai nạn 7B (vùng chuyển động, thử nghiệm)', 'Bất thường tổng quát 3B','CLIP đã huấn luyện (phân loại cả video)'))
$mode.SelectedIndex = 3
$hint = New-Object System.Windows.Forms.Label
$hint.SetBounds(20,100,530,52)
$hint.Text = 'Ubuntu sẽ xử lý video trên máy. Hãy kiểm tra cả những đoạn không có cảnh báo vì mô hình có thể bỏ sót sự việc.'
$button = New-Object System.Windows.Forms.Button
$button.SetBounds(370,160,185,42)
$button.Text = 'Phân tích video'
$button.DialogResult = 'OK'
$window.AcceptButton = $button
$window.Controls.AddRange([System.Windows.Forms.Control[]]@($caption,$mode,$hint,$button))
if ($window.ShowDialog() -ne 'OK') { exit 0 }
$script = 'scripts/events.sh'
$file = 'video.mp4'
$options = @()
if ($mode.SelectedIndex -eq 1) { $options = @('--layout', 'motion') }
if ($mode.SelectedIndex -eq 2) { $script = 'scripts/run_ubuntu.sh'; $file = 'review.mp4' }
if ($mode.SelectedIndex -eq 3) { $script = 'scripts/learn.sh' }
wsl.exe -d Ubuntu-24.04 --cd $linuxRoot -- bash $script --video $video --output "runs/$name" --render @options
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed. Check Ubuntu, Ollama and the selected file.' }
$folder = Join-Path $root "runs\$name"
Invoke-Item -LiteralPath $folder
if ($mode.SelectedIndex -eq 3) { Invoke-Item -LiteralPath (Join-Path $folder 'ket-qua.txt') }
Invoke-Item -LiteralPath (Join-Path $folder $file)
