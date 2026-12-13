$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.OpenFileDialog
$dialog.Title = 'VLM-VAD - Select a video'
$dialog.InitialDirectory = Join-Path (Split-Path $PSScriptRoot) 'data'
$dialog.Filter = 'Video|*.mp4;*.webm;*.mkv;*.mov;*.avi;*.m4v|All files|*.*'
if ($dialog.ShowDialog() -ne 'OK') { exit 0 }
$root = Split-Path $PSScriptRoot
$linuxRoot = wsl.exe -d Ubuntu-24.04 -- wslpath -a -u ($root.Replace('\','/'))
$video = wsl.exe -d Ubuntu-24.04 -- wslpath -a -u ($dialog.FileName.Replace('\','/'))
if (!$linuxRoot -or !$video) { throw 'Cannot map the selected path to Ubuntu.' }
$name = 'review_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
$mode = [System.Windows.Forms.MessageBox]::Show("Yes = conflicts and road accidents (7B)`nNo = general anomaly review (3B)", "VLM-VAD", "YesNoCancel", "Question")
if ($mode -eq 'Cancel') { exit 0 }
$script = 'scripts/run_ubuntu.sh'
$file = 'review.mp4'
if ($mode -eq 'Yes') { $script = 'scripts/events.sh'; $file = 'video.mp4' }
wsl.exe -d Ubuntu-24.04 --cd $linuxRoot -- bash $script --video $video --output "runs/$name" --render
if ($LASTEXITCODE -ne 0) { throw 'Analysis failed. Check Ubuntu, Ollama and the selected file.' }
$folder = Join-Path $root "runs\$name"
Invoke-Item -LiteralPath $folder
Invoke-Item -LiteralPath (Join-Path $folder $file)
