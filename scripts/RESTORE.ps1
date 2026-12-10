param([Parameter(Mandatory=$true)][string]$Destination)
$ErrorActionPreference = 'Stop'
$destinationRoot = [System.IO.Path]::GetFullPath($Destination)
if (Test-Path -LiteralPath $destinationRoot) { throw 'Destination must be a NEW folder. Existing files will not be overwritten.' }
$manifestPath = Join-Path $PSScriptRoot 'bundle-manifest.json'
$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if ($manifest.source_archive.name -ne 'VLM-VAD-source.zip') { throw 'Missing source archive manifest entry' }
$sourceArchive = Join-Path $PSScriptRoot $manifest.source_archive.name
if ((Get-FileHash -LiteralPath $sourceArchive -Algorithm SHA256).Hash.ToLowerInvariant() -ne $manifest.source_archive.sha256) { throw 'Source archive checksum failed' }
foreach ($part in $manifest.parts) {
    if ($part.name -notmatch '^VLM-VAD-windows-full\.tar\.gz\.part\d{3}$') { throw 'Invalid part name' }
    $partPath = Join-Path $PSScriptRoot $part.name
    if (!(Test-Path -LiteralPath $partPath)) { throw "Missing $($part.name)" }
    if ((Get-Item -LiteralPath $partPath).Length -ne $part.size) { throw "Wrong size: $($part.name)" }
    if ((Get-FileHash -LiteralPath $partPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $part.sha256) { throw "Checksum failed: $($part.name)" }
    Write-Host "Verified $($part.name)"
}
New-Item -ItemType Directory -Path $destinationRoot | Out-Null
$archivePath = Join-Path $destinationRoot 'VLM-VAD-full.tar.gz'
$target = [System.IO.File]::Open($archivePath, [System.IO.FileMode]::CreateNew)
try {
    foreach ($part in $manifest.parts) {
        $source = [System.IO.File]::OpenRead((Join-Path $PSScriptRoot $part.name))
        try { $source.CopyTo($target) } finally { $source.Dispose() }
    }
} finally { $target.Dispose() }
& tar -xzf $archivePath -C $destinationRoot
if ($LASTEXITCODE -ne 0) { throw 'Extraction failed. Keep downloaded parts and inspect disk space.' }
Expand-Archive -LiteralPath $sourceArchive -DestinationPath $destinationRoot -Force
$repoRoot = Join-Path $destinationRoot 'VLM-VAD'
$pythonPaths = @(Get-ChildItem -Path (Join-Path $repoRoot '.runtime\python\cpython-*\python.exe'))
$versionedPaths = @($pythonPaths | Where-Object { $_.Directory.Name -match '^cpython-\d+\.\d+\.\d+-' })
if ($versionedPaths.Count -gt 0) { $pythonPaths = $versionedPaths }
if ($pythonPaths.Count -ne 1) { throw 'Bundled Python was not found' }
& $pythonPaths[0].FullName (Join-Path $repoRoot 'scripts\restore_environment.py')
if ($LASTEXITCODE -ne 0) { throw 'Could not update environment paths' }
& (Join-Path $repoRoot '.venv\Scripts\python.exe') -m vlm_vad sanity-check
if ($LASTEXITCODE -ne 0) { throw 'Environment verification failed' }
Write-Host "Ready: $repoRoot"
Write-Host 'Open START_MODEL.cmd, then RUN_DEMO.cmd. The combined archive is retained for your backup.'
