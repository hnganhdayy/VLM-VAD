$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $repoRoot '.runtime\ollama\ollama.exe'
if (!(Test-Path -LiteralPath $exe)) { throw 'Portable Ollama missing. Install official Ollama or place the official Windows portable release in .runtime/ollama.' }
$env:OLLAMA_MODELS = Join-Path $repoRoot '.runtime\models'
$env:OLLAMA_HOST = '127.0.0.1:11435'
$env:OLLAMA_NO_CLOUD = '1'
& $exe serve
