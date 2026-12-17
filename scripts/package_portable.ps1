[CmdletBinding()]
param([switch]$Rebuild)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $root
try {
    if ($Rebuild -or -not (Test-Path -LiteralPath StarryCoastSuite.exe)) {
        & "$PSScriptRoot\build.ps1"
    }
    & .\python\python.exe -B -X utf8 agent/standalone_runner.py --self-check --config config/suite_config.example.json
    if ($LASTEXITCODE -ne 0) { throw 'Runtime verification failed' }
    & .\python\python.exe -B -X utf8 scripts/portable.py
    if ($LASTEXITCODE -ne 0) { throw 'Portable archive creation failed' }
} finally {
    Pop-Location
}
