[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    & "$PSScriptRoot\build.ps1"
    foreach ($test in '--test-config', '--test-raw-bridge', '--test-host-pipe', '--test-report') {
        dotnet desktop_clone/bin/Release/net10.0-windows/win-x64/StarryCoastSuite.dll $test
        if ($LASTEXITCODE -ne 0) { throw "Failed $test" }
        Write-Output "Passed $test"
    }
    foreach ($script in 'tests/test_suite.py', 'tests/test_optics.py', 'tools/env_sim/simulate.py') {
        & .\python\python.exe -B -X utf8 $script
        if ($LASTEXITCODE -ne 0) { throw "Failed $script" }
    }
    & .\python\python.exe -B -X utf8 agent/standalone_runner.py --self-check
    if ($LASTEXITCODE -ne 0) { throw 'Self-check failed' }
} finally {
    Pop-Location
}
