[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    & "$PSScriptRoot\build.ps1"
    foreach ($test in '--test-config', '--test-raw-bridge', '--test-host-pipe', '--test-profile-isolation', '--test-report', '--test-web') {
        dotnet desktop_clone/bin/Release/net10.0-windows/win-x64/TideKit.dll $test
        if ($LASTEXITCODE -ne 0) { throw "Failed $test" }
        Write-Output "Passed $test"
    }
    foreach ($script in 'tests/test_runner_and_cli.py', 'tests/test_options_schema.py',
                        'tests/test_env_profiles.py', 'tests/test_harvest_ledger.py',
                        'tests/test_optics_sim.py', 'tools/env_sim/simulate.py') {
        & .\python\python.exe -B -X utf8 $script
        if ($LASTEXITCODE -ne 0) { throw "Failed $script" }
    }
    & .\python\python.exe -B -X utf8 tidekit/runner.py --self-check
    if ($LASTEXITCODE -ne 0) { throw 'Self-check failed' }
} finally {
    Pop-Location
}
