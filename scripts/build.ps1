[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $root
try {
    dotnet publish desktop_clone/StarryCoastSuite.csproj -c Release -r win-x64 --self-contained true -o desktop_clone/publish --ignore-failed-sources -p:NuGetAudit=false
    if ($LASTEXITCODE -ne 0) { throw 'Publish failed' }
    Copy-Item -LiteralPath desktop_clone/publish/StarryCoastSuite.exe -Destination . -Force
    if (-not (Test-Path -LiteralPath config/suite_config.json)) {
        Copy-Item -LiteralPath config/suite_config.example.json -Destination config/suite_config.json
    }
} finally {
    Pop-Location
}
