$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$ngrokUiPort = "4040"
$EnvFile = Join-Path $ScriptDir ".env"

if (Test-Path -LiteralPath $EnvFile) {
    foreach ($line in Get-Content -LiteralPath $EnvFile) {
        $trimmed = $line.Trim()
        if ($trimmed -match "^NGROK_UI_PORT=(.+)$") {
            $ngrokUiPort = $Matches[1].Trim().Trim('"').Trim("'")
        }
    }
}

$response = Invoke-RestMethod -Uri "http://127.0.0.1:$ngrokUiPort/api/tunnels" -TimeoutSec 10
$publicUrl = $response.tunnels |
    Where-Object { $_.public_url -like "https://*" } |
    Select-Object -First 1 -ExpandProperty public_url

if (-not $publicUrl) {
    throw "No https ngrok tunnel found. Start it with: .\start-ngrok-tunnel.ps1"
}

Write-Host $publicUrl
