param(
    [int] $WaitSeconds = 90
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$EnvFile = Join-Path $ScriptDir ".env"
$ExampleFile = Join-Path $ScriptDir ".env.example"

if (-not (Test-Path -LiteralPath $EnvFile)) {
    Copy-Item -LiteralPath $ExampleFile -Destination $EnvFile
    Write-Host "Created .env from .env.example"
    Write-Host "Edit .env and set LABEL_STUDIO_API_KEY plus NGROK_AUTHTOKEN, then run this script again."
    exit 1
}

function Read-DotEnv {
    param([string] $Path)

    $values = @{}
    foreach ($line in Get-Content -LiteralPath $Path) {
        $trimmed = $line.Trim()
        if (-not $trimmed -or $trimmed.StartsWith("#")) {
            continue
        }

        $parts = $trimmed -split "=", 2
        if ($parts.Count -eq 2) {
            $values[$parts[0].Trim()] = $parts[1].Trim().Trim('"').Trim("'")
        }
    }

    return $values
}

$envValues = Read-DotEnv -Path $EnvFile
$labelStudioKey = $envValues["LABEL_STUDIO_API_KEY"]
$ngrokToken = $envValues["NGROK_AUTHTOKEN"]
$ngrokUiPort = $envValues["NGROK_UI_PORT"]

if (-not $ngrokUiPort) {
    $ngrokUiPort = "4040"
}

if (-not $labelStudioKey -or $labelStudioKey -eq "put_your_label_studio_api_key_here") {
    throw "Set LABEL_STUDIO_API_KEY in .env first."
}

if (-not $ngrokToken -or $ngrokToken -eq "put_your_ngrok_authtoken_here") {
    throw "Set NGROK_AUTHTOKEN in .env first."
}

Write-Host "Starting YOLO Label Studio backend and ngrok tunnel..."
docker compose --profile tunnel up --build -d

$deadline = (Get-Date).AddSeconds($WaitSeconds)
$apiUrl = "http://127.0.0.1:$ngrokUiPort/api/tunnels"
$publicUrl = $null

while ((Get-Date) -lt $deadline) {
    try {
        $response = Invoke-RestMethod -Uri $apiUrl -TimeoutSec 5
        $publicUrl = $response.tunnels |
            Where-Object { $_.public_url -like "https://*" } |
            Select-Object -First 1 -ExpandProperty public_url

        if ($publicUrl) {
            break
        }
    }
    catch {
        Start-Sleep -Seconds 2
        continue
    }

    Start-Sleep -Seconds 2
}

if (-not $publicUrl) {
    Write-Host "ngrok tunnel did not become ready within $WaitSeconds seconds."
    Write-Host "Check logs with: docker compose logs -f ngrok"
    exit 1
}

Write-Host ""
Write-Host "Use this URL in Label Studio -> Settings -> Model -> Connect Model:"
Write-Host $publicUrl
Write-Host ""
Write-Host "Local health check:"
Write-Host "$publicUrl/health"
