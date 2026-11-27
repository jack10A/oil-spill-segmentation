# Share the Oil Spill Studio GUI with a public link (Cloudflare quick tunnel).
# Usage: right-click -> Run with PowerShell, or:
#   powershell -ExecutionPolicy Bypass -File local\share_public_link.ps1
#
# The link stays alive while this machine keeps Streamlit + cloudflared running.
# Press Ctrl+C or close the window to stop, or run:
#   Get-Process streamlit, cloudflared | Stop-Process -Force

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$cloudflared = Join-Path $root "tools\cloudflared.exe"
if (-not (Test-Path $cloudflared)) {
    throw "cloudflared.exe not found at tools\cloudflared.exe"
}

$log = Join-Path $root "tunnel.log"
Remove-Item $log -ErrorAction SilentlyContinue

Write-Host "Starting Streamlit..." -ForegroundColor Cyan
$streamlit = Get-Process streamlit -ErrorAction SilentlyContinue
if (-not $streamlit) {
    Start-Process -FilePath "streamlit" `
        -ArgumentList "run", "local/streamlit_app.py", "--server.port", "8501", "--server.headless", "true" `
        -WindowStyle Hidden
}

$up = $false
for ($i = 0; $i -lt 30; $i++) {
    Start-Sleep -Seconds 2
    try {
        $r = Invoke-WebRequest -Uri "http://localhost:8501" -UseBasicParsing -TimeoutSec 5
        if ($r.StatusCode -eq 200) { $up = $true; break }
    } catch { }
}
if (-not $up) { throw "Streamlit did not start on port 8501" }
Write-Host "Local app is up on http://localhost:8501" -ForegroundColor Green

Write-Host "Opening public tunnel..." -ForegroundColor Cyan
Start-Process -FilePath $cloudflared `
    -ArgumentList "tunnel", "--url", "http://localhost:8501", "--no-autoupdate", "--logfile", $log, "--loglevel", "info" `
    -WindowStyle Hidden

$url = $null
for ($i = 0; $i -lt 40; $i++) {
    Start-Sleep -Seconds 2
    if (Test-Path $log) {
        $m = Select-String -Path $log -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' | Select-Object -First 1
        if ($m) { $url = $m.Matches[0].Value; break }
    }
}
if (-not $url) { throw "Could not detect the public URL; see tunnel.log" }

Set-Content -Path (Join-Path $root "public_link.txt") -Value $url
Set-Clipboard -Value $url

Write-Host ""
Write-Host "Public link (also copied to your clipboard):" -ForegroundColor Yellow
Write-Host "  $url" -ForegroundColor Yellow
Write-Host ""
Write-Host "Keep this window/processes running. The URL changes every time you restart."
Write-Host "Stop with: Get-Process streamlit, cloudflared | Stop-Process -Force"
