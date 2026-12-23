param(
    [string]$RunName = "qwen35_9b_10ep_evidence_live",
    [int]$Tail = 40
)

$logPath = "d:\Ruet\local_lab\runs\$RunName\train_live.log"
Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host " LIVE MONITOR: $logPath" -ForegroundColor Cyan
Write-Host " Press Ctrl+C to stop watching (training keeps running in background)." -ForegroundColor Yellow
Write-Host "========================================================================" -ForegroundColor Cyan

while (-not (Test-Path $logPath)) {
    Write-Host "Waiting for $logPath to be created..." -ForegroundColor DarkGray
    Start-Sleep -Seconds 2
}

Get-Content -Path $logPath -Wait -Tail $Tail
