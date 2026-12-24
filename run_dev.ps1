<#
.SYNOPSIS
    Chạy OCR Notebook ở chế độ Dev (Frontend Vite + Tauri + Pure Rust Backend nhúng sẵn trong 1 tiến trình).
#>
$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$FrontendDir = Join-Path $RootDir "frontend"

# Tự động nạp môi trường MSVC (link.exe) nếu chưa có trong PATH
if (-not (Get-Command "link.exe" -ErrorAction SilentlyContinue)) {
    $vsDevShell = Get-Item @(
        "C:\Program Files\Microsoft Visual Studio\*\*\Common7\Tools\Launch-VsDevShell.ps1",
        "C:\Program Files (x86)\Microsoft Visual Studio\*\*\Common7\Tools\Launch-VsDevShell.ps1"
    ) -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 1

    if ($vsDevShell) {
        Write-Host "Đang nạp môi trường MSVC từ: $($vsDevShell.FullName)" -ForegroundColor DarkGray
        & $vsDevShell.FullName -Arch amd64 -SkipAutomaticLocation *> $null
    }
}

Push-Location $FrontendDir
try {
    if (-not (Test-Path (Join-Path $FrontendDir "node_modules"))) {
        npm install
    }
    npm run tauri dev
} finally {
    Pop-Location
}
