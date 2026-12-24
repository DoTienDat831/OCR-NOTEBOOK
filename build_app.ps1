<#
.SYNOPSIS
    Đóng gói toàn bộ ứng dụng OCR Notebook (Frontend React/Vite + Pure Rust Backend nhúng trong Tauri) thành 1 file cài đặt NSIS (.exe).
#>
param(
    [switch]$NoBundle
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$FrontendDir = Join-Path $RootDir "frontend"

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
    if ($NoBundle) {
        npm run tauri build -- --no-bundle
    } else {
        npm run tauri build
    }
} finally {
    Pop-Location
}
