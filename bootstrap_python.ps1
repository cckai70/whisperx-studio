#Requires -Version 5.1
<#
.SYNOPSIS
  Automatically downloads and prepares an isolated, portable Python 3.12 runtime
  inside .runtime\python\ so WhisperX Studio works on Windows without pre-installing Python.

.DESCRIPTION
  Tries domestic China fast mirror (Alibaba npmmirror python-build-standalone) first,
  then falls back to the official PSF Python 3.12 NuGet package (global CDN).
  Includes python.exe, pythonw.exe, venv, pip, ssl, and full stdlib.
#>

param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$BaseDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RuntimeRoot = Join-Path $BaseDir ".runtime"
$PythonDir = Join-Path $RuntimeRoot "python"
$PythonExe = Join-Path $PythonDir "python.exe"
$TmpDir = Join-Path $RuntimeRoot "_tmp"

function Test-PortablePython {
    param([string]$ExePath)
    if (-not (Test-Path -LiteralPath $ExePath)) { return $false }
    try {
        $out = & $ExePath -c "import sys, ssl, venv, http.server; ok = (3, 10) <= sys.version_info[:2] <= (3, 12); print(sys.version.split()[0] if ok else 'BAD'); raise SystemExit(0 if ok else 1)" 2>$null
        return ($LASTEXITCODE -eq 0 -and $out -and $out.Trim() -ne "BAD")
    } catch {
        return $false
    }
}

function Invoke-FileDownload {
    param(
        [Parameter(Mandatory=$true)][string]$Url,
        [Parameter(Mandatory=$true)][string]$DestPath
    )
    $curl = Get-Command "curl.exe" -ErrorAction SilentlyContinue
    if ($curl) {
        $prevEap = $ErrorActionPreference
        try {
            $ErrorActionPreference = "Continue"
            & $curl.Source -fL --retry 3 --retry-delay 2 --connect-timeout 20 --progress-bar -o $DestPath $Url
            $code = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $prevEap
        }
        if ($code -eq 0 -and (Test-Path -LiteralPath $DestPath) -and ((Get-Item -LiteralPath $DestPath).Length -gt 5000000)) {
            return
        }
        throw "curl download failed (exit code $code)"
    }

    $prevProgress = $ProgressPreference
    try {
        $ProgressPreference = "SilentlyContinue"
        $wc = New-Object System.Net.WebClient
        $wc.Headers.Add("User-Agent", "WhisperX-Studio/1.0")
        $wc.DownloadFile($Url, $DestPath)
        if (-not (Test-Path -LiteralPath $DestPath) -or ((Get-Item -LiteralPath $DestPath).Length -le 5000000)) {
            throw "Downloaded file is unexpectedly small or missing"
        }
    } finally {
        $ProgressPreference = $prevProgress
    }
}

function Reset-TempDir {
    if (Test-Path -LiteralPath $TmpDir) {
        Remove-Item -LiteralPath $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null
}

function Install-FromNpmMirror {
    $tar = Get-Command "tar.exe" -ErrorAction SilentlyContinue
    if (-not $tar) {
        Write-Host "    [跳过] 系统未提供 tar.exe，切换至 ZIP 源..." -ForegroundColor Yellow
        return $false
    }

    Write-Host "[1/2] 正在尝试国内镜像源（阿里云 npmmirror · python-build-standalone 3.12）..." -ForegroundColor Cyan
    $indexUrl = "https://registry.npmmirror.com/-/binary/python-build-standalone/"
    $dirs = Invoke-RestMethod -Uri $indexUrl -TimeoutSec 20 -Headers @{ "User-Agent" = "WhisperX-Studio/1.0" }
    if (-not $dirs) { return $false }

    $releaseDirs = $dirs | Where-Object { $_.type -eq "dir" -and $_.name -match '^\d{8}/$' } | Sort-Object -Property name -Descending | Select-Object -First 6
    $downloadUrl = $null
    $fileName = $null

    foreach ($d in $releaseDirs) {
        $tagUrl = "$indexUrl$($d.name)"
        try {
            $files = Invoke-RestMethod -Uri $tagUrl -TimeoutSec 20 -Headers @{ "User-Agent" = "WhisperX-Studio/1.0" }
        } catch {
            continue
        }
        $match = $files | Where-Object {
            $_.name -match '^cpython-3\.12\.\d+\+\d+-x86_64-pc-windows-msvc-install_only\.tar\.gz$'
        } | Select-Object -First 1

        if (-not $match) {
            $match = $files | Where-Object {
                $_.name -match '^cpython-3\.12\.\d+\+\d+-x86_64-pc-windows-msvc-install_only_stripped\.tar\.gz$'
            } | Select-Object -First 1
        }
        if ($match) {
            $downloadUrl = $match.url
            $fileName = $match.name
            break
        }
    }

    if (-not $downloadUrl) { return $false }

    Reset-TempDir
    $archivePath = Join-Path $TmpDir $fileName
    $extractDir = Join-Path $TmpDir "extract"
    New-Item -ItemType Directory -Path $extractDir -Force | Out-Null

    Write-Host "    正在下载 $fileName ..." -ForegroundColor Gray
    Invoke-FileDownload -Url $downloadUrl -DestPath $archivePath

    Write-Host "    正在解压便携版 Python 3.12..." -ForegroundColor Gray
    $prevEap = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        & $tar.Source -xzf $archivePath -C $extractDir
        $tarCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($tarCode -ne 0) {
        throw "tar extract failed (exit code $tarCode)"
    }

    $candidate = Join-Path $extractDir "python"
    $candidateExe = Join-Path $candidate "python.exe"
    if (-not (Test-PortablePython -ExePath $candidateExe)) {
        throw "Extracted portable Python failed health verification"
    }

    if (Test-Path -LiteralPath $PythonDir) {
        Remove-Item -LiteralPath $PythonDir -Recurse -Force
    }
    Move-Item -LiteralPath $candidate -Destination $PythonDir
    return $true
}

function Install-FromNuGet {
    Write-Host "[2/2] 正在尝试官方 PSF 便携包（NuGet Python 3.12.8）..." -ForegroundColor Cyan
    $nugetUrl = "https://www.nuget.org/api/v2/package/python/3.12.8"

    Reset-TempDir
    $zipPath = Join-Path $TmpDir "python.3.12.8.zip"
    $extractDir = Join-Path $TmpDir "extract"
    New-Item -ItemType Directory -Path $extractDir -Force | Out-Null

    Write-Host "    正在下载 Python 3.12.8 官方便携包 (~29 MB)..." -ForegroundColor Gray
    Invoke-FileDownload -Url $nugetUrl -DestPath $zipPath

    Write-Host "    正在解压便携版 Python 3.12.8..." -ForegroundColor Gray
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $extractDir)

    $candidate = Join-Path $extractDir "tools"
    $candidateExe = Join-Path $candidate "python.exe"
    if (-not (Test-PortablePython -ExePath $candidateExe)) {
        throw "Extracted NuGet Python failed health verification"
    }

    if (Test-Path -LiteralPath $PythonDir) {
        Remove-Item -LiteralPath $PythonDir -Recurse -Force
    }
    Move-Item -LiteralPath $candidate -Destination $PythonDir
    return $true
}

if (-not $Force -and (Test-PortablePython -ExePath $PythonExe)) {
    exit 0
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  WhisperX Studio · 自动准备内置便携版 Python 3.12（免安装）" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "提示：仅首次启动需要下载约 30 MB，解压至项目目录 .runtime\python\，"
Write-Host "不会修改系统环境变量或注册表，后续启动将完全离线秒开。"
Write-Host ""

New-Item -ItemType Directory -Path $RuntimeRoot -Force | Out-Null

$ok = $false
try {
    $ok = Install-FromNpmMirror
} catch {
    Write-Host "    [提示] 阿里云 npmmirror 源下载未成功：$($_.Exception.Message)" -ForegroundColor Yellow
    $ok = $false
}

if (-not $ok) {
    try {
        $ok = Install-FromNuGet
    } catch {
        Write-Host "    [提示] 官方 NuGet 源下载未成功：$($_.Exception.Message)" -ForegroundColor Yellow
        $ok = $false
    }
}

if (Test-Path -LiteralPath $TmpDir) {
    Remove-Item -LiteralPath $TmpDir -Recurse -Force -ErrorAction SilentlyContinue
}

if ($ok -and (Test-PortablePython -ExePath $PythonExe)) {
    $ver = (& $PythonExe --version 2>&1)
    Write-Host ""
    Write-Host "[成功] 内置便携版 $ver 已就绪：$PythonDir" -ForegroundColor Green
    exit 0
}

Write-Host ""
Write-Host "[错误] 自动下载内置 Python 3.12 失败，请检查网络连接后重试。" -ForegroundColor Red
exit 1
