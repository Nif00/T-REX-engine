param(
    [string]$Target = "all",
    [switch]$Clean
)
$ErrorActionPreference = "Stop"

# Find Visual Studio (any 2022 edition with the C++ tools) and the CUDA Toolkit.
$vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw "Visual Studio 2022 (or its Build Tools) with the C++ workload is required" }
$vsRoot = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsRoot) { throw "No Visual Studio installation with the C++ tools was found" }
$vsDev = Join-Path $vsRoot "VC\Auxiliary\Build\vcvars64.bat"
$cudaRoot = if ($env:CUDA_PATH) { $env:CUDA_PATH } else {
    Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA" -Directory -ErrorAction SilentlyContinue |
        Sort-Object { [version]$_.Name.TrimStart('v') } | Select-Object -Last 1 -ExpandProperty FullName
}
if (-not $cudaRoot) { throw "The NVIDIA CUDA Toolkit (12.8 or newer) is required" }
$cudaBin = Join-Path $cudaRoot "bin"
$nvcc = (Join-Path $cudaBin "nvcc.exe") -replace '\\', '/'
if (-not (Test-Path $nvcc)) { throw "nvcc.exe not found at $nvcc" }
$release = (& $nvcc --version | Select-String 'release (\d+\.\d+)').Matches.Groups[1].Value
if ([version]$release -lt [version]"12.8") { throw "CUDA $release is too old: 12.8 or newer is needed for RTX 50 cards" }

$buildDir = Join-Path $PSScriptRoot "build"
if ($Clean -and (Test-Path $buildDir)) {
    Remove-Item -Recurse -Force $buildDir
}

$targetArg = if ($Target -eq "all") { "" } else { "--target $Target" }

$cmdFile = Join-Path $env:TEMP "trex_engine_build.cmd"
@"
@echo off
call "$vsDev"
if errorlevel 1 exit /b 1
set "PATH=$cudaBin;%PATH%"
set "CUDA_PATH=$cudaRoot"
cmake -S "$PSScriptRoot" -B "$buildDir" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$nvcc"
if errorlevel 1 exit /b 1
cmake --build "$buildDir" $targetArg -j 16
if errorlevel 1 exit /b 1
"@ | Set-Content -Encoding ASCII $cmdFile

cmd.exe /c "`"$cmdFile`""
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Build succeeded!" -ForegroundColor Green
