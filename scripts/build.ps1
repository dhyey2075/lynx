param(
    [ValidateSet("cli", "app", "all")]
    [string]$Target = "all",
    [switch]$DebugBuild
)

$ErrorActionPreference = "Stop"

$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat not found at $vcvars"
}

$cmakeExe = Get-Command cmake -ErrorAction SilentlyContinue
if ($cmakeExe) {
    $cmakeDir = Split-Path $cmakeExe.Source -Parent
} else {
    $found = Get-ChildItem "$env:LOCALAPPDATA\Microsoft\WinGet" -Recurse -Filter "cmake.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $found) { throw "cmake.exe not found" }
    $cmakeDir = $found.DirectoryName
}

$nasmExe = Get-Command nasm -ErrorAction SilentlyContinue
if ($nasmExe) {
    $nasmDir = Split-Path $nasmExe.Source -Parent
} else {
    $found = Get-ChildItem "$env:LOCALAPPDATA\nasm" -Recurse -Filter "nasm.exe" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $found) { throw "nasm.exe not found" }
    $nasmDir = $found.DirectoryName
}

$nasmPath = (Join-Path $nasmDir "nasm.exe") -replace '\\', '/'
$profileFlag = if ($DebugBuild) { "" } else { "--release" }

function Invoke-CargoBuild([string]$Package) {
    Write-Host "Building package '$Package' ($($profileFlag.Trim()))..." -ForegroundColor Cyan
    $cmd = "call `"$vcvars`" >nul && set `"PATH=$cmakeDir;$nasmDir;%PATH%`" && set `"CMAKE_GENERATOR=NMake Makefiles`" && set `"CMAKE_ASM_NASM_COMPILER=$nasmPath`" && cargo build -p $Package $profileFlag"
    cmd /c $cmd
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build -p $Package failed with exit code $LASTEXITCODE"
    }
}

if ($Target -eq "cli" -or $Target -eq "all") {
    Invoke-CargoBuild "cli"
}

if ($Target -eq "app" -or $Target -eq "all") {
    $resDir = "crates\app\src-tauri\resources"
    New-Item -ItemType Directory -Force -Path $resDir | Out-Null
    if (Test-Path "target\release\lynx-cli.exe") {
        Copy-Item "target\release\lynx-cli.exe" "$resDir\" -Force
        foreach ($dll in @("onnxruntime_providers_cuda.dll", "onnxruntime_providers_shared.dll")) {
            if (Test-Path "target\release\$dll") {
                Copy-Item "target\release\$dll" "$resDir\" -Force
            }
        }
    }
    Push-Location "crates\app"
    try {
        npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw "Frontend build failed" }
    } finally {
        Pop-Location
    }
    Invoke-CargoBuild "app"
}

Write-Host "Build completed successfully." -ForegroundColor Green
