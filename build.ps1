param(
    [string]$Config = "Release",
    [switch]$Clean
)

$ErrorActionPreference = "Stop"

# Auto-locate CMake from PATH or Visual Studio 2022/18
$cmake = Get-Command cmake -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
if (-not $cmake) {
    $candidates = @(
        "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe",
        "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { $cmake = $c; break }
    }
}
if (-not $cmake) {
    throw "CMake not found in PATH or Visual Studio installation."
}

if ($Clean -and (Test-Path "build")) {
    Remove-Item -Recurse -Force "build"
}

Write-Host "[DiceRNN] Configuring C/C++ build with $cmake..."
& $cmake -S . -B build -A x64
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[DiceRNN] Building ($Config)..."
& $cmake --build build --config $Config --parallel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[DiceRNN] Build complete -> build\$Config\{dicernn-cli,dicernn-server,dicernn-train,dicernn-wsp,dicernn-pulse,dicernn-tests}.exe"
