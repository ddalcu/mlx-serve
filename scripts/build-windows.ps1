# One-shot Windows (NVIDIA CUDA) build from a fresh checkout: checks prerequisites,
# initializes the submodules, stages Zig, MLX + mlx-c and llama.cpp, builds
# zig-out\bin\mlx-serve.exe and packages it with its DLLs in dist\.
#
#   powershell -File scripts\build-windows.ps1
#
# MLX_CUDA_ARCHITECTURES  GPU compute capabilities, e.g. "120" (default "75;86;120": RTX 20-50).
# ZIG_CPU                 CPU baseline for the zig build, e.g. x86_64_v3 (CI); default native.
# ZIG_OPTIMIZE            `zig build -Doptimize=`, default ReleaseFast (Debug on pull requests).
# ZIG_BUILD_ARGS          Extra `zig build` arguments, space separated.
# -NoZip                  Stage dist\mlx-serve-windows-x64 without zipping it (CI on a PR).
#
# Building MLX needs the CUDA 13.0 toolkit (CUDA_PATH) and cuDNN 9 (CUDNN_PATH); see
# build-mlx-windows.ps1. The package runs on a machine with an NVIDIA driver, a CUDA 13
# toolkit and cuDNN 9: both engines load those, so no CUDA DLL ships in it.
param([switch]$NoZip)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
. (Join-Path $PSScriptRoot "windows-env.ps1")

# MSVC's environment is only needed when staging MLX or reading llama DLL exports (warm hits skip it).
$mlxReady = (Test-Path "lib\mlx-win\bin\mlx.dll") -and (Test-Path "lib\mlx-win\.version")
$llamaReady = (Test-Path "lib\llama-win\lib\llama.lib") -and (Test-Path "lib\llama-win\lib\mtmd.lib") `
    -and (Test-Path "lib\llama-win\bin\mtmd.dll") `
    -and (Test-Path "lib\llama-win\include\llama.h") -and (Test-Path "lib\llama-win\include\mtmd.h") `
    -and (Test-Path "lib\llama-win\include\mtmd-helper.h") -and (Test-Path "lib\llama-win\.version")
if (-not ($mlxReady -and $llamaReady)) { Import-MsvcEnv }
$gitBash = Get-GitBash
function Bash($script) {
    & $gitBash -c $script
    if ($LASTEXITCODE) { throw "bash: $script failed" }
}

# Sources and toolchain.
Bash "scripts/check-submodules.sh --fix"
Bash "scripts/fetch-zig.sh"
$zig = Join-Path $Root ".zig-toolchain\zig.exe"

# Engines: MLX + mlx-c (MSVC), llama.cpp (its Windows CUDA release).
& (Join-Path $PSScriptRoot "build-mlx-windows.ps1")
Bash "LLAMA_TARGET=windows scripts/fetch-llama.sh"

# mlx-serve.
$cpu = @(if ($env:ZIG_CPU) { "-Dcpu=$env:ZIG_CPU" }) # @(): an `if` would unroll a one-item array to a string
$extra = @(if ($env:ZIG_BUILD_ARGS) { $env:ZIG_BUILD_ARGS -split ' ' })
$optimize = if ($env:ZIG_OPTIMIZE) { $env:ZIG_OPTIMIZE } else { "ReleaseFast" }
& $zig build -Dtarget=x86_64-windows-gnu "-Doptimize=$optimize" --summary all @cpu @extra
if ($LASTEXITCODE) { throw "zig build failed" }

# Package: the exe beside every DLL it loads, and MLX's headers for its kernel JIT.
$pkg = Join-Path $Root "dist\mlx-serve-windows-x64"
Remove-Item -Recurse -Force $pkg -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $pkg | Out-Null
Copy-Item zig-out\bin\mlx-serve.exe, lib\mlx-win\bin\*.dll, LICENSE, LICENSE-APACHE-2.0, NOTICE $pkg
if (-not $NoZip) { Copy-Item -Recurse lib\mlx-win\include "$pkg\include" }
$llama = "lib\llama-win\bin"
Copy-Item "$llama\llama.dll", "$llama\mtmd.dll", "$llama\ggml.dll", "$llama\ggml-base.dll", "$llama\ggml-cuda.dll", "$llama\ggml-cpu-*.dll", "$llama\libomp.dll" $pkg
if ($NoZip) { Write-Host "== built $pkg"; exit 0 }
Compress-Archive -Force -Path "$pkg\*" -DestinationPath "$pkg.zip"
Write-Host "== built $pkg.zip"
