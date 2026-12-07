# Release build with CUDA. Run from the repo root:
#   powershell -ExecutionPolicy Bypass -File scripts\build-windows.ps1 [-ComputeCap 80] [-TargetDir D:\cargo-target\kotoba-subs]
#
# nvcc needs cl.exe, so the build runs inside a vcvars64 shell (Visual Studio Build Tools).
#
# -ComputeCap: the GPU architecture candle's CUDA kernels are compiled for. The default, 80,
# produces compute_80 PTX, which the driver JIT-compiles for any newer GPU on first run
# (then caches). That covers RTX 50-series (Blackwell, sm_120) with CUDA toolkits older than
# 12.8. Note: compute_90 PTX does NOT JIT on Blackwell. With CUDA >= 12.8, 120 builds natively.
param([string]$ComputeCap = "80", [string]$TargetDir = "")

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio Build Tools with the C++ workload not found" }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'

$env:CUDA_COMPUTE_CAP = $ComputeCap
if ($TargetDir) { $env:CARGO_TARGET_DIR = $TargetDir }
cmd /c "`"$vcvars`" >nul && cargo build --release 2>&1"
exit $LASTEXITCODE
