# Runs every system over every prepared set, then scores. Windows + CUDA.
#   powershell -ExecutionPolicy Bypass -File bench\run_all.ps1 -Root D:\kotoba-bench -Exe <path to kotoba-subs.exe>
# Expects <Root>\venv (see bench\README.md) and <Root>\data from prepare.py.
param(
    [Parameter(Mandatory)] [string]$Root,
    [Parameter(Mandatory)] [string]$Exe,
    [string[]]$Systems = @('cohere-rust', 'kotoba-rust', 'cohere-hf', 'kotoba-hf'),
    [string[]]$Sets = @('jsut', 'cv8', 'reazon', 'fleurs', 'long_reazon', 'long_fleurs')
)
$env:HF_HOME = "$Root\hf"
$py = "$Root\venv\Scripts\python.exe"
$bench = $PSScriptRoot
$hyps = "$bench\results"

foreach ($sys in $Systems) {
    New-Item -ItemType Directory -Force "$hyps\$sys" | Out-Null
    foreach ($set in $Sets) {
        $manifest = "$Root\data\$set\manifest.jsonl"
        $out = "$hyps\$sys\$set.jsonl"
        if (Test-Path $out) { "skip $sys/$set (already done)"; continue }
        $t = Measure-Command {
            if ($sys -like '*-rust') {
                & $Exe --asr-bench $manifest "$out.tmp" ($sys -replace '-rust$', '') 2>&1 | Out-Null
            } else {
                & $py "$bench\run_hf.py" --system $sys --manifest $manifest --out "$out.tmp" 2>&1 | Out-Null
            }
        }
        if ($LASTEXITCODE -eq 0 -and (Test-Path "$out.tmp")) {
            Move-Item -Force "$out.tmp" $out
            "done $sys/$set in $([int]$t.TotalSeconds)s"
        } else {
            "FAILED $sys/$set (exit $LASTEXITCODE)"
        }
    }
}
& $py "$bench\score.py" --data "$Root\data" --hyps $hyps --out "$bench\RESULTS.md"
