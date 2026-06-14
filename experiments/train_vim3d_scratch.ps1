# ============================================================================
# experiments/train_vim3d_scratch.ps1
# ============================================================================
# Task 1 — Launcher cho train Vision Mamba 3D from Scratch (KL Grading).
#
# Adapt từ: experiments/train_stage2_03_scratch_full_finetune.ps1
# Bỏ: --pretrained-encoder, --init, --freeze-mode (vì train scratch)
# Thêm: --encoder-dim, --encoder-depth, --drop-path-rate (ViM-specific)
#
# Usage (run from Train-from-scratch/ directory):
#   .\experiments\train_vim3d_scratch.ps1 -Mode dry        # build + 1 forward pass (verify pipeline)
#   .\experiments\train_vim3d_scratch.ps1 -Mode smoke      # 1 epoch, 32 samples (quick test)
#   .\experiments\train_vim3d_scratch.ps1 -Mode full       # full training
#
# Without real data (CPU smoke test, no mamba_ssm needed):
#   .\experiments\train_vim3d_scratch.ps1 -Mode dry   -Synthetic
#   .\experiments\train_vim3d_scratch.ps1 -Mode smoke -Synthetic
#
# Override data path:
#   .\experiments\train_vim3d_scratch.ps1 -DataRoot "C:\data\SAG_3D_DESS_v1"
#
# True Mamba requires Linux/CUDA: pip install mamba-ssm causal-conv1d
# ============================================================================

param(
    [ValidateSet("dry", "smoke", "full")]
    [string]$Mode = "smoke",

    # Path relative to Train-from-scratch/ — matches real workspace layout.
    # Override with -DataRoot "absolute\path" if needed.
    [string]$DataRoot       = "..\..\SAG_3D_DESS_v1",
    [string]$OutputDir      = "output/vim3d_scratch",
    [int]   $Epochs         = 100,
    [int]   $BatchSize      = 2,
    [int]   $NumWorkers     = 4,
    [int]   $GradAccumSteps = 1,
    [int]   $EncoderDim     = 192,    # Tiny=192, Small=384
    [int]   $EncoderDepth   = 12,     # number of BidirVimBlocks
    [int]   $LimitSamples   = 0,
    [string]$MambaBackend   = "auto", # auto / mamba_ssm / fallback

    # Synthetic mode: use random data — no real CSV/NPZ files required.
    # Enables DebugFallbackBidirSSM automatically.  For smoke/CI only.
    [switch]$Synthetic
)

$ErrorActionPreference = "Stop"
$env:PYTHONUNBUFFERED = "1"

# ── Locate the Python interpreter ────────────────────────────────────────────
# The launcher runs `python -m src.train_vim3d_classifier`, which requires the
# Train-from-scratch/ root to be the working directory (so `src` is importable).
# Resolve paths from the script location so the launcher works from any cwd.
$TfsRoot    = Split-Path $PSScriptRoot -Parent                       # Train-from-scratch/
$SourceRoot = Split-Path (Split-Path $TfsRoot -Parent) -Parent       # Source code Team - Full/
$SharedVenv = Join-Path $SourceRoot ".venv\Scripts\python.exe"       # shared workspace venv
$LocalVenv  = Join-Path $TfsRoot   "mrivenv\Scripts\python.exe"      # optional local venv

if     (Test-Path $SharedVenv) { $PythonExe = $SharedVenv }
elseif (Test-Path $LocalVenv)  { $PythonExe = $LocalVenv }
else                           { $PythonExe = "python" }

# NOTE: `-m src.train_vim3d_classifier` requires the Train-from-scratch/ root as the
# working directory. This is handled at launch time via Push-Location/Pop-Location
# (see the Launch section) so the caller's cwd is always restored afterwards.

# ── Mode-specific overrides ──────────────────────────────────────────────────
if ($Mode -eq "dry") {
    $RunEpochs       = 1
    $RunLimitSamples = if ($LimitSamples -gt 0) { $LimitSamples } else { 4 }
}
elseif ($Mode -eq "smoke") {
    $RunEpochs       = 1
    $RunLimitSamples = if ($LimitSamples -gt 0) { $LimitSamples } else { 32 }
}
else {
    $RunEpochs       = $Epochs
    $RunLimitSamples = $LimitSamples
}

Write-Host "================================================================"
Write-Host " Task 1: VisionMamba3D — Train from Scratch (KL Grading)"
Write-Host "================================================================"
Write-Host "Mode          : $Mode"
Write-Host "Output dir    : $OutputDir"
Write-Host "Data root     : $DataRoot"
Write-Host "Epochs        : $RunEpochs"
Write-Host "Batch size    : $BatchSize"
Write-Host "Encoder dim   : $EncoderDim"
Write-Host "Encoder depth : $EncoderDepth"
Write-Host "Mamba backend : $MambaBackend"
Write-Host "Synthetic     : $Synthetic"
Write-Host "Python        : $PythonExe"

# ── Build args list ──────────────────────────────────────────────────────────
$RunArgs = @(
    "-u",
    "-m", "src.train_vim3d_classifier",

    # Paths
    "--data-root",    $DataRoot,
    "--train-csv",    "train.csv",
    "--val-csv",      "validation.csv",
    "--test-csv",     "test.csv",
    "--output-dir",   $OutputDir,

    # Model architecture
    "--volume-size",  "120", "160", "160",
    "--patch-size",   "12",  "16",  "16",
    "--encoder-dim",  "$EncoderDim",
    "--encoder-depth","$EncoderDepth",
    "--drop-path-rate", "0.1",
    "--head-dropout", "0.2",
    "--pool",         "mean",
    "--num-classes",  "5",
    "--mamba-backend",$MambaBackend,

    # Training schedule
    "--batch-size",     "$BatchSize",
    "--grad-accum-steps","$GradAccumSteps",
    "--num-workers",    "$NumWorkers",
    "--prefetch-factor","2",
    "--epochs",         "$RunEpochs",
    "--encoder-lr",     "3e-4",   # scratch cần LR cao hơn finetune (1e-5)
    "--head-lr",        "1e-3",
    "--weight-decay",   "0.05",
    "--clip-grad",      "1.0",

    # Loss config
    "--loss",           "focal",
    "--focal-gamma",    "1.2",
    "--class-weights",  "balanced",

    # Data
    "--normalization",  "minmax",
    "--augment",        "light",
    "--save-every",     "0",
    "--amp"
)

if ($Mode -eq "dry") {
    $RunArgs += "--dry-run"
}
if ($RunLimitSamples -gt 0) {
    $RunArgs += "--limit-samples"
    $RunArgs += "$RunLimitSamples"
}
if ($Synthetic) {
    $RunArgs += "--synthetic"
    $RunArgs += "--allow-debug-fallback"
    # num-workers=0 is safest for synthetic on Windows
    $RunArgs += "--num-workers"
    $RunArgs += "0"
    Write-Host "Synthetic mode: real data not required. Debug fallback enabled."
}

# ── Launch ───────────────────────────────────────────────────────────────────
# Run from the Train-from-scratch/ root so `-m src.train_vim3d_classifier` resolves.
# Push/Pop ensures the caller's working directory is restored even if training fails.
Write-Host "`nLaunching Python training process..."
Push-Location $TfsRoot
try {
    & $PythonExe @RunArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Task 1 (ViM scratch) failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

Write-Host "`nDone! Check $OutputDir for:"
Write-Host "  - args.json, vim3d_setup.json    (config)"
Write-Host "  - vim3d_log.csv                   (per-epoch metrics)"
Write-Host "  - best.pt, latest.pt              (checkpoints)"
Write-Host "  - val_metrics_best.json           (best val results)"
Write-Host "  - test_metrics.json               (final test results)"