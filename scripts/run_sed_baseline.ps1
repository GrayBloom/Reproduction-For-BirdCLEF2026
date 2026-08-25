param(
    [int]$Epochs = 15,
    [int]$BatchSize = 8,
    [int]$NumWorkers = 0,
    [switch]$Pretrained
)

$root = 'D:\RaceNew2026\BridCLEF'
$arguments = @(
    '-m', 'src.birdclef2026.train_sed_baseline',
    '--data-root', "$root\data",
    '--output-dir', "$root\outputs\sed_baseline_b0",
    '--epochs', $Epochs,
    '--batch-size', $BatchSize,
    '--num-workers', $NumWorkers
)
if ($Pretrained) {
    $arguments += '--pretrained'
}

Push-Location $root
try {
    python @arguments
} finally {
    Pop-Location
}
