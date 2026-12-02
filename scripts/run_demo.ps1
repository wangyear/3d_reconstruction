param(
    [string]$Config = "configs/default.yaml",
    [string]$Output = "data/demo",
    [string]$ReferenceModel = ""
)

$ErrorActionPreference = "Stop"

python -m space_lidar_relative_navigation.cli generate-demo --output $Output

$mapArgs = @(
    "-m", "space_lidar_relative_navigation.cli",
    "run",
    "--config", $Config
)

if ($ReferenceModel) {
    $mapArgs += @("--reference-model", $ReferenceModel)
}

python @mapArgs
