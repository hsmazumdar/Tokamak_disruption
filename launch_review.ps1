param(
    [string]$Mode = "summary",
    [string]$Step = "all",
    [string]$DataRoot = ""
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$argsList = @("$scriptDir\launch_review.py", "--mode", $Mode)
if ($Mode -eq "run") {
    $argsList += @("--step", $Step)
    if ($DataRoot -ne "") {
        $argsList += @("--data-root", $DataRoot)
    }
}
python @argsList
