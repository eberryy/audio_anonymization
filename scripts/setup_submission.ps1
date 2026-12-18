param(
    [string]$Python = 'python',
    [switch]$ReuseTorch
)
# Windows PowerShell: Python 3.10 and an NVIDIA driver are required.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $Arguments" }
}
Invoke-Checked $Python @('-c', 'import sys; assert sys.version_info[:2] == (3,10), "Use Python 3.10"')
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
try {
    # Editable builds can fail when the host TEMP path contains braces.
    $buildTemp = Join-Path (Get-Location) '.venv-build-tmp'
    New-Item -ItemType Directory -Force -Path $buildTemp | Out-Null
    $env:TEMP = $buildTemp
    $env:TMP = $buildTemp
    foreach ($name in @('f3', 'seca')) {
        $venv = ".venv-$name-win"
        $venvArgs = @('-m','venv',$venv)
        if ($ReuseTorch) { $venvArgs += '--system-site-packages' }
        Invoke-Checked $Python $venvArgs
        $exe = Join-Path (Get-Location) "$venv/Scripts/python.exe"
        if (-not $ReuseTorch) {
            Invoke-Checked $exe @('-m','pip','install','torch==2.5.1','torchaudio==2.5.1','--index-url','https://download.pytorch.org/whl/cu121')
        }
        Invoke-Checked $exe @('-c', 'import torch,torchaudio; assert torch.__version__.split("+")[0] == "2.5.1"; assert torchaudio.__version__.split("+")[0] == "2.5.1"; assert torch.cuda.is_available()')
        $constraints = Join-Path $buildTemp 'constraints.txt'
        @('torch==2.5.1','torchaudio==2.5.1','numpy==1.26.4','transformers==4.51.3') | Set-Content -Encoding ascii $constraints
        $requirements = if ($name -eq 'f3') {'requirements/inference-f3.txt'} else {'requirements/inference-seca.txt'}
        Invoke-Checked $exe @('-m','pip','install','-c',$constraints,'-r',$requirements)
    }
    $source = 'tools/F5-TTS-seca'
    New-Item -ItemType Directory -Force -Path $source | Out-Null
    if (-not (Test-Path "$source/.git")) { Invoke-Checked 'git' @('-C',$source,'init') }
    $revision = '600e5fdfbf319f84735557aca80a7aaf60d487e6'
    Invoke-Checked 'git' @('-C',$source,'fetch','--depth','1','https://github.com/SWivid/F5-TTS.git',$revision)
    Invoke-Checked 'git' @('-C',$source,'checkout','--detach',$revision)
    Invoke-Checked '.venv-seca-win/Scripts/python.exe' @('-m','pip','install','--no-deps','-e',$source)
    if (-not (Test-Path 'configs/local.json')) {
        @{
            asset_root = '../assets/runtime'; f3_python = '../.venv-f3-win/Scripts/python.exe'
            seca_python = '../.venv-seca-win/Scripts/python.exe'; gpu = '0'
            max_seconds = 30; timeout_seconds = 1800; seed = 2026; steps = 16; weight = -0.5
        } | ConvertTo-Json | Set-Content -Encoding ascii configs/local.json
    }
    Write-Host 'Installed. Extract runtime.tar.gz into assets, then run .\.venv-f3-win\Scripts\python.exe -m submission_app doctor --probe.'
} finally {
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
}
