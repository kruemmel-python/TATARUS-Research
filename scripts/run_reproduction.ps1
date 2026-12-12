[CmdletBinding()]
param([string]$BuildDirectory = "build-research")
$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$build = if ([System.IO.Path]::IsPathRooted($BuildDirectory)) { $BuildDirectory } else { Join-Path $root $BuildDirectory }
$results = Join-Path $root "reproduction-results"
$cmake = if ($IsWindows -and (Test-Path "C:\Program Files\CMake\bin\cmake.exe")) { "C:\Program Files\CMake\bin\cmake.exe" } else { (Get-Command cmake -ErrorAction Stop).Source }
New-Item -ItemType Directory -Force -Path $results | Out-Null
& $cmake -S $root -B $build -DTATARUS_BUILD_CORTEX=OFF -DTATARUS_BUILD_SHARED=OFF -DTATARUS_BUILD_EXAMPLES=OFF -DTATARUS_BUILD_TESTS=ON
if ($LASTEXITCODE -ne 0) { throw "CMake configuration failed." }
& $cmake --build $build --config Release --parallel
if ($LASTEXITCODE -ne 0) { throw "Build failed." }
function Run-Test($name) {
  $exe = Join-Path $build ($name + ".exe")
  if (!(Test-Path $exe)) { $exe = Join-Path $build ("Release\" + $name + ".exe") }
  & $exe 2>&1 | Tee-Object -FilePath (Join-Path $results ($name + ".log"))
  if ($LASTEXITCODE -ne 0) { throw "$name failed." }
}
Run-Test "tatarus_nervus_tests"
Run-Test "tatarus_social_appraisal_tests"
Get-ChildItem $results -File | Where-Object { $_.Name -ne "SHA256SUMS.txt" } | Get-FileHash -Algorithm SHA256 | Format-Table -AutoSize | Out-File (Join-Path $results "SHA256SUMS.txt")
