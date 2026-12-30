# Download (if absent) and SHA-256-verify a prebuilt eth-xmss-vrf native archive.
param(
    [Parameter(Mandatory = $true)][string]$Dst,
    [Parameter(Mandatory = $true)][string]$Url,
    [Parameter(Mandatory = $true)][string]$Expected
)

$ErrorActionPreference = 'Stop'

function Verify-File([string]$Path) {
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
    if ($actual -ne $Expected) {
        throw "SHA-256 mismatch for ${Path}: expected $Expected, got $actual"
    }
}

if (Test-Path -LiteralPath $Dst -PathType Leaf) {
    Verify-File $Dst
    exit 0
}

$tmp = $Dst + '.part.' + [IO.Path]::GetRandomFileName()
$curlArgs = @('-fsSL', '--retry', '3')
if ($Url.StartsWith('https://')) {
    $curlArgs += @('--proto', '=https')
}
$curlArgs += @('--create-dirs', '-o', $tmp, '--', $Url)

try {
    & curl.exe @curlArgs
    if ($LASTEXITCODE -ne 0) {
        throw ("curl.exe exited with code $LASTEXITCODE")
    }
    Verify-File $tmp
    Move-Item -Force -LiteralPath $tmp -Destination $Dst
} catch {
    Remove-Item -Force -ErrorAction SilentlyContinue -LiteralPath $tmp
    if (Test-Path -LiteralPath $Dst -PathType Leaf) {
        Verify-File $Dst
        exit 0
    }
    throw
}
