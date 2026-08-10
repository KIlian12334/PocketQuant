param(
    [Parameter(Mandatory = $true)]
    [string]$ProjectId,
    [Parameter(Mandatory = $true)]
    [string]$SecretId,
    [Parameter(Mandatory = $true)]
    [string]$PromptLabel
)

$ErrorActionPreference = 'Stop'
$gcloud = Join-Path $env:LOCALAPPDATA 'Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd'
if (-not (Test-Path -LiteralPath $gcloud)) {
    throw 'Google Cloud CLI was not found.'
}

Write-Host ''
Write-Host 'PocketQuant Content · sichere Secret-Eingabe' -ForegroundColor Cyan
Write-Host 'Die Eingabe wird nicht angezeigt und nicht in einer Datei gespeichert.'
$secure = Read-Host $PromptLabel -AsSecureString
$pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try {
    $plain = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer)
    if ([string]::IsNullOrWhiteSpace($plain)) {
        throw 'Es wurde kein Wert eingegeben.'
    }

    $startInfo = [Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $gcloud
    $startInfo.Arguments = "secrets versions add $SecretId --project=$ProjectId --data-file=- --quiet"
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardInput = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $process = [Diagnostics.Process]::Start($startInfo)
    $process.StandardInput.Write($plain)
    $process.StandardInput.Close()
    $stdout = $process.StandardOutput.ReadToEnd()
    $stderr = $process.StandardError.ReadToEnd()
    $process.WaitForExit()
    if ($process.ExitCode -ne 0) {
        throw $stderr
    }
    Write-Host ''
    Write-Host "Gespeichert: $SecretId" -ForegroundColor Green
}
finally {
    $plain = $null
    $secure = $null
    if ($pointer -ne [IntPtr]::Zero) {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer)
    }
}

Read-Host 'Enter drücken, um dieses Fenster zu schließen'
