param(
    [Parameter(Mandatory=$true)][string]$Docx,
    [Parameter(Mandatory=$true)][string]$Pdf
)
$ErrorActionPreference = "Stop"
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($Docx, $false, $false)
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() | Out-Null }
    $doc.Fields.Update() | Out-Null
    $doc.Repaginate()
    $pages = $doc.ComputeStatistics(2)
    $words = $doc.ComputeStatistics(0)
    $doc.Save()
    $doc.ExportAsFixedFormat($Pdf, 17)
    Write-Output "pages=$pages words=$words"
    foreach ($toc in $doc.TablesOfContents) {
        Write-Output "--- TOC ---"
        Write-Output $toc.Range.Text
    }
    $doc.Close(0)
} finally {
    try { $word.Quit() } catch {}
    try { [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null } catch {}
    [GC]::Collect()
    [GC]::WaitForPendingFinalizers()
    # Word may keep the file handle after Quit; end only headless instances.
    for ($i = 0; $i -lt 10; $i++) {
        Start-Sleep -Milliseconds 500
        $left = Get-Process WINWORD -ErrorAction SilentlyContinue |
            Where-Object { $_.MainWindowTitle -eq "" }
        if (-not $left) { break }
        $left | Stop-Process -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 500
}

# Word rewrites "last saved by" with the local profile name; restore the real author.
Push-Location (Split-Path -Parent $PSScriptRoot)
try { & python -m report.set_props $Docx } finally { Pop-Location }
