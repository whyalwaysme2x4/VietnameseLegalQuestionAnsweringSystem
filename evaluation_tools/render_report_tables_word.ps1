$ErrorActionPreference = 'Stop'
$reportRoot = Split-Path -Parent $PSScriptRoot
$inputDocx = Join-Path $reportRoot 'codex_handoff/report_tables_sonnet55/TABLES_17_23.docx'
$outputPdf = Join-Path $reportRoot 'tmp/pdfs/report_tables_sonnet55/TABLES_17_23.pdf'
New-Item -ItemType Directory -Force (Split-Path -Parent $outputPdf) | Out-Null
$wordApp = $null
$reportDoc = $null
try {
    $wordApp = New-Object -ComObject Word.Application
    $wordApp.Visible = $false
    $wordApp.DisplayAlerts = 0
    $wordApp.AutomationSecurity = 3
    $reportDoc = $wordApp.Documents.Open($inputDocx, $false, $true, $false)
    $reportDoc.Repaginate()
    $pageCount = $reportDoc.ComputeStatistics(2)
    $reportDoc.ExportAsFixedFormat($outputPdf, 17)
    Write-Output "Word rendered report tables: $pageCount pages"
}
finally {
    if ($reportDoc) {
        $reportDoc.Close(0)
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($reportDoc)
    }
    if ($wordApp) {
        $wordApp.Quit()
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($wordApp)
    }
}
