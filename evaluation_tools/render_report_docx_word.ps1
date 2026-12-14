$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
$inputPath = Join-Path $workspace 'codex_handoff\Report_Vietnamese.docx'
$qaDir = Join-Path $workspace 'tmp\report_docx\qa'
New-Item -ItemType Directory -Path $qaDir -Force | Out-Null
$pdfPath = Join-Path $qaDir 'Report_Vietnamese.pdf'
$wordReportApp = $null
$wordReportDoc = $null
try {
    $wordReportApp = New-Object -ComObject Word.Application
    $wordReportApp.Visible = $false
    $wordReportApp.DisplayAlerts = 0
    $wordReportDoc = $wordReportApp.Documents.Open($inputPath, $false, $false)
    $wordReportDoc.TrackRevisions = $false
    $tocRange = $wordReportDoc.Content.Duplicate
    $found = $tocRange.Find.Execute('DOCX_TOC_INSERT_HERE')
    if ($found) {
        $tocRange.Text = ''
        $toc = $wordReportDoc.TablesOfContents.Add($tocRange, $true, 1, 3, $false, '', $true, $true, '', $true, $true, $true)
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($toc)
    }
    for ($i=0; $i -lt 3; $i++) {
        $style = $wordReportDoc.Styles.Item(-20-$i)
        $style.Font.Name = 'Times New Roman'
        $style.Font.Size = 10.5
        $style.Font.Color = 0
        $style.ParagraphFormat.SpaceAfter = 0
        $style.ParagraphFormat.SpaceBefore = 0
        $style.ParagraphFormat.LineSpacingRule = 0
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($style)
    }
    [void]$wordReportDoc.Fields.Update()
    $wordReportDoc.Repaginate()
    foreach ($tocItem in $wordReportDoc.TablesOfContents) {
        $tocItem.Update()
        $tocItem.UpdatePageNumbers()
    }
    $wordReportDoc.Repaginate()
    $wordReportDoc.Save()
    $wordReportDoc.ExportAsFixedFormat($pdfPath, 17)
    $result = @{pages=$wordReportDoc.ComputeStatistics(2); tables=$wordReportDoc.Tables.Count; images=$wordReportDoc.InlineShapes.Count; renderer='Microsoft Word 16.0 hidden COM'; pdf=$pdfPath}
    $result | ConvertTo-Json | Set-Content (Join-Path $qaDir 'word_render.json') -Encoding utf8
    $result | ConvertTo-Json
} finally {
    if ($null -ne $wordReportDoc) {
        $wordReportDoc.Close(0)
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($wordReportDoc)
    }
    if ($null -ne $wordReportApp) {
        $wordReportApp.Quit()
        [void][Runtime.InteropServices.Marshal]::ReleaseComObject($wordReportApp)
    }
}
