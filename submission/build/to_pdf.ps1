# Convert a .docx to PDF with the installed Word-compatible COM server (WPS Office here) and print the page count.
param([string]$Docx, [string]$Pdf)
$app = New-Object -ComObject Word.Application
$app.Visible = $false
try {
    $doc = $app.Documents.Open($Docx, $false, $true)
    $doc.Repaginate()
    "pages: $($doc.ComputeStatistics(2))"
    $doc.ExportAsFixedFormat($Pdf, 17)
    $doc.Close($false)
} finally {
    try { $app.Quit() } catch { }
}
