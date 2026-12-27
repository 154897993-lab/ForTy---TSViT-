$ErrorActionPreference='Stop'
$root='D:\codex工作区\森林\ruan_work_20261118\37_论文一P2预实验组长审阅_20261118_v1'
$inputPath=Join-Path $root '00_论文一P2预实验组长审阅报告_20261118.docx'
$pdfPath=Join-Path $root '00_论文一P2预实验组长审阅报告_20261118.pdf'
$word=$null
$document=$null
try {
 $word=New-Object -ComObject Word.Application
 $word.Visible=$false
 $word.DisplayAlerts=0
 $word.AutomationSecurity=3
 $document=$word.Documents.Open($inputPath,$false,$true)
 $document.Repaginate()
 $pages=$document.ComputeStatistics(2)
 $document.ExportAsFixedFormat($pdfPath,17)
 [pscustomobject]@{PDF=$pdfPath;Pages=$pages}|ConvertTo-Json -Compress
} finally {
 if($null -ne $document){$document.Close(0);[void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($document)}
 if($null -ne $word){$word.Quit();[void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($word)}
}
