$ErrorActionPreference = 'Stop'
$rows = Get-Content -Raw 'resolved_sources.json' | ConvertFrom-Json
foreach ($row in $rows) {
    $actual = (Get-FileHash -Algorithm SHA256 $row.path).Hash.ToLowerInvariant()
    if ($actual -ne $row.sha256) { throw "Source hash mismatch: $($row.path)" }
}
Write-Output "Verified $($rows.Count) closed source and driver files"
