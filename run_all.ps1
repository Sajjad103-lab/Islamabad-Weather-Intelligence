# One-command runner for Windows PowerShell:  .\run_all.ps1            (download + everything)
#                                              .\run_all.ps1 -SkipDownload   (after importing your own CSV)
param([switch]$SkipDownload)
if (-not (Test-Path .venv)) { python -m venv .venv }
. .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
if (-not $SkipDownload) {
    python -m src.data_collection download
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Download failed. Check the error above (internet/firewall). Alternative: export a CSV and run"
        Write-Host "  python -m src.data_collection import --csv yourfile.csv   then   .\run_all.ps1 -SkipDownload"
        exit 1
    }
}
python -m src.pipeline all
if ($LASTEXITCODE -ne 0) { exit 1 }
python -m pytest -q
if (Get-Command latexmk -ErrorAction SilentlyContinue) {
    Push-Location docs\report; latexmk -pdf -interaction=nonstopmode main.tex; Pop-Location
} else { Write-Host "latexmk not found: install MiKTeX/TeX Live to compile docs\report\main.tex (or use Overleaf)." }
Write-Host "Done. Start the dashboard with:  streamlit run dashboard\app.py"
