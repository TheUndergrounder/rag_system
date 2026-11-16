"""Convert legacy Word documents without changing the original download asset."""

import os
import shutil
import subprocess
from pathlib import Path


def convert_doc(source: Path, output_dir: Path) -> Path:
    """Use an installed LibreOffice or Windows Word; fail explicitly otherwise."""
    source = source.resolve(strict=True)
    target = output_dir / (source.stem + ".docx")
    office = os.getenv("LIBREOFFICE_PATH") or shutil.which("soffice") or shutil.which("libreoffice")
    if office:
        command = [office, "-env:UserInstallation=" + (output_dir / "profile").as_uri(),
                   "--headless", "--convert-to", "docx", "--outdir", str(output_dir), str(source)]
        environment = None
    elif os.name == "nt":
        shell = shutil.which("powershell.exe")
        if shell is None:
            raise RuntimeError("Legacy DOC requires LibreOffice or Microsoft Word and Windows PowerShell")
        # Fixed code and environment arguments keep document paths out of shell syntax.
        script = r"""$ErrorActionPreference = 'Stop'
$word = $null
$document = $null
$sourcePath = $env:RAG_DOC_SOURCE
$targetPath = $env:RAG_DOC_TARGET
$confirmConversions = $false
$readOnly = $true
$addToRecentFiles = $false
$format = 16
$saveChanges = 0
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $word.AutomationSecurity = 3
    $document = $word.Documents.Open([ref]$sourcePath, [ref]$confirmConversions, [ref]$readOnly, [ref]$addToRecentFiles)
    $document.SaveAs2([ref]$targetPath, [ref]$format)
} finally {
    try {
        if ($null -ne $document) {
            try { $document.Close([ref]$saveChanges) }
            finally { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($document) }
        }
    } finally {
        if ($null -ne $word) {
            try { $word.Quit([ref]$saveChanges) }
            finally { [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) }
        }
    }
}
"""
        command = [shell, "-NoProfile", "-NonInteractive", "-Command", script]
        environment = dict(os.environ, RAG_DOC_SOURCE=str(source), RAG_DOC_TARGET=str(target))
    else:
        raise RuntimeError("Legacy DOC requires LibreOffice; install it or set LIBREOFFICE_PATH")
    try:
        subprocess.run(command, env=environment, check=True, capture_output=True, timeout=120,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Legacy DOC conversion failed; check the installed LibreOffice or Microsoft Word") from exc
    if not target.is_file():
        raise RuntimeError("The Word converter did not produce a DOCX document")
    return target
