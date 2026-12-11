"""Copy build/Report.pdf into Group_24_Project/ and write Group_24_Project.zip next to it.

Usage (from submission/): python build/package.py
The zip holds Report.pdf, README.md and Code/ at its root; caches are left out.
"""

import shutil
import zipfile
from pathlib import Path

SUB = Path(__file__).resolve().parents[1]
STAGE = SUB / "Group_24_Project"
ZIP = SUB / "Group_24_Project.zip"
SKIP_DIRS = {"__pycache__", ".pytest_cache", "tmp", ".venv", "data"}

shutil.copy2(SUB / "build" / "Report.pdf", STAGE / "Report.pdf")
files = sorted(p for p in STAGE.rglob("*")
               if p.is_file() and not SKIP_DIRS.intersection(p.relative_to(STAGE).parts))
with zipfile.ZipFile(ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for path in files:
        z.write(path, path.relative_to(STAGE).as_posix())
print(f"{ZIP.name}: {len(files)} files, {ZIP.stat().st_size / 1024**2:.1f} MiB")
