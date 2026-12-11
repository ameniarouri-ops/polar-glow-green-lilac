import os
import zipfile
import hashlib
from pathlib import Path

root = Path(".").resolve()
destination = root / "SmartMove_Submission.zip"
temporary = root / "SmartMove_Submission.tmp.zip"

required = [
    "01_exploration.ipynb",
    "notebooks/02_complete_analysis.ipynb",
    "src/data_loader.py",
    "src/evaluate.py",
    "src/models.py",
    "src/train.py",
    "results/smartmove_test_sample.csv",
]

excluded_files = {
    "SmartMove_Submission.zip",
    "SmartMove_Submission.tmp.zip",
    "01_exploration_before_repair.bak",
    "repair_notebook.py",
    "verify_notebooks.py",
    "audit_submission.py",
}

excluded_dirs = {
    ".git",
    "venv",
    "__pycache__",
}

# Check required files before building
for name in required:
    if not (root / name).is_file():
        raise SystemExit(f"[FAIL] Missing required file: {name}")

files = []

for current, dirs, filenames in os.walk(root):
    dirs[:] = sorted(d for d in dirs if d not in excluded_dirs)

    for filename in sorted(filenames):
        path = Path(current) / filename
        relative = path.relative_to(root)
        
        if filename in excluded_files:
            continue
        if filename.endswith((".pyc", ".pyo", ".bak")):
            continue

        files.append((path, relative.as_posix()))

print("Files selected:", len(files))

try:
    with zipfile.ZipFile(
        temporary, "w", compression=zipfile.ZIP_DEFLATED,
        compresslevel=6
    ) as archive:
        for path, relative in files:
            archive.write(path, relative)

    # Verify archive
    with zipfile.ZipFile(temporary, "r") as archive:
        names = set(archive.namelist())

        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt archive entry: {bad}")

        for name in required:
            if name not in names:
                raise RuntimeError(f"Missing from ZIP: {name}")

            original = (root / name).read_bytes()
            archived = archive.read(name)

            if hashlib.sha256(original).digest() != hashlib.sha256(archived).digest():
                raise RuntimeError(f"Content mismatch: {name}")

        unwanted = [
            n for n in names
            if "__pycache__" in n
            or n.endswith((".pyc", ".pyo", ".bak"))
            or n.startswith((".git/", "venv/"))
        ]

        if unwanted:
            raise RuntimeError(f"Unwanted files found: {unwanted[:10]}")

    # Replace previous ZIP only after all checks pass
    os.replace(temporary, destination)

    print("\n========== FINAL ZIP ==========")
    print("[PASS] Archive integrity")
    print("[PASS] All 7 required files match current versions")
    print("[PASS] No backup or cache files")
    print("[PASS] Temporary files excluded")
    print("[PASS] Previous ZIP replaced safely")
    print("Location:", destination)
    print("Size:", destination.stat().st_size, "bytes")

except Exception:
    if temporary.exists():
        temporary.unlink()
    raise
