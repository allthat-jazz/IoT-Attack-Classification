from pathlib import Path

MLRUNS = Path(__file__).parent / "output" / "mlruns"
OLD_ROOT = "file:///kaggle/working/mlruns"
NEW_ROOT = MLRUNS.resolve().as_uri()

fixed = 0
for meta in MLRUNS.rglob("meta.yaml"):
    text = meta.read_text(encoding="utf-8")
    if OLD_ROOT in text:
        meta.write_text(text.replace(OLD_ROOT, NEW_ROOT), encoding="utf-8")
        fixed += 1

print(f"Fixed {fixed} meta.yaml files")
