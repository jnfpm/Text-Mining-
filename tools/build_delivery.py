from pathlib import Path
import json
import zipfile


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "delivery" / "Group_12.zip"
FILES = [
    "README.md",
    "requirements.txt",
    "data/genius_cache.csv",
    "notebooks/1_EDA.ipynb",
    "notebooks/2_preprocessing.ipynb",
    "notebooks/3_sentiment_analysis.ipynb",
    "notebooks/4_classifier.ipynb",
    "notebooks/5_appendix.ipynb",
    "tools/__init__.py",
    "tools/preprocessing.py",
    "tools/utils.py",
    "tools/text_quality.py",
    "tools/lyric_cleaning.py",
    "tools/sentiment_analysis.py",
    "tools/clustering.py",
    "tools/metadata_corrections.csv",
]
RESULT_FILES = [
    "README.md",
    "model_evolution.md",
    "simplify_stack.csv",
    "tree_grid.csv",
    "tree_grid_confirm.csv",
    "overnight_folds.csv",
    "overnight_comparison.csv",
    "validation_report.csv",
    "validation_predictions.csv",
    "submission.csv",
    "architecture.png",
]


def delivery_files():
    paths = []
    for name in FILES:
        paths.append(ROOT / name)
    for name in RESULT_FILES:
        paths.append(ROOT / "data" / "final_classifier" / name)
    for path in (ROOT / "resources").rglob("*"):
        if path.is_file():
            paths.append(path)
    return paths


def check_notebook(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        active = []
        for line in cell["source"]:
            if line.strip() and not line.lstrip().startswith("#"):
                active.append(line)
        if active and cell["execution_count"] is None:
            raise ValueError(f"Unexecuted code in {path.name}")
        for output in cell["outputs"]:
            if output["output_type"] == "error":
                raise ValueError(f"Notebook error in {path.name}")


def main():
    paths = delivery_files()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix == ".ipynb":
            check_notebook(path)
    OUTPUT.parent.mkdir(exist_ok=True)
    temporary = OUTPUT.with_suffix(".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            name = Path("Group_12") / path.relative_to(ROOT)
            archive.write(path, name.as_posix())
    if temporary.stat().st_size >= 50_000_000:
        raise ValueError("Delivery exceeds 50 MB")
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
        print(f"Verified {len(archive.namelist())} delivery files.")
    temporary.replace(OUTPUT)
    print(f"Created {OUTPUT} ({OUTPUT.stat().st_size / 1_000_000:.2f} MB)")


if __name__ == "__main__":
    main()
