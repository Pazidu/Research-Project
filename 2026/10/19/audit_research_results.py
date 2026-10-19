
from pathlib import Path
import pandas as pd

# Change this if your UMCG dataset is stored elsewhere.
UMCG_DIR = Path("/content/drive/MyDrive/UMCG")

EXPERIMENTS = {
    "Fine-tuning / nested CV":
        UMCG_DIR / "NestedCV_CAM_FineTuneSelection",

    "CAM ablation":
        UMCG_DIR / "CAM_Ablation_Nested",

    # Change this path if your dual-branch experiment
    # saves its outputs in a different folder.
    "RGB + Sobel":
        UMCG_DIR / "DualBranch_Results",
}

if not UMCG_DIR.exists():
    raise FileNotFoundError(
        f"UMCG directory not found: {UMCG_DIR}\n"
        "Update UMCG_DIR to the correct location."
    )

for experiment, folder in EXPERIMENTS.items():
    print("\n" + "=" * 65)
    print(experiment)
    print("=" * 65)

    if not folder.exists():
        print("Output folder not found:", folder)
        continue

    # Show useful result files and model checkpoints.
    files = [
        p for p in folder.rglob("*")
        if p.is_file()
        and (
            p.suffix.lower() in {".csv", ".keras", ".h5"}
            or p.name.endswith(".json")
        )
    ]

    if not files:
        print("No result/model files found.")
        continue

    for path in sorted(files):
        print(f"{path.relative_to(folder)} ({path.stat().st_size:,} bytes)")
        print(f"  Modified: {pd.Timestamp.fromtimestamp(path.stat().st_mtime)}")

        # Preview CSV contents without changing the file.
        if path.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(path)
                print("  Rows:", len(df))
                print("  Columns:", list(df.columns))

                if "outer_fold" in df.columns:
                    print(
                        "  Folds:",
                        sorted(df["outer_fold"].dropna().unique().tolist())
                    )

                if "fine_tune_layers" in df.columns:
                    print(
                        "  Fine-tuning candidates:",
                        sorted(
                            df["fine_tune_layers"]
                            .dropna().unique().tolist()
                        )
                    )

            except Exception as exc:
                print("  Could not read CSV:", exc)

print("\nAudit finished. No model training was performed.")
