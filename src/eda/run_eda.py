"""Orchestrator: run full EDA suite or individual modules."""
import argparse
import sys
from pathlib import Path

# Ensure repo root is on path so "from src.eda.xxx" works
_root = Path(__file__).resolve().parent.parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.eda.utils import load_data, ensure_dirs, DATA_PATH, DATA_PATH_ENCODED


MODULES = [
    ("01_quality", "Data quality checks"),
    ("02_target", "Target & censoring"),
    ("03_time", "Default by time"),
    ("04_geography", "Default by geography"),
    ("05_industry", "Default by industry"),
    ("06_loans", "Loan characteristics"),
    ("07_macro", "Macro/geo vs default"),
    ("08_lgd", "LGD analysis"),
    ("09_split", "Split sanity"),
]


def run_module(name: str):
    mod = __import__(f"src.eda.eda_{name}", fromlist=["run"])
    return mod.run()


def main():
    parser = argparse.ArgumentParser(description="Run EDA suite for SBA 504 loan default project")
    parser.add_argument("--module", "-m", choices=[m[0] for m in MODULES], help="Run single module")
    parser.add_argument("--list", "-l", action="store_true", help="List modules and exit")
    parser.add_argument("--report-only", action="store_true", help="Build HTML report from existing outputs only")
    parser.add_argument("--docx", action="store_true", help="Export report to editable DOCX (upload to Google Docs)")
    parser.add_argument("--no-report", action="store_true", help="Skip report build after full run")
    parser.add_argument("--no-embed-images", action="store_true", help="Use relative paths for figures (smaller file; open from eda_output/ folder)")
    args = parser.parse_args()

    if args.report_only:
        ensure_dirs()
        from src.eda.build_report import build_report
        build_report(embed_images=not args.no_embed_images)
        return

    if args.docx:
        ensure_dirs()
        from src.eda.export_report_docx import export_docx
        export_docx()
        return

    if args.list:
        for name, desc in MODULES:
            print(f"  {name}: {desc}")
        return

    ensure_dirs()
    if not DATA_PATH.exists() and not DATA_PATH_ENCODED.exists():
        print(f"Error: {DATA_PATH} or {DATA_PATH_ENCODED} not found. Run merge_covariates.py (and encode_merged.py) first.")
        sys.exit(1)

    if args.module:
        print(f"Running module: {args.module}")
        run_module(args.module)
        print("Done.")
        return

    print("Running full EDA suite...")
    for name, desc in MODULES:
        print(f"\n--- {name}: {desc} ---")
        try:
            run_module(name)
        except Exception as e:
            print(f"  ERROR: {e}")
            raise
    if not args.no_report:
        print("\n--- Building presentation report ---")
        from src.eda.build_report import build_report
        build_report(embed_images=not args.no_embed_images)
    print("\n--- EDA suite complete ---")


if __name__ == "__main__":
    main()
