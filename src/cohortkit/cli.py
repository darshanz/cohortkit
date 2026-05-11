import argparse
import csv
from pathlib import Path

from cohortkit.extractor import CohortCriteriaExtractor
from cohortkit.utils.constants import OUTPUT_COLUMNS


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract cohort criteria from NXML articles")
    parser.add_argument("--input-dir", required=True, help="Directory containing PMC*.nxml files")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--config", default=None, help="Optional YAML config path")
    args = parser.parse_args()

    extractor = CohortCriteriaExtractor(args.config)
    input_dir = Path(args.input_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results = []
    for nxml_path in sorted(input_dir.glob("*.nxml")):
        results.append(extractor.extract_from_file(nxml_path))

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(results)

    print(f"Processed {len(results)} files -> {output_path}")


if __name__ == "__main__":
    main()
