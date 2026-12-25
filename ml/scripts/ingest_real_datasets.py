"""CLI script to ingest real-world public phishing + Tranco benign URLs for grouped training.

Usage:
  python scripts/ingest_real_datasets.py --max-per-class 3000
  python scripts/ingest_real_datasets.py --phishing-file local_phish.txt --benign-csv local_tranco.csv
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import yaml

from linkshield_ml.datasets.loader import save_dataset
from linkshield_ml.datasets.real_ingest import (
    build_real_dataset_dataframe,
    expand_benign_domains,
    parse_openphish_feed,
    parse_tranco_csv,
    parse_urlhaus_feed,
)
from linkshield_ml.datasets.validation import validate_dataset


def _download_bytes(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "LinkShield-Dataset-Ingest/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest real-world phishing and benign URL datasets.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Maximum URLs per class.")
    parser.add_argument("--phishing-file", type=Path, default=None, help="Optional local newline URL feed.")
    parser.add_argument("--benign-csv", type=Path, default=None, help="Optional local Tranco rank,domain CSV.")
    args = parser.parse_args()

    ml_root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((ml_root / "configs" / "real_dataset.yaml").read_text(encoding="utf-8"))
    max_per_class = int(args.max_per_class or cfg["max_per_class"])
    seed = int(cfg["seed"])
    urls_per_domain = int(cfg.get("benign_urls_per_domain", 3))

    phish_pairs: list[tuple[str, str]] = []
    if args.phishing_file:
        text = args.phishing_file.read_text(encoding="utf-8", errors="replace")
        phish_pairs.extend((u, "local_phishing") for u in parse_openphish_feed(text))
    else:
        for name, key, parser_fn in (
            ("openphish", "openphish_url", parse_openphish_feed),
            ("urlhaus", "urlhaus_url", parse_urlhaus_feed),
        ):
            try:
                raw = _download_bytes(cfg["feeds"][key]).decode("utf-8", errors="replace")
                parsed_urls = parser_fn(raw)
                phish_pairs.extend((u, name) for u in parsed_urls)
                print(f"Fetched {len(parsed_urls)} URLs from {name}")
            except Exception as exc:
                print(f"Warning: failed to fetch {name} ({exc})")

    if not phish_pairs:
        raise RuntimeError("No phishing URLs collected. Check network access or pass --phishing-file.")

    if args.benign_csv:
        tranco_text = args.benign_csv.read_text(encoding="utf-8", errors="replace")
    else:
        zip_bytes = _download_bytes(cfg["feeds"]["tranco_zip_url"])
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            csv_name = zf.namelist()[0]
            tranco_text = zf.read(csv_name).decode("utf-8", errors="replace")

    max_domains = max(500, (max_per_class // max(1, urls_per_domain)) + 500)
    domains = parse_tranco_csv(tranco_text, max_domains=max_domains)
    benign_urls = expand_benign_domains(domains, urls_per_domain=urls_per_domain, seed=seed)
    benign_pairs = [(u, "tranco") for u in benign_urls]

    df = build_real_dataset_dataframe(
        phish_pairs,
        benign_pairs,
        max_per_class=max_per_class,
        seed=seed,
    )
    out_path = save_dataset(df, ml_root / cfg["output_path"])
    report = validate_dataset(df)
    report["output_path"] = str(out_path)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
