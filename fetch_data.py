"""Download a bounded, archived slice of Paris Data's hourly traffic feed."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import subprocess
from pathlib import Path
from urllib.parse import urlencode


DATASET = "comptages-routiers-permanents"
API = f"https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/{DATASET}/exports/csv"
# Part of the northern outer boulevards around Porte d'Aubervilliers.
REGION = "2.368 48.888,2.399 48.888,2.399 48.904,2.368 48.904,2.368 48.888"
START = "2026-08-03"
PILOT_END = "2026-11-02"
TEST_HISTORY_START = "2026-11-08"
TEST_END = "2026-12-07"
FIELDS = "iu_ac,libelle,t_1h,q,k,etat_trafic,etat_barre,iu_nd_amont,iu_nd_aval,geo_point_2d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--test", action="store_true", help="Fetch the reserved later dates separately.")
    args = parser.parse_args()
    start, end = (TEST_HISTORY_START, TEST_END) if args.test else (START, PILOT_END)
    destination_path = args.out or Path("data/test.csv.gz" if args.test else "data/pilot.csv.gz")
    if destination_path.exists():
        parser.error(f"Output already exists: {destination_path}")
    query = {
        "select": FIELDS,
        "where": (
            f"within(geo_point_2d, geom'POLYGON(({REGION}))')"
            f" and t_1h >= date'{start}' and t_1h < date'{end}'"
        ),
        "order_by": "iu_ac,t_1h",
    }
    url = f"{API}?{urlencode(query)}"
    raw = subprocess.check_output(["curl", "--fail", "--silent", "--show-error", "--retry", "2", "--max-time", "100", url])
    header = next(csv.reader(io.StringIO(raw.decode("utf-8-sig")), delimiter=";"))
    if header != FIELDS.split(",") or len(raw.splitlines()) < 2:
        raise RuntimeError(f"Unexpected or empty Paris Data export: {header}")
    manifest = {
        "dataset": DATASET,
        "licence": "ODbL 1.0",
        "producer": "Ville de Paris, Direction de la Voirie et des Déplacements",
        "source_url": url,
        "start": start,
        "end_exclusive": end,
        "sha256_csv": hashlib.sha256(raw).hexdigest(),
        "rows": len(raw.splitlines()) - 1,
    }
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with destination_path.open("xb") as destination:
        destination.write(gzip.compress(raw, mtime=0))
    destination_path.with_suffix(".json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
