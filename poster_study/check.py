"""Check the packaged result files and recompute the report headlines using only Python's standard library."""

import csv
import hashlib
import json
from pathlib import Path
import sys


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def check_hash(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def text_sha256(path):
    """Hash text with LF line endings, so a Windows checkout with core.autocrlf matches the receipt."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def source_drift(root, receipt):
    """List the source files and lockfile that differ from those recorded by the clean rebuild."""
    expected = {**receipt["source_sha256"], "requirements.lock.txt": receipt["requirements_sha256"]}
    return [name for name, digest in sorted(expected.items())
            if not (root / name).is_file() or text_sha256(root / name) != digest]


def retention(records, months):
    """Match the same January rule in each month, including when different rules fall below the floor."""
    default = {m: set() for m in months}
    poster = {m: set() for m in months}
    for row in records:
        key = (row["antecedent"], row["consequent"])
        if row["jan_default"] == "True" and row["passes_default"] == "True":
            default[row["month"]].add(key)
        if int(row["poster_rank"]) > 0 and row["passes_poster_thresholds"] == "True":
            poster[row["month"]].add(key)
    return [(len(set.intersection(*group.values())), len(group[months[0]])) for group in (default, poster)]


def check(study):
    receipt = json.loads((study / "verification.json").read_text(encoding="utf-8"))
    for folder in ("frozen", "results", "results/retrospective"):
        expected = receipt["byte_identical"][folder]
        actual = {path.name for path in (study / folder).iterdir() if path.is_file()}
        if actual != expected.keys():
            raise ValueError(f"Result files differ from the clean-rebuild receipt in {folder}")
        for name, digest in expected.items():
            check_hash(study / folder / name, digest)
    lock = json.loads((study / "frozen/lock.json").read_text(encoding="utf-8"))
    protocol = study / "protocol.json"
    check_hash(protocol, lock["protocol_sha256"])
    policy = json.loads(protocol.read_text(encoding="utf-8"))
    months = [policy["discovery"], *policy["validation"]]
    results = study / "results"
    default, poster = retention(rows(results / "all_rules.csv"), months)
    print(f"Verified packaged output hashes. Discovery: {months[0]}; validation: {', '.join(months[1:])}.")
    changed = source_drift(study.parent, receipt)
    if changed:
        print(f"Note: the clean-rebuild receipt predates changes to {', '.join(changed)}. "
              "Run python -m poster_study.verify to replay the results with the current code.")
    else:
        print("Source files and lockfile match the clean-rebuild receipt.")
    for label, (retained, total) in (("Default directions", default), ("Poster directions", poster)):
        print(f"{label} passing in every validation month: {retained}/{total}")

    routes = {m: set() for m in months}
    for row in rows(results / "retrospective/route_support.csv"):
        if row["retained"] == "True":
            routes[row["month"]].add((row["pickup_zone_id"], row["dropoff_zone_id"]))
    print(f"Retrospective local routes passing in every validation month: "
          f"{len(set.intersection(*routes.values()))}/{len(routes[months[0]])}")

    scopes = {r["scope"]: r for r in rows(results / "jfk_case.csv") if r["month"] == months[0]}
    city, local = scopes["city_month"], scopes["queens_16_19"]
    if city["support_count"] != local["support_count"]:
        raise ValueError("The city and local counts must describe the same trips")
    n = int(city["support_count"])
    city_n, local_n = int(city["transaction_count"]), int(local["transaction_count"])
    print(f"{months[0]} {lock['route']['pickup_name']} -> {lock['route']['dropoff_name']}: "
          f"city {n:,}/{city_n:,} = {n/city_n:.4%}; local {n:,}/{local_n:,} = {n/local_n:.3%}")


if __name__ == "__main__":
    try:
        check(Path(__file__).resolve().parent)
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Packaged result check failed: {exc}")
