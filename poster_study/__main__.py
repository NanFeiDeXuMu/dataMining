"""Freeze January candidates once, then recount the same rules in later snapshots."""

import argparse
from contextlib import contextmanager
from decimal import Decimal
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

from urbanpulse.analytics import active_run
from urbanpulse.config import DEFAULT_RULES, data_root
from urbanpulse.download import sha256
from urbanpulse.patterns import read_weighted_baskets, rule_metrics

HERE = Path(__file__).resolve().parent
PROTOCOL = HERE / "protocol.json"
POLICY = json.loads(PROTOCOL.read_text(encoding="utf-8"))
KEYS = ["antecedent", "consequent"]
COUNTS = ["transaction_count", "antecedent_count", "consequent_count", "support_count"]
METRICS = ["support", "confidence", "reverse_confidence", "consequent_support", "lift", "kulc", "imbalance_ratio"]
DISPLAY_FIELDS = [*COUNTS, *METRICS]


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                    encoding="utf-8", newline="\n")


def write_csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n", float_format="%.12g")


def hashes(folder):
    return {p.name: sha256(p) for p in sorted(folder.iterdir()) if p.is_file()}


@contextmanager
def publish(folder):
    """Install a complete first result or verify that the existing release is identical."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as temp:
        stage = Path(temp) / "new"
        stage.mkdir()
        yield stage
        if folder.exists():
            if hashes(stage) != hashes(folder):
                raise ValueError(f"Existing results differ in {folder}. Use a new --output or --frozen location.")
        else:
            stage.rename(folder)


def passes(frame):
    support = frame.support >= POLICY["min_support"]
    spatial = support & (frame.lift >= POLICY["min_lift"])
    return support, spatial, spatial & (frame.confidence >= POLICY["default_min_confidence"])


def snapshot(root, month):
    run = active_run(root, month)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "raw" / month / "source_manifest.json").read_text(encoding="utf-8"))
    if (report["month"] != month or manifest["month"] != month or report["source"]["files"] != manifest["files"]
            or list(DEFAULT_RULES) != report["policy"]):
        raise ValueError(f"Snapshot provenance or cleaning policy mismatch for {month}")
    source = {}
    for row in manifest["files"]:
        path = root / "raw" / month / row["file"]
        digest = sha256(path)
        if digest != row["sha256"]:
            raise ValueError(f"Changed input: {path}")
        source[path.name] = {"sha256": digest, "url": row["url"], "bytes": path.stat().st_size}
    return run, source, report["clean"]["records"]


def local_route(con, cleaned):
    cfg = POLICY["jfk_stratum"]
    top = con.execute("""
        SELECT pickup_zone_id, dropoff_zone_id, min(pickup_zone), min(dropoff_zone), count(*) AS trips
        FROM read_parquet(?) WHERE pickup_borough = ? AND hour(pickup_time) BETWEEN ? AND ?
          AND pickup_zone_id <> dropoff_zone_id
        GROUP BY pickup_zone_id, dropoff_zone_id ORDER BY trips DESC, pickup_zone_id, dropoff_zone_id LIMIT 1
    """, [str(cleaned), cfg["pickup_borough"], cfg["first_hour"], cfg["last_hour"]]).fetchone()
    if top is None:
        raise ValueError(f"No trips between distinct zones from {cfg['pickup_borough']} "
                         f"at {cfg['first_hour']}:00-{cfg['last_hour']}:59 in {cleaned}")
    return top


def freeze(root, folder):
    month = POLICY["discovery"]
    run, source, n = snapshot(root, month)
    report = json.loads((run / "pattern_report.json").read_text(encoding="utf-8"))
    coverage = report["rule_coverage"]
    if (not coverage["complete_within_itemsets"] or coverage["min_support"] != POLICY["min_support"]
            or coverage["max_itemset_size"] != POLICY["max_items"]):
        raise ValueError("January snapshot is incomplete or uses different mining thresholds")
    rules = pd.read_parquet(run / "association_rules.parquet").sort_values(KEYS).reset_index(drop=True)
    if rules.duplicated(KEYS).any() or len(rules) != report["rules"] or not rules.transaction_count.eq(n).all():
        raise ValueError("Invalid January direction table")
    _, spatial_pass, rules["jan_default"] = passes(rules)
    spatial = (spatial_pass & rules.antecedent_size.eq(1) & rules.consequent_size.eq(1)
               & rules.antecedent.str.startswith(("上车行政区=", "日期=", "时段="))
               & rules.consequent.str.startswith("下车行政区="))
    rules["jan_spatial"] = spatial
    top = rules[spatial].sort_values(["lift", "support", *KEYS], ascending=[False, False, True, True]).head(POLICY["poster_top_k"])
    rules["poster_rank"] = 0
    rules.loc[top.index, "poster_rank"] = range(1, len(top) + 1)
    with duckdb.connect() as con:
        pickup, dropoff, pickup_name, dropoff_name, trips = local_route(con, run / "cleaned_trips.parquet")
    with publish(folder) as stage:
        file = stage / "january_rules.csv"
        write_csv(rules[[*KEYS, *COUNTS, "jan_default", "jan_spatial", "poster_rank"]], file)
        write_json(stage / "lock.json", {
            "protocol_sha256": sha256(PROTOCOL), "rules_sha256": sha256(file), "discovery": month,
            "input": source, "cleaning_rules": list(DEFAULT_RULES),
            "rule_count": len(rules), "default_count": int(rules.jan_default.sum()),
            "spatial_count": int(spatial.sum()), "poster_count": len(top),
            "route": {"pickup": pickup, "dropoff": dropoff, "pickup_name": pickup_name,
                      "dropoff_name": dropoff_name, "january_count": trips},
        })


def retention_row(month, cohort, subset, passing):
    """Summarize one frozen cohort; an empty cohort has no retention rate (NaN), not a crash."""
    size, retained = int(np.sum(subset)), int(np.sum(subset & passing))
    return {"month": month, "cohort": cohort, "frozen_directions": size, "retained": retained,
            "below_threshold": size - retained, "retention": retained / size if size else float("nan")}


def recount(baskets, candidates):
    """Each unique itemset is counted once against all weighted baskets, even below the mining floor."""
    weights = np.asarray([n for _, n in baskets], dtype=np.int64)
    tokens = [frozenset(items) for items, _ in baskets]
    total = int(weights.sum())
    masks, counts = {}, {}

    def count(items):
        if items not in counts:
            mask = np.ones(len(tokens), dtype=bool)
            for token in items:
                if token not in masks:
                    masks[token] = np.fromiter((token in row for row in tokens), dtype=bool, count=len(tokens))
                mask &= masks[token]
            counts[items] = int(weights[mask].sum())
        return counts[items]

    rows = []
    for left, right in candidates[KEYS].itertuples(index=False, name=None):
        a, b = frozenset(left.split("；")), frozenset(right.split("；"))
        metrics = rule_metrics(total, count(a), count(b), count(a | b))
        rows.append({key: metrics[key] for key in DISPLAY_FIELDS})
    return pd.DataFrame(rows)


def route_counts(con, cleaned, route):
    """Count the same timed OD trips against all city trips and all trips in the Queens time window."""
    cfg = POLICY["jfk_stratum"]
    table = con.execute("""
        WITH trips AS (
          SELECT pickup_borough = ? AND hour(pickup_time) BETWEEN ? AND ? AS in_stratum,
                 pickup_zone_id = ? AND hour(pickup_time) BETWEEN ? AND ? AS a, dropoff_zone_id = ? AS b
          FROM read_parquet(?)
        ), totals AS (
          SELECT count(*) AS n, count(*) FILTER (WHERE a) AS na, count(*) FILTER (WHERE b) AS nb,
                 count(*) FILTER (WHERE a AND b) AS nab,
                 count(*) FILTER (WHERE in_stratum) AS local_n,
                 count(*) FILTER (WHERE in_stratum AND a) AS local_a,
                 count(*) FILTER (WHERE in_stratum AND b) AS local_b,
                 count(*) FILTER (WHERE in_stratum AND a AND b) AS local_ab FROM trips
        ) SELECT * FROM totals
    """, [cfg["pickup_borough"], cfg["first_hour"], cfg["last_hour"], route["pickup"],
          cfg["first_hour"], cfg["last_hour"], route["dropoff"], str(cleaned)]).fetchone()
    rows = []
    for scope, counts in (("city_month", table[:4]), ("queens_16_19", table[4:])):
        metrics = rule_metrics(*counts)
        rows.append({"scope": scope, "pickup_zone_id": route["pickup"], "dropoff_zone_id": route["dropoff"],
                     **{k: metrics[k] for k in DISPLAY_FIELDS}})
    if rows[0]["support_count"] != rows[1]["support_count"]:
        raise ValueError("Route and stratum must describe the same timed trips")
    return rows


def compare_routes(con, cleaned_files):
    cfg = POLICY["jfk_stratum"]
    return con.execute((HERE / "route_comparison.sql").read_text(encoding="utf-8"), {
        "files": [str(path) for path in cleaned_files], "borough": cfg["pickup_borough"],
        "first_hour": cfg["first_hour"], "last_hour": cfg["last_hour"],
        "discovery": POLICY["discovery"], "floor": Decimal(str(POLICY["min_support"])),
    }).df()


def validate(root, frozen, output):
    lock = json.loads((frozen / "lock.json").read_text(encoding="utf-8"))
    path = frozen / "january_rules.csv"
    if sha256(PROTOCOL) != lock["protocol_sha256"] or sha256(path) != lock["rules_sha256"]:
        raise ValueError("Frozen candidates or protocol changed")
    rules = pd.read_csv(path)
    cohorts = {"all_january_directions": np.ones(len(rules), dtype=bool), "january_default": rules.jan_default,
               "january_spatial": rules.jan_spatial, "poster_four": rules.poster_rank.gt(0)}
    all_frames, summaries, routes, sources = [], [], [], {}
    cleaned_files = []
    for month in [POLICY["discovery"], *POLICY["validation"]]:
        run, sources[month], n = snapshot(root, month)
        cleaned = run / "cleaned_trips.parquet"
        cleaned_files.append(cleaned)
        with duckdb.connect() as con:
            con.execute("SET threads = 4")
            baskets = read_weighted_baskets(con, run / "trip_transactions.parquet")
            routed = route_counts(con, cleaned, lock["route"])
        measured = recount(baskets, rules)
        if not measured.transaction_count.eq(n).all() or routed[0]["transaction_count"] != n:
            raise ValueError(f"Trip/transaction denominator mismatch for {month}")
        if month == POLICY["discovery"]:
            if (sources[month] != lock["input"] or not measured[COUNTS].equals(rules[COUNTS])
                    or routed[0]["support_count"] != lock["route"]["january_count"]):
                raise ValueError("January recount does not match discovery")
        support, spatial, default = passes(measured)
        frame = pd.concat([rules[[*KEYS, "jan_default", "jan_spatial", "poster_rank"]], measured], axis=1)
        frame.insert(0, "month", month)
        frame["passes_support"] = support
        frame["passes_poster_thresholds"] = spatial
        frame["passes_default"] = default
        all_frames.append(frame)
        for name, passing in zip(cohorts, [support, default, spatial, spatial], strict=True):
            summaries.append(retention_row(month, name, cohorts[name], passing))
        routes.extend({"month": month, **row} for row in routed)
    complete = pd.concat(all_frames, ignore_index=True)
    poster = complete[complete.poster_rank.gt(0)].sort_values(["month", "poster_rank"])
    with duckdb.connect() as con:
        con.execute("SET threads = 4")
        comparison = compare_routes(con, cleaned_files)
    with publish(output) as stage:
        write_csv(complete, stage / "all_rules.csv")
        write_csv(poster, stage / "poster_rules.csv")
        write_csv(pd.DataFrame(summaries), stage / "retention.csv")
        write_csv(pd.DataFrame(routes), stage / "jfk_case.csv")
        write_json(stage / "manifest.json", {"protocol": POLICY, "lock_sha256": sha256(frozen / "lock.json"),
                                             "sources": sources, "output_sha256": hashes(stage)})
    # An independent addendum to the original locked study, including existing releases.
    with publish(output / "retrospective") as stage:
        write_csv(comparison, stage / "route_support.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["freeze", "validate"])
    p.add_argument("--data-dir", type=Path, default=data_root())
    p.add_argument("--frozen", type=Path, default=HERE / "frozen")
    p.add_argument("--output", type=Path, default=HERE / "results")
    args = p.parse_args()
    if args.command == "freeze":
        freeze(args.data_dir, args.frozen)
        print("Verified January lock:", args.frozen)
    else:
        validate(args.data_dir, args.frozen, args.output)
        print("Verified monthly results:", args.output)


if __name__ == "__main__":
    main()
