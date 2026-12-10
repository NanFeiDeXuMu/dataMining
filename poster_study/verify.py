"""DSA-style clean replay from the three raw TLC inputs; independently recount headline claims."""

import argparse
from fractions import Fraction
import json
from math import isclose
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from urbanpulse.config import data_root, month_bounds
from .__main__ import HERE, POLICY, hashes, write_json
from .check import text_sha256

ROOT = HERE.parent
RECEIPT = HERE / "verification.json"
STRATUM = POLICY["jfk_stratum"]
# Exact decimal floor, so a share of exactly 1% compares without float rounding.
FLOOR = Fraction(str(POLICY["min_support"]))
# Independent SQL translations of the four directions and the route printed on the poster.
POSTER = {
    ("上车行政区=Brooklyn", "下车行政区=Brooklyn"): ("pu = 'Brooklyn'", "dest = 'Brooklyn'"),
    ("上车行政区=Queens", "下车行政区=Queens"): ("pu = 'Queens'", "dest = 'Queens'"),
    ("上车行政区=Queens", "下车行政区=Brooklyn"): ("pu = 'Queens'", "dest = 'Brooklyn'"),
    ("时段=夜间(20-23)", "下车行政区=Brooklyn"): ("h >= 20", "dest = 'Brooklyn'"),
}
POSTER_ROUTE = (132, 230)


def qualifies(n, stratum_n, city_n):
    """Local support reaches the floor while city-wide support stays below it."""
    return stratum_n > 0 and stratum_n * FLOOR <= n < city_n * FLOOR


def raw_route_checks(con, frame, january_pairs):
    """Select/check local OD pairs directly from raw trips, independently of the Parquet query."""
    city_n, stratum_n = con.execute("SELECT count(*), count(*) FILTER (WHERE in_stratum) FROM trips").fetchone()
    grouped = con.execute("SELECT p, d, count(*) FROM trips WHERE in_stratum AND p<>d GROUP BY p, d").fetchall()
    counts = {(p, d): n for p, d, n in grouped}
    if january_pairs is None:
        january_pairs = {pair for pair, n in counts.items() if qualifies(n, stratum_n, city_n)}
    if len(frame) != len(january_pairs) or set(zip(frame.pickup_zone_id, frame.dropoff_zone_id)) != january_pairs:
        raise ValueError("Retrospective table must contain exactly the January qualifying OD pairs each month")
    for row in frame.itertuples():
        n = counts.get((row.pickup_zone_id, row.dropoff_zone_id), 0)
        if (row.matched_trips, row.city_trips, row.stratum_trips) != (n, city_n, stratum_n):
            raise ValueError(f"Raw OD counts disagree for {row}")
        stratum_ok = isclose(row.stratum_support, n / stratum_n) if stratum_n else pd.isna(row.stratum_support)
        if (not isclose(row.city_support, n / city_n) or not stratum_ok
                or row.retained != qualifies(n, stratum_n, city_n)):
            raise ValueError(f"Raw OD support or floor status disagrees for {row}")
    return january_pairs


def raw_checks(raw, results, lock):
    """Run separate SQL directly against TLC fields, without reading UrbanPulse snapshots."""
    poster = pd.read_csv(results / "poster_rules.csv")
    jfk = pd.read_csv(results / "jfk_case.csv")
    comparison = pd.read_csv(results / "retrospective" / "route_support.csv")
    route = (int(lock["route"]["pickup"]), int(lock["route"]["dropoff"]))
    if route != POSTER_ROUTE:
        raise ValueError("January route does not identify JFK to Times Sq/Theatre District")
    january_pairs = None
    verdicts = {}
    for month in [POLICY["discovery"], *POLICY["validation"]]:
        folder = raw / month
        start, end = month_bounds(month)
        with duckdb.connect() as con:
            con.execute("SET threads = 3")
            con.execute("""
                CREATE TABLE zones AS SELECT LocationID, Borough FROM read_csv_auto(?)
                WHERE LocationID BETWEEN 1 AND 263 AND Zone NOT IN ('Unknown','N/A')
            """, [str(folder / "taxi_zone_lookup.csv")])
            con.execute("""
                CREATE TABLE trips AS SELECT z.Borough pu, d.Borough dest, hour(tpep_pickup_datetime) h,
                   PULocationID p, DOLocationID d,
                   hour(tpep_pickup_datetime) BETWEEN $first AND $last AS in_hours,
                   z.Borough = $borough AND hour(tpep_pickup_datetime) BETWEEN $first AND $last AS in_stratum
                FROM read_parquet($file) t
                JOIN zones z ON z.LocationID = t.PULocationID JOIN zones d ON d.LocationID = t.DOLocationID
                WHERE tpep_pickup_datetime >= $start AND tpep_pickup_datetime < $end
                  AND tpep_dropoff_datetime > tpep_pickup_datetime AND isfinite(trip_distance)
                  AND trip_distance >= 0 AND isfinite(total_amount) AND isfinite(fare_amount)
            """, {"first": STRATUM["first_hour"], "last": STRATUM["last_hour"], "borough": STRATUM["pickup_borough"],
                  "file": str(folder / f"yellow_tripdata_{month}.parquet"), "start": start, "end": end})
            checks = []
            highlight = poster[poster.month.eq(month)]
            if set(zip(highlight.antecedent, highlight.consequent)) != set(POSTER) or len(highlight) != 4:
                raise ValueError("Selected discovery rules disagree with the four printed on the poster")
            for row in highlight.itertuples():
                a, b = POSTER[row.antecedent, row.consequent]
                checks.append((row, "true", a, b))
            case = jfk[jfk.month.eq(month)]
            if set(case.scope) != {"city_month", "queens_16_19"} or len(case) != 2:
                raise ValueError("Both scopes are required")
            for row in case.itertuples():
                if (row.pickup_zone_id, row.dropoff_zone_id) != route:
                    raise ValueError("Packaged JFK rows do not use the frozen January route")
                scope = "in_stratum" if row.scope == "queens_16_19" else "true"
                checks.append((row, scope, f"p={route[0]} AND in_hours", f"d={route[1]}"))
            for row, scope, a, b in checks:
                counts = con.execute(f"""
                    SELECT count(*), count_if({a}), count_if({b}), count_if(({a}) AND ({b}))
                    FROM trips WHERE {scope}
                """).fetchone()
                expected = (row.transaction_count, row.antecedent_count, row.consequent_count, row.support_count)
                if counts != expected:
                    raise ValueError(f"Raw recount mismatch in {month}: {counts} vs {expected}")
            verdicts[month] = len(checks)
            january_pairs = raw_route_checks(con, comparison[comparison.month.eq(month)], january_pairs)
    if len(comparison) != len(january_pairs) * len(verdicts):
        raise ValueError("Unexpected month in retrospective results")
    return verdicts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipt", type=Path, default=ROOT / "tmp" / "poster_study_verification.json",
                   help=f"Where to write the rebuild receipt. Pass {RECEIPT.relative_to(ROOT).as_posix()} "
                        "to refresh the packaged receipt.")
    args = p.parse_args()
    # Only raw inputs and source code enter this newly-created working directory.
    scratch = ROOT / "tmp"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="poster-replay-", dir=scratch.resolve()) as temp:
        copy = Path(temp)
        shutil.copytree(ROOT / "urbanpulse", copy / "urbanpulse", ignore=shutil.ignore_patterns("__pycache__"))
        (copy / "poster_study").mkdir()
        for name in ("__init__.py", "__main__.py", "protocol.json", "route_comparison.sql"):
            shutil.copy2(HERE / name, copy / "poster_study" / name)
        months = [POLICY["discovery"], *POLICY["validation"]]
        for month in months:
            shutil.copytree(data_root() / "raw" / month, copy / "data" / "raw" / month)
        (copy / "sitecustomize.py").write_text(
            "import socket\ndef blocked(*args, **kwargs):\n    raise RuntimeError('offline replay')\n"
            "socket.socket.connect = socket.socket.connect_ex = blocked\n"
            "socket.create_connection = socket.getaddrinfo = blocked\n", encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=str(copy), PYTHONUTF8="1", URBANPULSE_DATA_DIR=str(copy / "data"),
                   OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")
        def run(*args):
            subprocess.run([sys.executable, *args], cwd=copy, env=env, check=True)

        run("-c", "import socket,sitecustomize; assert socket.getaddrinfo is sitecustomize.blocked")
        for month in months:
            run("-m", "urbanpulse", "build", "--month", month)
            if month == POLICY["discovery"]:
                run("-m", "poster_study", "freeze")
        run("-m", "poster_study", "validate")
        evidence = {}
        for name in ("frozen", "results", "results/retrospective"):
            actual = hashes(copy / "poster_study" / name)
            if actual != hashes(HERE / name):
                raise ValueError(f"Clean-copy mismatch in {name}")
            evidence[name] = actual
        lock = json.loads((copy / "poster_study" / "frozen" / "lock.json").read_text(encoding="utf-8"))
        counts = raw_checks(copy / "data" / "raw", copy / "poster_study" / "results", lock)
        route_rows = pd.read_csv(copy / "poster_study/results/retrospective/route_support.csv")
    # Text hashes use LF line endings, so Windows checkouts with core.autocrlf record the same receipt.
    receipt = {
        "started_with": "raw TLC inputs, source code and fixed protocol; no frozen rules, processed data or results",
        "python_socket_networking_blocked_in_rebuild": True, "raw_recount_cases_per_month": counts,
        "raw_checks": "Each case checked N, nA, nB, nAB; four poster directions and two JFK denominators.",
        "retrospective_raw_route_months_checked": len(route_rows),
        "byte_identical": evidence, "python": sys.version.split()[0],
        "requirements_sha256": text_sha256(ROOT / "requirements.lock.txt"),
        "source_sha256": {p.relative_to(ROOT).as_posix(): text_sha256(p)
                          for p in [*sorted((ROOT / "urbanpulse").glob("*.py")), *sorted(HERE.glob("*.py")),
                                    HERE / "route_comparison.sql"]},
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.receipt, receipt)
    print(f"PASS: raw-only offline rebuild, identical discovery lock and outputs, {sum(counts.values())} headline "
          f"recounts and {len(route_rows)} retrospective route-month recounts.")
    print(f"Receipt written to {args.receipt}")
    if args.receipt.resolve() != RECEIPT.resolve():
        packaged = json.loads(RECEIPT.read_text(encoding="utf-8"))
        same = packaged == json.loads(args.receipt.read_text(encoding="utf-8"))
        print("It matches the packaged receipt." if same else
              f"It differs from the packaged receipt; rerun with --receipt {RECEIPT.relative_to(ROOT).as_posix()} "
              "to replace it.")


if __name__ == "__main__":
    main()
