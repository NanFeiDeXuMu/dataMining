import hashlib
import math

import duckdb
import pandas as pd
import pytest

from poster_study.__main__ import (compare_routes, local_route, passes, publish, recount, retention_row,
                                   route_counts)
from poster_study.check import retention, source_drift, text_sha256
from poster_study.verify import qualifies
from urbanpulse.patterns import BASKET_COLUMNS, read_weighted_baskets


@pytest.mark.parametrize("include_fields", [True, False])
def test_weighted_baskets_match_trip_lists_in_both_schemas(tmp_path, include_fields):
    items = [[f"{column}:a" for column in BASKET_COLUMNS] for _ in range(3)]
    items[2][-1] = "passengers:b"
    frame = pd.DataFrame(items, columns=BASKET_COLUMNS) if include_fields else pd.DataFrame()
    frame["items"] = items
    path = tmp_path / "transactions.parquet"
    frame.to_parquet(path, index=False)
    with duckdb.connect() as con:
        baskets = read_weighted_baskets(con, path)
    assert {tuple(k): n for k, n in baskets} == {tuple(items[0]): 2, tuple(items[2]): 1}


def test_packaged_summary_counts_the_same_directions_across_months():
    rows = []
    for month, flags in [("01", (True, True)), ("02", (True, False)), ("03", (False, True))]:
        for (a, b), keep in zip([("a", "b"), ("b", "a")], flags):
            rows.append({"month": month, "antecedent": a, "consequent": b, "jan_default": "True",
                         "passes_default": str(keep), "poster_rank": "1" if a == "a" else "0",
                         "passes_poster_thresholds": "True"})
    assert retention(rows, ["01", "02", "03"]) == [(0, 2), (1, 1)]


def test_frozen_rules_keep_zero_and_below_threshold_rows():
    baskets = [(["A", "B", "C"], 1), (["A", "C"], 2), (["D"], 197)]
    rules = pd.DataFrame({"antecedent": ["A；C", "B", "A", "MISSING"], "consequent": ["B", "A；C", "D", "B"]})
    out = recount(baskets, rules)
    assert out.transaction_count.tolist() == [200] * 4
    assert out.antecedent_count.tolist() == [3, 1, 3, 0]
    assert out.consequent_count.tolist() == [1, 3, 197, 1]
    assert out.support_count.tolist() == [1, 1, 0, 0]
    assert pd.isna(out.confidence.iloc[3])
    assert not passes(out)[0].any()


def test_poster_threshold_includes_boundary_and_does_not_require_default_confidence():
    frame = pd.DataFrame({"support": [.01, .0101, .0099], "confidence": [.05, .35, .65], "lift": [1.05]*3})
    assert [result.tolist() for result in passes(frame)] == [[True, True, False], [True, True, False], [False, True, False]]


def test_failed_or_changed_release_preserves_completed_files(tmp_path):
    folder = tmp_path / "result"
    with pytest.raises(RuntimeError):
        with publish(folder) as stage:
            (stage / "numbers").write_text("partial")
            raise RuntimeError()
    assert not folder.exists()
    with publish(folder) as stage:
        (stage / "numbers").write_text("finished")
    with pytest.raises(ValueError):
        with publish(folder) as stage:
            (stage / "numbers").write_text("different")
    assert (folder / "numbers").read_text() == "finished"


def test_route_comparison_with_fixed_candidates_and_changing_denominators(tmp_path):
    def month_file(month, groups):
        records = []
        for n, origin, destination, borough, time in groups:
            records.extend([(origin, destination, borough, time)] * n)
        frame = pd.DataFrame(records, columns=["pickup_zone_id", "dropoff_zone_id", "pickup_borough", "time"])
        frame["pickup_zone"] = frame.pickup_zone_id.astype(str)
        frame["dropoff_zone"] = frame.dropoff_zone_id.astype(str)
        frame["pickup_time"] = pd.to_datetime(month + "-01 " + frame.pop("time"))
        path = tmp_path / f"{month}.parquet"
        frame.to_parquet(path, index=False)
        return path

    jan = month_file("2025-01", [
        (1, 132, 230, "Queens", "19:59:59"), (1, 132, 161, "Queens", "16:00:00"),
        (2, 3, 4, "Queens", "17:00:00"), (96, 3, 3, "Queens", "17:00:00"),
        (99, 132, 230, "Queens", "20:00:00"), (1, 132, 230, "Queens", "15:59:59"),
    ])
    feb = month_file("2025-02", [
        (2, 132, 230, "Queens", "18:00:00"), (4, 6, 7, "Queens", "17:00:00"),
        (294, 3, 3, "Queens", "17:00:00"), (99, 9, 9, "Manhattan", "18:00:00"),
    ])
    mar = month_file("2025-03", [(5, 9, 9, "Manhattan", "18:00:00")])
    with duckdb.connect() as con:
        cohort = compare_routes(con, [jan, feb, mar])
        jfk = pd.DataFrame(route_counts(con, jan, {"pickup": 132, "dropoff": 230})).set_index("scope")
    # Exact equality qualifies locally (1/100) and disqualifies citywide (2/200).
    assert list(zip(cohort.dropoff_zone_id, cohort.month)) == [
        (d, m) for d in [161, 230] for m in ["2025-01", "2025-02", "2025-03"]
    ]
    route = cohort[cohort.dropoff_zone_id.eq(230)].set_index("month")
    for scope, n_col, share_col in [("city_month", "city_trips", "city_support"),
                                     ("queens_16_19", "stratum_trips", "stratum_support")]:
        assert route.loc["2025-01", "matched_trips"] == jfk.loc[scope, "support_count"] == 1
        assert route.loc["2025-01", n_col] == jfk.loc[scope, "transaction_count"]
        assert route.loc["2025-01", share_col] == jfk.loc[scope, "support"]
    assert route.matched_trips.tolist() == [1, 2, 0]
    assert route.stratum_trips.tolist() == [100, 300, 0]
    assert route.city_trips.tolist() == [200, 399, 5]
    assert route.retained.tolist() == [True, False, False]
    assert pd.isna(route.loc["2025-03", "stratum_support"])
    vanished = cohort[cohort.dropoff_zone_id.eq(161) & cohort.month.eq("2025-02")].iloc[0]
    assert vanished.matched_trips == vanished.stratum_support == 0


def test_empty_cohort_reports_no_rate_instead_of_crashing():
    empty = retention_row("2025-02", "poster_four", pd.Series([False, False]), pd.Series([True, False]))
    assert (empty["frozen_directions"], empty["retained"], empty["below_threshold"]) == (0, 0, 0)
    assert math.isnan(empty["retention"])
    full = retention_row("2025-02", "all", pd.Series([True, True]), pd.Series([True, False]))
    assert (full["retained"], full["retention"]) == (1, 0.5)


def test_freeze_route_rejects_an_empty_stratum(tmp_path):
    path = tmp_path / "cleaned.parquet"
    pd.DataFrame({"pickup_zone_id": [161], "dropoff_zone_id": [230], "pickup_zone": ["Midtown"],
                  "dropoff_zone": ["Times Sq"], "pickup_borough": ["Manhattan"],
                  "pickup_time": pd.to_datetime(["2025-01-02 17:00"])}).to_parquet(path, index=False)
    with duckdb.connect() as con, pytest.raises(ValueError, match="No trips between distinct zones"):
        local_route(con, path)


def test_raw_route_floor_is_exact_and_needs_a_stratum():
    assert qualifies(1, 100, 200)          # exactly 1% locally
    assert not qualifies(2, 100, 200)      # exactly 1% city-wide is not "below"
    assert not qualifies(1, 101, 200)
    assert not qualifies(0, 0, 5)


def test_source_drift_ignores_line_endings_and_lists_changed_files(tmp_path):
    lf = hashlib.sha256(b"x = 1\n").hexdigest()
    (tmp_path / "a.py").write_bytes(b"x = 1\r\n")
    (tmp_path / "requirements.lock.txt").write_bytes(b"x = 1\n")
    receipt = {"source_sha256": {"a.py": lf, "gone.py": lf}, "requirements_sha256": lf}
    assert text_sha256(tmp_path / "a.py") == lf
    assert source_drift(tmp_path, receipt) == ["gone.py"]
    (tmp_path / "a.py").write_bytes(b"x = 2\n")
    assert source_drift(tmp_path, receipt) == ["a.py", "gone.py"]
