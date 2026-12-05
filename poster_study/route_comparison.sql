-- Retrospective comparison: discover routes in January, recount those exact zone pairs in every month.
WITH trips AS (
    SELECT strftime(pickup_time, '%Y-%m') AS month,
           pickup_zone_id, dropoff_zone_id, pickup_zone, dropoff_zone,
           pickup_borough = $borough AND hour(pickup_time) BETWEEN $first_hour AND $last_hour AS in_stratum
    FROM read_parquet($files)
), totals AS (
    -- Same-zone trips count toward both eligible denominators.
    SELECT month, count(*) AS city_trips, count(*) FILTER (WHERE in_stratum) AS stratum_trips
    FROM trips GROUP BY month
), route_counts AS (
    SELECT month, pickup_zone_id, dropoff_zone_id,
           min(pickup_zone) AS pickup_zone, min(dropoff_zone) AS dropoff_zone, count(*) AS matched_trips
    FROM trips WHERE in_stratum AND pickup_zone_id <> dropoff_zone_id
    GROUP BY month, pickup_zone_id, dropoff_zone_id
), candidates AS (
    SELECT pickup_zone_id, dropoff_zone_id, pickup_zone, dropoff_zone
    FROM route_counts JOIN totals USING (month)
    WHERE month = $discovery AND matched_trips >= stratum_trips * $floor
                            AND matched_trips < city_trips * $floor
), monthly AS (
    SELECT t.month, c.*, coalesce(r.matched_trips, 0) AS matched_trips, t.city_trips, t.stratum_trips
    FROM candidates c CROSS JOIN totals t
    LEFT JOIN route_counts r ON r.month = t.month AND r.pickup_zone_id = c.pickup_zone_id
                                                  AND r.dropoff_zone_id = c.dropoff_zone_id
)
SELECT *, matched_trips / city_trips AS city_support,
          matched_trips / nullif(stratum_trips, 0) AS stratum_support,
          stratum_trips > 0 AND matched_trips >= stratum_trips * $floor
                             AND matched_trips < city_trips * $floor AS retained
FROM monthly ORDER BY pickup_zone_id, dropoff_zone_id, month;
