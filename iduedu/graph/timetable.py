"""Trip arrivals and departures at the stop positions of a transport pattern."""

import pandas as pd

TIMETABLE_COLUMNS = ("pattern_id", "trip_id", "stop_position", "arrival_min", "departure_min")
_TRIP_COLUMNS = ["pattern_id", "trip_id"]
_STOP_COLUMNS = [*_TRIP_COLUMNS, "stop_position"]


def normalize_timetable(table: pd.DataFrame | None) -> pd.DataFrame | None:
    """Return a sorted timetable with canonical columns, or None for an empty timetable.

    Times are minutes after midnight of the service day and may exceed 1440.
    """
    if table is None:
        return None
    return _normalize(table)


def _normalize(table: pd.DataFrame, *, drop_identical: bool = False) -> pd.DataFrame | None:
    missing = set(TIMETABLE_COLUMNS) - set(table.columns)
    if missing:
        raise ValueError(f"Timetable is missing columns: {sorted(missing)}")
    if table.empty:
        return None

    result = table.loc[:, list(TIMETABLE_COLUMNS)]
    if result.isna().to_numpy().any():
        raise ValueError("Timetable contains missing values")
    result = result.astype(
        {
            "pattern_id": "int64",
            "stop_position": "int64",
            "arrival_min": "float64",
            "departure_min": "float64",
        }
    )
    result["trip_id"] = result["trip_id"].astype(str).astype(object)
    times = result[["arrival_min", "departure_min"]]
    if times.isna().to_numpy().any():
        raise ValueError("Timetable contains missing values")
    if times.lt(0).to_numpy().any():
        raise ValueError("Timetable contains negative times")
    if result["departure_min"].lt(result["arrival_min"]).any():
        raise ValueError("Timetable departure precedes arrival")
    if drop_identical:
        result = result.drop_duplicates()
    if result.duplicated(_STOP_COLUMNS).any():
        raise ValueError("Timetable has duplicate or conflicting (pattern_id, trip_id, stop_position) keys")
    result = result.sort_values(_STOP_COLUMNS, ignore_index=True)
    previous_departure = result.groupby(_TRIP_COLUMNS, sort=False)["departure_min"].shift()
    if result["arrival_min"].lt(previous_departure).any():
        raise ValueError("Timetable times decrease along a trip")
    return result


def prune_timetable(timetable: pd.DataFrame | None, edges: pd.DataFrame) -> pd.DataFrame | None:
    """Keep the timetable rows for patterns referenced by the edges."""
    if timetable is None or timetable.empty or "pattern_id" not in edges:
        return None
    keep = timetable["pattern_id"].isin(edges["pattern_id"].dropna().unique())
    if keep.all():
        return timetable
    if not keep.any():
        return None
    return timetable.loc[keep].reset_index(drop=True)


def concat_timetables(*tables: pd.DataFrame | None) -> pd.DataFrame | None:
    """Combine timetables, deduplicating identical rows and rejecting conflicting times."""
    present = [table for table in tables if table is not None and not table.empty]
    if not present:
        return None
    return _normalize(pd.concat(present, ignore_index=True), drop_identical=True)
