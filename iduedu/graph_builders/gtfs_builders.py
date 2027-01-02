import hashlib
from datetime import date, datetime, time
from math import sqrt
from pathlib import Path
from typing import Any, Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from shapely import LineString
from shapely.ops import substring

from iduedu import config
from iduedu.graph.routes import empty_routes, normalize_routes, route_keys_of
from iduedu.graph.transformers import estimate_crs_for_bounds
from iduedu.graph.urban_graph import UrbanGraph
from iduedu.gtfs.merge import merge_gtfs_feeds
from iduedu.gtfs.reader import GTFSFeed, read_gtfs_feed
from iduedu.gtfs.service_days import day_types as _day_types
from iduedu.gtfs.service_days import default_period as _default_period
from iduedu.gtfs.validation import GTFSValidationError, validate_gtfs_feed

logger = config.logger

DEFAULT_WALK_SPEED_M_PER_MIN = 5 * 1000 / 60
GTFS_ROUTE_TYPES = {
    0: "tram",
    1: "subway",
    2: "train",
    3: "bus",
    4: "ferry",
    5: "cable_tram",
    6: "aerial_lift",
    7: "funicular",
    11: "trolleybus",
    12: "monorail",
}

# Hierarchical codes come from Google's Extended Route Types, which the GTFS reference itself
# does not cover -- it documents 0-12 only. Ranges missing from that table (300, 500, 600, 1600
# and 1700 "Miscellaneous") are deliberately left unmapped: a feed using them gets an honest
# ``public_transport`` rather than a guess based on neighbouring codes.
GTFS_EXTENDED_ROUTE_TYPES: tuple[tuple[int, int, str], ...] = (
    (100, 117, "train"),
    (200, 209, "coach"),  # intercity/long-distance, kept apart from city buses
    (400, 404, "subway"),
    (405, 405, "monorail"),
    (406, 499, "subway"),
    (700, 716, "bus"),
    (800, 899, "trolleybus"),
    (900, 906, "tram"),
    (1000, 1000, "ferry"),
    (1200, 1200, "ferry"),
    (1300, 1300, "aerial_lift"),
    (1400, 1400, "funicular"),
    (1500, 1500, "taxi"),
)


def _stop_text(row, column: str) -> str | None:
    """A ``stops.txt`` value as text, or None when the column is missing or the value empty."""
    value = row.get(column)
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    text = str(value).strip()
    return text or None


def _parse_service_date(value: date | datetime | str | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    for fmt in ("%Y-%m-%d", "%Y%m%d"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"service_date must be YYYY-MM-DD or YYYYMMDD, got {value!r}")


def _parse_time_bound(value: time | str | int | float | None, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, time):
        return float(value.hour * 3600 + value.minute * 60 + value.second)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value < 0:
            raise ValueError(f"{name} must be non-negative")
        return float(value)
    parts = str(value).strip().split(":")
    if len(parts) not in {2, 3}:
        raise ValueError(f"{name} must use HH:MM or HH:MM:SS, got {value!r}")
    try:
        hours, minutes = int(parts[0]), int(parts[1])
        seconds = int(parts[2]) if len(parts) == 3 else 0
    except ValueError as exc:
        raise ValueError(f"{name} must use HH:MM or HH:MM:SS, got {value!r}") from exc
    if hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError(f"Invalid {name}: {value!r}")
    return float(hours * 3600 + minutes * 60 + seconds)


def _time_seconds(values: pd.Series, field: str) -> pd.Series:
    text = values.astype(str).str.strip()
    result = pd.to_timedelta(text.where(text.ne("")), errors="coerce").dt.total_seconds()
    invalid = text.ne("") & result.isna()
    if invalid.any():
        examples = text.loc[invalid].drop_duplicates().head(5).tolist()
        raise GTFSValidationError(f"{field} contains invalid GTFS times: {examples}")
    return result


def _window_mask(values: pd.Series, start: float | None, end: float | None) -> pd.Series:
    if start is None and end is None:
        return values.notna()
    adjusted = values.copy()
    adjusted_end = end
    if start is not None and end is not None and end < start:
        adjusted_end = end + 24 * 3600
        adjusted = adjusted.where(adjusted >= start, adjusted + 24 * 3600)
    mask = adjusted.notna()
    if start is not None:
        mask &= adjusted >= start
    if adjusted_end is not None:
        mask &= adjusted < adjusted_end
    return mask


def _active_service_ids(feed: GTFSFeed, service_date: date) -> set[str]:
    yyyymmdd = service_date.strftime("%Y%m%d")
    weekday = service_date.strftime("%A").lower()
    active: set[str] = set()

    calendar = feed.get("calendar")
    if calendar is not None and not calendar.empty:
        valid_range = calendar["start_date"].le(calendar["end_date"])
        mask = valid_range & calendar["start_date"].le(yyyymmdd) & calendar["end_date"].ge(yyyymmdd)
        if weekday in calendar.columns:
            mask &= calendar[weekday].eq("1")
        active.update(calendar.loc[mask, "service_id"])

    exceptions = feed.get("calendar_dates")
    if exceptions is not None and not exceptions.empty:
        today = exceptions.loc[exceptions["date"].eq(yyyymmdd)]
        active.update(today.loc[today["exception_type"].eq("1"), "service_id"])
        active.difference_update(today.loc[today["exception_type"].eq("2"), "service_id"])
    return active


def _transport_type(route_type: str, custom_type: str = "") -> str:
    custom = str(custom_type).strip().lower()
    if custom:
        aliases = {"trolley": "trolleybus", "metro": "subway", "rail": "train"}
        return aliases.get(custom, custom)
    try:
        numeric = int(route_type)
    except (TypeError, ValueError):
        return "public_transport"
    if numeric in GTFS_ROUTE_TYPES:
        return GTFS_ROUTE_TYPES[numeric]
    for low, high, name in GTFS_EXTENDED_ROUTE_TYPES:
        if low <= numeric <= high:
            return name
    return "public_transport"


def _prepare_trips(feed: GTFSFeed, service_date: date | None) -> pd.DataFrame:
    trips = feed["trips"].copy()
    for column in ("direction_id", "shape_id"):
        if column not in trips:
            trips[column] = ""
    if service_date is not None:
        active = _active_service_ids(feed, service_date)
        trips = trips.loc[trips["service_id"].isin(active)].copy()
    routes = feed["routes"].copy()
    if "transport_type" not in routes:
        routes["transport_type"] = ""
    for column in ("route_short_name", "route_long_name"):
        if column not in routes:
            routes[column] = ""
    route_columns = [
        column
        for column in ("route_id", "route_type", "transport_type", "route_short_name", "route_long_name")
        if column in routes
    ]
    trips = trips.merge(routes[route_columns], on="route_id", how="left", validate="many_to_one")
    trips["type"] = [
        _transport_type(route_type, custom) for route_type, custom in zip(trips["route_type"], trips["transport_type"])
    ]
    return trips


def _prepare_stop_times(feed: GTFSFeed, trips: pd.DataFrame) -> pd.DataFrame:
    stop_times = feed["stop_times"].copy()
    stop_times = stop_times.loc[stop_times["trip_id"].isin(trips["trip_id"])].copy()
    if stop_times.empty:
        return stop_times
    for column, default in (("pickup_type", "0"), ("drop_off_type", "0"), ("shape_dist_traveled", "")):
        if column not in stop_times:
            stop_times[column] = default
    stop_times["stop_sequence"] = pd.to_numeric(stop_times["stop_sequence"], errors="raise").astype(np.int64)
    stop_times["arrival_seconds"] = _time_seconds(stop_times["arrival_time"], "stop_times.arrival_time")
    stop_times["departure_seconds"] = _time_seconds(stop_times["departure_time"], "stop_times.departure_time")

    arrival_missing = stop_times["arrival_seconds"].isna() & stop_times["departure_seconds"].notna()
    departure_missing = stop_times["departure_seconds"].isna() & stop_times["arrival_seconds"].notna()
    stop_times.loc[arrival_missing, "arrival_seconds"] = stop_times.loc[arrival_missing, "departure_seconds"]
    stop_times.loc[departure_missing, "departure_seconds"] = stop_times.loc[departure_missing, "arrival_seconds"]

    stop_times = stop_times.sort_values(["trip_id", "stop_sequence"], kind="stable").reset_index(drop=True)
    both_missing = stop_times[["arrival_seconds", "departure_seconds"]].isna().all(axis=1)
    if both_missing.any():
        logger.warning(f"Interpolating times for {int(both_missing.sum())} stop_times rows without arrival/departure")
        for column in ("arrival_seconds", "departure_seconds"):
            stop_times[column] = stop_times.groupby("trip_id", sort=False)[column].transform(
                lambda values: values.interpolate(limit_area="inside")
            )
    return stop_times


def _assign_patterns(trips: pd.DataFrame, stop_times: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    signature_tokens = list(zip(stop_times["stop_id"], stop_times["pickup_type"], stop_times["drop_off_type"]))
    stop_times = stop_times.copy()
    stop_times["_signature_token"] = signature_tokens
    signatures = (
        stop_times.groupby("trip_id", sort=False)["_signature_token"].agg(tuple).rename("stop_signature").reset_index()
    )
    trips = trips.merge(signatures, on="trip_id", how="inner", validate="one_to_one")
    keys = list(zip(trips["route_id"], trips["direction_id"], trips["shape_id"], trips["stop_signature"]))
    trips["pattern_id"] = pd.factorize(pd.Series(keys, dtype=object), sort=False)[0].astype(np.int64)
    stop_times = stop_times.drop(columns="_signature_token").merge(
        trips[["trip_id", "pattern_id"]], on="trip_id", how="inner", validate="many_to_one"
    )
    stop_times["stop_position"] = stop_times.groupby("trip_id", sort=False).cumcount().astype(np.int64)
    return trips, stop_times


def _segment_times(stop_times: pd.DataFrame) -> pd.Series:
    next_arrival = stop_times.groupby("trip_id", sort=False)["arrival_seconds"].shift(-1)
    duration = (next_arrival - stop_times["departure_seconds"]) / 60
    duration = duration.where(duration >= 0)
    valid = duration.notna()
    result = (
        stop_times.loc[valid, ["pattern_id", "stop_position"]]
        .assign(time_min=duration.loc[valid])
        .groupby(["pattern_id", "stop_position"], sort=False)["time_min"]
        .median()
    )
    return result


def _scheduled_wait_times(
    stop_times: pd.DataFrame,
    frequency_trip_ids: set[str],
    start: float | None,
    end: float | None,
    trips: pd.DataFrame | None = None,
) -> tuple[pd.Series, pd.MultiIndex]:
    """Half the mean gap between departures a rider at the stop can take, per pattern-stop.

    The gap is taken between the departures of one **line leaving the stop for the same
    next stop**: every pattern of the route that goes on to that stop, wherever it began
    or ends. The patterns of a route split its trips by every difference -- branches
    beyond a shared section, short workings, an express, a slightly different shape --
    and a gap within one pattern is the wait as if the others did not run: at Auber the
    westbound RER A runs about 20 trains an hour over 6 patterns, and per pattern the
    wait came out at 4-12 minutes against about 1.5. The next stop, not ``direction_id``,
    decides the direction: some feeds put both directions under one ``direction_id``.
    Beyond a branching point the next stops differ and the branches separate again.
    Each pattern-stop gets the wait of its line there; without ``trips`` (no route
    ids), a pattern is its own line.
    """
    names = ["pattern_id", "stop_position"]
    boardable = ~stop_times["pickup_type"].eq("1")
    if frequency_trip_ids:
        boardable &= ~stop_times["trip_id"].isin(frequency_trip_ids)
    boardable &= _window_mask(stop_times["departure_seconds"], start, end)
    columns = ["trip_id", "pattern_id", "stop_position", "stop_id", "departure_seconds"]
    departures = stop_times.loc[boardable, columns].copy()
    if departures.empty:
        empty_index = pd.MultiIndex.from_arrays([[], []], names=names)
        return pd.Series(index=empty_index, dtype=float), empty_index

    # the next stop of every pattern-stop, from the pattern's own sequence
    sequence = stop_times[["pattern_id", "stop_position", "stop_id"]].drop_duplicates(subset=names)
    following = sequence.assign(stop_position=sequence["stop_position"] - 1).rename(columns={"stop_id": "next_stop"})
    departures = departures.merge(following[names + ["next_stop"]], on=names, how="left")
    departures["next_stop"] = departures["next_stop"].fillna("")
    if trips is not None and "route_id" in trips:
        route_of = trips.drop_duplicates("trip_id").set_index("trip_id")["route_id"].astype(str)
        departures["line"] = departures["trip_id"].map(route_of).fillna("")
        missing = departures["line"].eq("")
        departures.loc[missing, "line"] = "pattern:" + departures.loc[missing, "pattern_id"].astype(str)
    else:
        departures["line"] = "pattern:" + departures["pattern_id"].astype(str)

    line_key = ["line", "stop_id", "next_stop"]
    times = departures[line_key + ["departure_seconds"]].drop_duplicates().sort_values(line_key + ["departure_seconds"])
    groups = times.groupby(line_key, sort=False)["departure_seconds"]
    counts = groups.size().rename("count")
    gaps = times.assign(gap=groups.diff()).dropna(subset=["gap"])
    line_wait = (gaps.groupby(line_key, sort=False)["gap"].mean() / 120).rename("wait")

    pattern_stops = departures[names + line_key].drop_duplicates(subset=names)
    pattern_stops = pattern_stops.merge(counts, left_on=line_key, right_index=True, how="left")
    pattern_stops = pattern_stops.merge(line_wait, left_on=line_key, right_index=True, how="left")
    indexed = pattern_stops.set_index(names)
    waits = indexed["wait"].dropna().astype(float)
    single = indexed.index[indexed["count"].eq(1)]
    return waits, single


def _prepare_frequencies(feed: GTFSFeed, trips: pd.DataFrame) -> pd.DataFrame:
    frequencies = feed.get("frequencies")
    if frequencies is None or frequencies.empty:
        return pd.DataFrame()
    frequencies = frequencies.merge(trips[["trip_id", "pattern_id"]], on="trip_id", how="inner", validate="many_to_one")
    if frequencies.empty:
        return frequencies
    frequencies["_start"] = _time_seconds(frequencies["start_time"], "frequencies.start_time")
    frequencies["_end"] = _time_seconds(frequencies["end_time"], "frequencies.end_time")
    frequencies["_headway"] = pd.to_numeric(frequencies["headway_secs"], errors="coerce")
    invalid = (
        frequencies["_start"].isna()
        | frequencies["_end"].isna()
        | frequencies["_headway"].isna()
        | frequencies["_headway"].le(0)
        | frequencies["_end"].le(frequencies["_start"])
    )
    if invalid.any():
        raise GTFSValidationError(f"frequencies.txt has {int(invalid.sum())} invalid rows")
    return frequencies


def _distinct_windows(frequencies: pd.DataFrame) -> pd.DataFrame:
    """One frequency row per pattern and window: some feeds copy a route's row onto every timed trip."""
    return frequencies.sort_values(["pattern_id", "_start", "trip_id"]).drop_duplicates(
        ["pattern_id", "_start", "_end", "_headway"]
    )


def _frequency_wait_times(
    feed: GTFSFeed, trips: pd.DataFrame, start: float | None, end: float | None
) -> tuple[pd.Series, set[str]]:
    frequencies = _prepare_frequencies(feed, trips)
    if frequencies.empty:
        return pd.Series(dtype=float), set()
    frequency_trip_ids = set(frequencies["trip_id"])

    adjusted_end = end
    if start is not None and end is not None and end < start:
        adjusted_end = end + 24 * 3600
        frequencies["_start"] = frequencies["_start"].where(
            frequencies["_start"] >= start, frequencies["_start"] + 24 * 3600
        )
        frequencies["_end"] = frequencies["_end"].where(frequencies["_end"] > start, frequencies["_end"] + 24 * 3600)
    overlap_start = frequencies["_start"] if start is None else frequencies["_start"].clip(lower=start)
    overlap_end = frequencies["_end"] if adjusted_end is None else frequencies["_end"].clip(upper=adjusted_end)
    frequencies["_duration"] = (overlap_end - overlap_start).clip(lower=0)
    frequencies = frequencies.loc[frequencies["_duration"].gt(0)].copy()
    if frequencies.empty:
        return pd.Series(dtype=float), frequency_trip_ids
    frequencies = _distinct_windows(frequencies)
    frequencies["_weighted_wait"] = frequencies["_duration"] * frequencies["_headway"] / 120
    grouped = frequencies.groupby("pattern_id", sort=False)
    waits = grouped["_weighted_wait"].sum() / grouped["_duration"].sum()
    return waits, frequency_trip_ids


def _frequency_trip_id(trip_id: str, departure: float) -> str:
    hours, seconds = divmod(int(departure), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{trip_id}@{hours:02d}:{minutes:02d}:{seconds:02d}"


def _build_timetable(feed: GTFSFeed, trips: pd.DataFrame, stop_times: pd.DataFrame) -> pd.DataFrame:
    """Use the full day's interpolated stop times, expanding headway-based trips.

    A pattern leaves its first stop at most once per moment: frequency rows that repeat the window of another
    trip of the same pattern (some feeds give every timed trip a copy of its route's frequency row) are expanded
    once, and departures that still coincide keep the template that sorts first.
    """
    frequencies = _prepare_frequencies(feed, trips)
    time_columns = ["arrival_seconds", "departure_seconds"]
    positions = ["pattern_id", "trip_id", "stop_position"]
    times = stop_times[[*positions, *time_columns]]
    if not frequencies.empty:
        windows = _distinct_windows(frequencies)
        departure_rows = [
            (pattern_id, trip_id, departure, _frequency_trip_id(trip_id, departure))
            for pattern_id, trip_id, start, end, headway in windows[
                ["pattern_id", "trip_id", "_start", "_end", "_headway"]
            ].itertuples(index=False, name=None)
            for departure in np.arange(start, end, headway)
        ]
        departures = pd.DataFrame(departure_rows, columns=["pattern_id", "trip_id", "_departure", "_expanded_id"])
        departures = departures.drop_duplicates(["pattern_id", "_departure"])[["trip_id", "_departure", "_expanded_id"]]
        is_frequency = times["trip_id"].isin(frequencies["trip_id"])
        templates = times.loc[is_frequency]
        origin = templates.loc[templates["stop_position"].eq(0)].set_index("trip_id")["departure_seconds"]
        expanded = departures.merge(templates, on="trip_id", how="inner")
        origin_times = expanded["trip_id"].map(origin)
        for column in time_columns:
            expanded[column] = expanded[column] - origin_times + expanded["_departure"]
        expanded["trip_id"] = expanded["_expanded_id"]
        times = pd.concat([times.loc[~is_frequency], expanded[times.columns]], ignore_index=True)

    return times[positions].assign(
        arrival_min=times["arrival_seconds"] / 60,
        departure_min=times["departure_seconds"] / 60,
    )


def _one_day_wait_times(
    feed: GTFSFeed, trips: pd.DataFrame, stop_times: pd.DataFrame, start: float | None, end: float | None
) -> tuple[pd.Series, pd.MultiIndex]:
    """Waits of the trips of one service day (or of a set of trips taken as one day)."""
    frequency_wait, frequency_trip_ids = _frequency_wait_times(feed, trips, start, end)
    scheduled_wait, single = _scheduled_wait_times(stop_times, frequency_trip_ids, start, end, trips)
    waits = scheduled_wait.copy()

    if not frequency_wait.empty:
        pattern_positions = stop_times.loc[
            ~stop_times["pickup_type"].eq("1") & stop_times["pattern_id"].isin(frequency_wait.index),
            ["pattern_id", "stop_position"],
        ].drop_duplicates()
        freq_index = pd.MultiIndex.from_frame(pattern_positions)
        freq_values = pd.Series(
            freq_index.get_level_values("pattern_id").map(frequency_wait), index=freq_index, dtype=float
        )
        waits = pd.concat([waits.loc[~waits.index.isin(freq_index)], freq_values])
    if not isinstance(waits.index, pd.MultiIndex):
        waits.index = pd.MultiIndex.from_tuples(list(waits.index), names=["pattern_id", "stop_position"])
    return waits, single


def _average_day_waits(
    feed: GTFSFeed,
    trips: pd.DataFrame,
    stop_times: pd.DataFrame,
    start: float | None,
    end: float | None,
    day_types: list[tuple[frozenset[str], int]],
) -> tuple[pd.Series, pd.MultiIndex]:
    """Each service day's waits on its own trips, averaged with every day weighing the same.

    A pattern-stop is averaged over the days it runs; one with a single departure on
    every such day is returned in the second element, as for one day.
    """
    service_of_trip = trips.set_index("trip_id")["service_id"].astype(str)
    stop_service = stop_times["trip_id"].map(service_of_trip)
    columns, weights, singles = [], [], []
    for services, count in day_types:
        day_trips = trips.loc[trips["service_id"].astype(str).isin(services)]
        if day_trips.empty:
            continue
        day_waits, day_single = _one_day_wait_times(
            feed, day_trips, stop_times.loc[stop_service.isin(services)], start, end
        )
        columns.append(day_waits)
        weights.append(count)
        singles.extend(day_single)
    names = ["pattern_id", "stop_position"]
    if not columns:
        empty = pd.MultiIndex.from_arrays([[], []], names=names)
        return pd.Series(dtype=float, index=empty), empty
    table = pd.concat(columns, axis=1)
    weight = np.array(weights, dtype=float)
    values = table.to_numpy(dtype=float)
    known = ~np.isnan(values)
    denominator = (known * weight).sum(axis=1)
    numerator = np.where(known, values, 0.0) @ weight
    waits = pd.Series(numerator / np.where(denominator > 0, denominator, np.nan), index=table.index).dropna()
    waits.index = waits.index.set_names(names)
    single = pd.MultiIndex.from_tuples(sorted(set(singles)), names=names) if singles else None
    if single is None:
        single = pd.MultiIndex.from_arrays([[], []], names=names)
    return waits, single.difference(waits.index)


def _boarding_wait_times(
    feed: GTFSFeed,
    trips: pd.DataFrame,
    stop_times: pd.DataFrame,
    start: float | None,
    end: float | None,
    single_departure_wait_min: float | None,
    day_types: list[tuple[frozenset[str], int]] | None = None,
    *,
    keep_unboardable: bool = False,
) -> pd.Series:
    """Boarding wait per pattern-stop: of one day, or of the average day (``day_types``).

    With ``keep_unboardable`` (a timetable is attached) pattern-stops without a static wait keep their
    boarding edges with an infinite wait, so no warning is given for them.

    A gap is only a gap between departures of the same day. With ``day_types`` each
    distinct service day is computed on its own trips and the waits are averaged with
    every calendar day weighing the same; without them every given trip is taken as one
    day (a ``service_date`` filter, or a feed without a calendar).
    """
    if day_types:
        waits, single = _average_day_waits(feed, trips, stop_times, start, end, day_types)
    else:
        waits, single = _one_day_wait_times(feed, trips, stop_times, start, end)

    if single_departure_wait_min is not None and len(single) > 0:
        fallback = pd.Series(float(single_departure_wait_min), index=single)
        waits = pd.concat([waits, fallback.loc[~fallback.index.isin(waits.index)]])
    elif len(single) > 0 and not keep_unboardable:
        logger.warning(
            f"Omitting boarding edges for {len(single)} pattern stops with only one departure; "
            "set single_departure_wait_min to keep them"
        )
    if not isinstance(waits.index, pd.MultiIndex):
        waits.index = pd.MultiIndex.from_tuples(waits.index, names=["pattern_id", "stop_position"])
    else:
        waits.index = waits.index.set_names(["pattern_id", "stop_position"])
    return waits


def _resolved_stop_coordinates(stops: pd.DataFrame, needed_ids: set[str]) -> pd.DataFrame:
    stops = stops.copy().set_index("stop_id", drop=False)
    for column in ("location_type", "parent_station", "stop_access"):
        if column not in stops:
            stops[column] = ""
    stops["_lat"] = pd.to_numeric(stops["stop_lat"], errors="coerce")
    stops["_lon"] = pd.to_numeric(stops["stop_lon"], errors="coerce")

    # Generic pathway nodes and boarding areas may omit coordinates. Their parent
    # station/platform gives a stable Point fallback required by UrbanGraph.
    for _ in range(3):
        missing = stops["_lat"].isna() | stops["_lon"].isna()
        parents = stops.loc[missing, "parent_station"]
        known_parent = parents.isin(stops.index)
        if not known_parent.any():
            break
        rows = parents.index[known_parent]
        parent_rows = stops.loc[parents.loc[rows]]
        stops.loc[rows, "_lat"] = parent_rows["_lat"].to_numpy()
        stops.loc[rows, "_lon"] = parent_rows["_lon"].to_numpy()

    missing_needed = pd.Index(needed_ids).difference(stops.index)
    if len(missing_needed) > 0:
        raise GTFSValidationError(f"Graph references missing stops: {missing_needed[:10].tolist()}")
    needed = stops.loc[sorted(needed_ids)].copy()
    missing_geometry = needed["_lat"].isna() | needed["_lon"].isna()
    if missing_geometry.any():
        ids = needed.loc[missing_geometry, "stop_id"].head(10).tolist()
        raise GTFSValidationError(f"Cannot infer coordinates for GTFS stops: {ids}")
    return needed


def _target_crs(stops: pd.DataFrame, crs: Any | None) -> CRS:
    if crs is None:
        result = estimate_crs_for_bounds(
            float(stops["_lon"].min()),
            float(stops["_lat"].min()),
            float(stops["_lon"].max()),
            float(stops["_lat"].max()),
        )
    else:
        result = CRS.from_user_input(crs)
    if not result.is_projected:
        raise ValueError(f"GTFS UrbanGraph CRS must be projected in metres, got {result.to_string()}")
    return result


def _shape_geometries(feed: GTFSFeed, shape_ids: set[str], crs: CRS) -> dict[str, tuple[LineString, Any]]:
    shapes = feed.get("shapes")
    if shapes is None or shapes.empty or not shape_ids:
        return {}
    shapes = shapes.loc[shapes["shape_id"].isin(shape_ids)].copy()
    if shapes.empty:
        return {}
    shapes["shape_pt_sequence"] = pd.to_numeric(shapes["shape_pt_sequence"], errors="raise")
    shapes["_lat"] = pd.to_numeric(shapes["shape_pt_lat"], errors="coerce")
    shapes["_lon"] = pd.to_numeric(shapes["shape_pt_lon"], errors="coerce")
    invalid = shapes[["_lat", "_lon"]].isna().any(axis=1)
    if invalid.any():
        raise GTFSValidationError(f"shapes.txt has {int(invalid.sum())} invalid coordinates")
    transformer = Transformer.from_crs(4326, crs, always_xy=True)
    shapes["_x"], shapes["_y"] = transformer.transform(shapes["_lon"].to_numpy(), shapes["_lat"].to_numpy())
    shapes["_feed_dist"] = (
        pd.to_numeric(shapes["shape_dist_traveled"], errors="coerce") if "shape_dist_traveled" in shapes else np.nan
    )

    result: dict[str, tuple[LineString, Any]] = {}
    for shape_id, group in shapes.groupby("shape_id", sort=False):
        group = group.sort_values("shape_pt_sequence", kind="stable")
        coords = list(zip(group["_x"], group["_y"]))
        if len(coords) < 2:
            continue
        line = LineString(coords)
        feed_dist = group["_feed_dist"].to_numpy(dtype=float)
        if np.isfinite(feed_dist).all() and np.all(np.diff(feed_dist) >= 0) and feed_dist[-1] > feed_dist[0]:
            xy = np.asarray(coords)
            cumulative = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])))])

            def locate(value, source=feed_dist, target=cumulative):
                return float(np.interp(float(value), source, target))

        else:
            locate = None
        result[str(shape_id)] = (line, locate)
    return result


def _canonical_pattern_stops(trips: pd.DataFrame, stop_times: pd.DataFrame) -> pd.DataFrame:
    canonical = trips.groupby("pattern_id", sort=False)["trip_id"].first()
    rows = stop_times.loc[stop_times["trip_id"].isin(canonical)].copy()
    trip_columns = [
        "trip_id",
        "pattern_id",
        "route_id",
        "direction_id",
        "shape_id",
        "type",
        "route_short_name",
        "route_long_name",
    ]
    # Some producers repeat trip-level fields in stop_times.txt (a non-standard shape_id,
    # or route_id and direction_id as in Kuala Lumpur's feeds). trips.txt is authoritative
    # for them; dropping the copies avoids merge suffixes that hide the real column.
    rows = rows.drop(columns=[column for column in trip_columns[2:] if column in rows.columns])
    rows = rows.merge(
        trips[trip_columns],
        on=["trip_id", "pattern_id"],
        how="left",
        validate="many_to_one",
    )
    return rows.sort_values(["pattern_id", "stop_position"], kind="stable")


def feed_id_of(feed: GTFSFeed) -> str:
    """Default feed id of route keys: the file or directory name of the feed without ``.zip``.

    A merged feed joins the names of its sources with ``+``. Colons, which separate the parts of a route key,
    become underscores.
    """
    names = [part.strip() for part in Path(feed.source).name.split(" + ")]
    names = [name[:-4] if name.lower().endswith(".zip") else name for name in names]
    return "+".join(names).replace(":", "_") or "feed"


def _pattern_route_keys(pattern_stops: pd.DataFrame, feed_id: str) -> dict[int, str]:
    """``gtfs:<feed>:<route_id>:<direction>:<hash>`` of every pattern.

    The hash (12 hex digits of SHA-1) covers the shape and the stop sequence with its pickup and drop-off
    types, everything else that tells two patterns of a route and direction apart, so a key is stable while the
    feed is and unique within it. A missing ``direction_id`` is written ``-``.
    """
    keys: dict[int, str] = {}
    for pattern_id, group in pattern_stops.groupby("pattern_id", sort=False):
        first = group.iloc[0]
        tokens = [str(first["shape_id"])] + [
            f"{stop}:{pickup}:{drop}"
            for stop, pickup, drop in zip(group["stop_id"], group["pickup_type"], group["drop_off_type"])
        ]
        digest = hashlib.sha1("|".join(tokens).encode("utf-8")).hexdigest()[:12]
        direction = str(first["direction_id"]) or "-"
        keys[int(pattern_id)] = f"gtfs:{feed_id}:{first['route_id']}:{direction}:{digest}"
    if len(set(keys.values())) != len(keys):
        raise GTFSValidationError("two GTFS patterns got the same route key")
    return keys


def _gtfs_routes_table(
    feed: GTFSFeed,
    pattern_stops: pd.DataFrame,
    route_keys: dict[int, str],
    stop_names: dict[str, str],
    waits: pd.Series,
    feed_id: str,
) -> pd.DataFrame:
    """One row per pattern: the attributes of its route, its first and last stops and its interval."""
    routes = feed["routes"].copy().set_index("route_id", drop=False)
    agency = feed.get("agency")
    agency_names: dict[str, str] = {}
    if agency is not None and not agency.empty and "agency_name" in agency:
        ids = agency["agency_id"] if "agency_id" in agency else pd.Series([""] * len(agency))
        agency_names = dict(zip(ids.astype(str), agency["agency_name"].astype(str)))
    only_agency = next(iter(agency_names.values())) if len(agency_names) == 1 else None
    rows = []
    for pattern_id, group in pattern_stops.groupby("pattern_id", sort=False):
        first = group.iloc[0]
        route_id = str(first["route_id"])
        route = routes.loc[route_id] if route_id in routes.index else pd.Series(dtype=object)
        short = str(route.get("route_short_name", "") or "")
        long_name = str(route.get("route_long_name", "") or "")
        colour = str(route.get("route_color", "") or "")
        operator = agency_names.get(str(route.get("agency_id", "") or ""), only_agency)
        interval = np.nan
        for _, row in group.iterrows():
            wait = waits.get((int(pattern_id), int(row["stop_position"])), np.nan)
            if row["pickup_type"] != "1" and pd.notna(wait):
                interval = round(2 * float(wait), 3)
                break
        rows.append(
            {
                "route_key": route_keys[int(pattern_id)],
                "source": "gtfs",
                "mode": str(first["type"]),
                "ref": short or None,
                "name": long_name or None,
                "from": stop_names.get(str(group["stop_id"].iloc[0])) or None,
                "to": stop_names.get(str(group["stop_id"].iloc[-1])) or None,
                "network": None,
                "operator": operator,
                "colour": f"#{colour}" if colour else None,
                "line_key": f"gtfs:{feed_id}:{route_id}",
                "line_name": short or long_name or None,
                "gtfs_feed": feed_id,
                "gtfs_route_id": route_id,
                "direction_id": str(first["direction_id"]) or None,
                "shape_id": str(first["shape_id"]) or None,
                "stops": len(group),
                "interval_min": interval,
            }
        )
    if not rows:
        return empty_routes()
    return normalize_routes(pd.DataFrame(rows).set_index("route_key"))


def _empty_gtfs_graph(crs: Any | None = None) -> UrbanGraph:
    return UrbanGraph.empty(
        crs=crs,
        is_multigraph=True,
        is_directed=True,
        edge_direction_column="oneway",
        graph_type="public_transport",
        routes=empty_routes(),
    )


def _build_graph_tables(
    feed: GTFSFeed,
    trips: pd.DataFrame,
    stop_times: pd.DataFrame,
    waits: pd.Series,
    segment_times: pd.Series,
    crs: Any | None,
    walk_speed_m_per_min: float,
    feed_id: str,
    timetable: pd.DataFrame | None,
) -> UrbanGraph:
    pattern_stops = _canonical_pattern_stops(trips, stop_times)
    route_keys = _pattern_route_keys(pattern_stops, feed_id)
    pattern_stops["route_key"] = pattern_stops["pattern_id"].map(lambda pattern: route_keys[int(pattern)])
    keys_at_stop = pattern_stops.groupby(pattern_stops["stop_id"].astype(str), sort=False)["route_key"].agg(
        route_keys_of
    )
    served_ids = set(pattern_stops["stop_id"])
    pathways = feed.get("pathways")
    pathway_ids: set[str] = set()
    if pathways is not None and not pathways.empty:
        pathway_ids = set(pathways["from_stop_id"]) | set(pathways["to_stop_id"])
    needed_ids = served_ids | pathway_ids
    stops = _resolved_stop_coordinates(feed["stops"], needed_ids)
    local_crs = _target_crs(stops, crs)
    stop_points = gpd.GeoSeries(gpd.points_from_xy(stops["_lon"], stops["_lat"]), index=stops.index, crs=4326).to_crs(
        local_crs
    )

    stations_with_pathways: set[str] = set()
    if pathway_ids:
        all_stops = feed["stops"].copy().set_index("stop_id", drop=False)
        for column in ("location_type", "parent_station"):
            if column not in all_stops:
                all_stops[column] = ""
        for endpoint in pathway_ids:
            current = str(endpoint)
            for _ in range(4):
                if current not in all_stops.index:
                    break
                row = all_stops.loc[current]
                if str(row["location_type"]) == "1":
                    stations_with_pathways.add(current)
                    break
                parent = str(row["parent_station"])
                if not parent:
                    break
                current = parent

    def node_type(row) -> str:
        location_type = str(row["location_type"] or "0")
        parent = str(row["parent_station"])
        if row["stop_id"] in served_ids:
            if parent in stations_with_pathways and row["stop_access"] != "1":
                return "station_platform"
            return "platform"
        if location_type == "2":
            return "station_entry_exit"
        if location_type == "3":
            return "station_node"
        if location_type == "4":
            return "station_boarding_area"
        if location_type == "1":
            return "station"
        return "station_platform"

    node_records: list[dict[str, Any]] = []
    stop_to_node: dict[str, int] = {}
    for stop_id, row in stops.iterrows():
        node_id = len(node_records)
        stop_to_node[str(stop_id)] = node_id
        node_records.append(
            {
                "node_id": node_id,
                "type": node_type(row),
                "gtfs_stop_id": str(stop_id),
                "name": _stop_text(row, "stop_name"),
                "stop_code": _stop_text(row, "stop_code"),
                "platform_code": _stop_text(row, "platform_code"),
                "wheelchair_boarding": _stop_text(row, "wheelchair_boarding"),
                "stop_name": row.get("stop_name", ""),
                "parent_station": row.get("parent_station", ""),
                "stop_access": row.get("stop_access", ""),
                "route_key": keys_at_stop.get(str(stop_id)),
                "geometry": stop_points.loc[stop_id],
            }
        )

    shape_ids = set(pattern_stops.loc[pattern_stops["shape_id"].ne(""), "shape_id"])
    shapes = _shape_geometries(feed, shape_ids, local_crs)
    route_stop_node: dict[tuple[int, int], int] = {}
    route_stop_distance: dict[tuple[int, int], float | None] = {}

    for pattern_id, group in pattern_stops.groupby("pattern_id", sort=False):
        group = group.sort_values("stop_position", kind="stable")
        shape_id = str(group["shape_id"].iloc[0])
        shape_data = shapes.get(shape_id)
        previous_distance = 0.0
        for _, row in group.iterrows():
            key = (int(pattern_id), int(row["stop_position"]))
            platform_point = node_records[stop_to_node[str(row["stop_id"])]]["geometry"]
            distance = None
            route_point = platform_point
            if shape_data is not None:
                line, locate = shape_data
                feed_distance = pd.to_numeric(pd.Series([row["shape_dist_traveled"]]), errors="coerce").iloc[0]
                if locate is not None and pd.notna(feed_distance):
                    distance = locate(feed_distance)
                else:
                    distance = max(previous_distance, float(line.project(platform_point)))
                distance = min(max(float(distance), 0.0), line.length)
                previous_distance = distance
                route_point = line.interpolate(distance)
            node_id = len(node_records)
            route_stop_node[key] = node_id
            route_stop_distance[key] = distance
            node_records.append(
                {
                    "node_id": node_id,
                    "type": row["type"],
                    "gtfs_stop_id": str(row["stop_id"]),
                    "name": node_records[stop_to_node[str(row["stop_id"])]]["name"],
                    "pattern_id": int(pattern_id),
                    "stop_position": int(row["stop_position"]),
                    "stop_sequence": int(row["stop_sequence"]),
                    "route_id": str(row["route_id"]),
                    "direction_id": str(row["direction_id"]),
                    "shape_id": shape_id,
                    "route": row.get("route_short_name", ""),
                    "route_key": row["route_key"],
                    "geometry": route_point,
                }
            )

    edge_records: list[dict[str, Any]] = []

    def add_edge(u: int, v: int, geometry: LineString, edge_type: str, length: float, time_min: float, **attrs) -> None:
        record = {
            "u": u,
            "v": v,
            "geometry": geometry,
            "type": edge_type,
            "length_meter": float(length),
            "time_min": float(time_min),
            "oneway": True,
        }
        record.update(attrs)
        edge_records.append(record)

    for pattern_id, group in pattern_stops.groupby("pattern_id", sort=False):
        group = group.sort_values("stop_position", kind="stable")
        rows = list(group.to_dict("records"))
        for position, row in enumerate(rows):
            key = (int(pattern_id), int(row["stop_position"]))
            platform_node = stop_to_node[str(row["stop_id"])]
            route_node = route_stop_node[key]
            platform_point = node_records[platform_node]["geometry"]
            route_point = node_records[route_node]["geometry"]
            connector = LineString([platform_point, route_point])
            edge_attrs = {
                "route_id": str(row["route_id"]),
                "pattern_id": int(pattern_id),
                "stop_position": int(row["stop_position"]),
                "route": row.get("route_short_name", ""),
                "route_key": row["route_key"],
            }
            wait = waits.get(key, np.nan)
            if pd.isna(wait) and timetable is not None:
                # No static wait in the window, but trips of the day: boardable only by the timetable.
                wait = np.inf
            if row["pickup_type"] != "1" and pd.notna(wait):
                add_edge(platform_node, route_node, connector, "boarding", 0.0, float(wait), **edge_attrs)
            if row["drop_off_type"] != "1":
                add_edge(
                    route_node,
                    platform_node,
                    LineString(list(connector.coords)[::-1]),
                    "alighting",
                    0.0,
                    0.0,
                    **edge_attrs,
                )

            if position == len(rows) - 1:
                continue
            next_row = rows[position + 1]
            next_key = (int(pattern_id), int(next_row["stop_position"]))
            next_node = route_stop_node[next_key]
            start_point = node_records[route_node]["geometry"]
            end_point = node_records[next_node]["geometry"]
            shape_data = shapes.get(str(row["shape_id"]))
            start_distance = route_stop_distance[key]
            end_distance = route_stop_distance[next_key]
            geometry = LineString([start_point, end_point])
            length_meter = sqrt(2) * geometry.length
            if (
                shape_data is not None
                and start_distance is not None
                and end_distance is not None
                and end_distance > start_distance
            ):
                candidate = substring(shape_data[0], start_distance, end_distance)
                if isinstance(candidate, LineString):
                    geometry = candidate
                    length_meter = geometry.length
            travel_time = segment_times.get(key, np.nan)
            if pd.isna(travel_time):
                raise GTFSValidationError(
                    f"Cannot calculate travel time for pattern={pattern_id}, stop_position={row['stop_position']}"
                )
            add_edge(
                route_node,
                next_node,
                geometry,
                str(row["type"]),
                length_meter,
                float(travel_time),
                **edge_attrs,
            )
            if timetable is not None:
                edge_records[-1]["timetable_base_min"] = edge_records[-1]["time_min"]

    if pathways is not None and not pathways.empty:
        for _, row in pathways.iterrows():
            from_node = stop_to_node[str(row["from_stop_id"])]
            to_node = stop_to_node[str(row["to_stop_id"])]
            from_point = node_records[from_node]["geometry"]
            to_point = node_records[to_node]["geometry"]
            geometry = LineString([from_point, to_point])
            explicit_length = pd.to_numeric(pd.Series([row.get("length", "")]), errors="coerce").iloc[0]
            length = float(explicit_length) if pd.notna(explicit_length) else geometry.length
            traversal = pd.to_numeric(pd.Series([row.get("traversal_time", "")]), errors="coerce").iloc[0]
            time_min = float(traversal) / 60 if pd.notna(traversal) else length / walk_speed_m_per_min
            add_edge(
                from_node,
                to_node,
                geometry,
                "pathway",
                length,
                time_min,
                pathway_id=str(row["pathway_id"]),
                pathway_mode=str(row["pathway_mode"]),
            )
            edge_records[-1]["oneway"] = str(row["is_bidirectional"]) != "1"

    # Materialise the parent_station hierarchy. Feeds that describe a station down to boarding
    # areas (location_type=4) route their pathways to those areas and never to the platforms
    # that stop_times references, so the platforms -- and with them the whole metro component --
    # end up disconnected from everything an intermodal join can project onto the walk layer.
    # Linking a child to its parent closes the chain (entrance -> pathway -> boarding area ->
    # station_link -> platform -> boarding) without projecting platforms directly, which would
    # bypass the concourse the pathways exist to describe.
    # These edges are free: the hierarchy states containment, and the feed gives no traversal
    # time for it. Only already existing nodes are linked; no node is invented.
    for stop_id, node_id in stop_to_node.items():
        parent = str(node_records[node_id].get("parent_station", "") or "")
        parent_node = stop_to_node.get(parent)
        if not parent or parent_node is None or parent_node == node_id:
            continue
        child_point = node_records[node_id]["geometry"]
        parent_point = node_records[parent_node]["geometry"]
        link = LineString([child_point, parent_point])
        add_edge(
            node_id,
            parent_node,
            link,
            "station_link",
            link.length,
            0.0,
            gtfs_stop_id=str(stop_id),
            parent_station=parent,
        )
        edge_records[-1]["oneway"] = False

    nodes = gpd.GeoDataFrame(node_records, geometry="geometry", crs=local_crs).set_index("node_id")
    stop_names = {}
    if "stop_name" in feed["stops"]:
        stop_names = dict(zip(feed["stops"]["stop_id"].astype(str), feed["stops"]["stop_name"].astype(str)))
    routes = _gtfs_routes_table(feed, pattern_stops, route_keys, stop_names, waits, feed_id)
    if not edge_records:
        return UrbanGraph(
            nodes_gdf=nodes,
            edges_gdf=gpd.GeoDataFrame(
                columns=["u", "v", "k", "geometry", "length_meter", "time_min", "oneway"],
                geometry="geometry",
                crs=local_crs,
            ),
            is_multigraph=True,
            is_directed=True,
            edge_direction_column="oneway",
            crs=local_crs,
            graph_type="public_transport",
            routes=routes,
            timetable=timetable,
        )
    edges = gpd.GeoDataFrame(edge_records, geometry="geometry", crs=local_crs)
    if timetable is not None and "timetable_base_min" not in edges:
        edges["timetable_base_min"] = np.nan
    edges["k"] = edges.groupby(["u", "v"], sort=False).cumcount()
    ordered = ["u", "v", "k"] + [column for column in edges.columns if column not in {"u", "v", "k"}]
    edges = edges[ordered]
    return UrbanGraph(
        nodes_gdf=nodes,
        edges_gdf=edges,
        is_multigraph=True,
        is_directed=True,
        edge_direction_column="oneway",
        crs=local_crs,
        graph_type="public_transport",
        routes=routes,
        timetable=timetable,
    )


def _resolve_feed(feed: Any) -> GTFSFeed:
    """Accept one feed or several, and return the tables to build from."""
    if isinstance(feed, GTFSFeed):
        return feed
    if isinstance(feed, (str, Path)):
        return read_gtfs_feed(feed)
    sources = list(feed)
    if not sources:
        raise ValueError("no GTFS sources given")
    if len(sources) == 1:
        return _resolve_feed(sources[0])
    return merge_gtfs_feeds(sources)


def get_gtfs_public_transport_graph(
    feed: str | Path | GTFSFeed | Sequence[str | Path | GTFSFeed],
    *,
    service_date: date | datetime | str | None = None,
    service_period: tuple[date | datetime | str, date | datetime | str] | None = None,
    service_dates: Sequence[date | datetime | str] | None = None,
    start_time: time | str | int | float | None = None,
    end_time: time | str | int | float | None = None,
    crs: Any | None = None,
    single_departure_wait_min: float | None = None,
    walk_speed_m_per_min: float = DEFAULT_WALK_SPEED_M_PER_MIN,
    feed_id: str | None = None,
    timetable: bool = True,
) -> UrbanGraph:
    """Build a static public-transport ``UrbanGraph`` from a local GTFS feed.

    For scheduled service, the boarding weight is half the mean gap between consecutive departures for the same
    route pattern and stop on the same day. For ``frequencies.txt``, it is ``headway_secs / 120``.

    With ``service_date``, the graph represents that day. Without it, the **average day** wait for each pattern-stop is
    calculated from the trips for each service day, then averaged with equal weight across the days when the
    pattern-stop runs. The days come from ``service_period`` or the feed calendar, which is limited to 366 days around
    its busiest week. The graph excludes trips that run on none of those days. ``start_time`` and ``end_time`` bound the
    departures within each day. A bound of ``None`` leaves that end open.

    Args:
        feed: Directory containing GTFS text files, a GTFS ZIP archive, an
            already-read :class:`iduedu.gtfs.GTFSFeed`, or a sequence of any of those. A
            sequence is merged with :func:`iduedu.merge_gtfs_feeds` first, which
            qualifies identifiers by source; pass the merged feed yourself when
            you need to control prefixes or fuse stops across feeds.
        service_date: Optional service date used with ``calendar.txt`` and
            ``calendar_dates.txt``. Accepts ``date``, ``YYYY-MM-DD`` or
            ``YYYYMMDD``.
        service_period: Optional ``(first, last)`` dates, both inclusive, to average
            the waits over instead of the feed's own calendar (for example a reference
            week). Cannot be combined with ``service_date``.
        service_dates: Optional explicit days to average the waits over, e.g. a
            reference week plus the own weeks of merged sources not in service then.
            Each daily wait uses only that day's trips, even when dates span multiple years. Cannot be combined with
            ``service_date`` or ``service_period``.
        start_time: Inclusive departure-time bound. ``None`` means unbounded.
        end_time: Exclusive departure-time bound. ``None`` means unbounded.
        crs: Projected target CRS. If omitted, a local UTM CRS is estimated.
        single_departure_wait_min: Explicit wait fallback for a pattern-stop
            with one scheduled departure. If ``None``, its boarding edge is
            omitted.
        walk_speed_m_per_min: Fallback speed for pathways without an explicit
            traversal time.
        feed_id: Name of the feed in its route keys
            (``gtfs:<feed_id>:<route_id>:<direction_id>:<hash>``). Defaults to the file or
            directory name of the feed without ``.zip`` (the names of merged sources joined
            by ``+``). Give each feed its own, stable name when keys from several feeds
            are stored together.
        timetable: Attach trip arrivals and departures when exactly one service day
            is resolved. The timetable covers that whole day independently of
            ``start_time`` and ``end_time``, including expanded frequency-based departures.

    Returns:
        Directed multigraph of type ``"public_transport"`` with a ``routes`` table, one row
        per pattern (the trips of a route in one direction calling at the same stops) with
        ``ref``, ``name``, ``from`` and ``to`` (first and last stop), ``operator``,
        ``colour``, ``line_key`` and ``line_name`` (the GTFS route), ``gtfs_route_id``,
        ``direction_id``, ``shape_id``, ``stops`` and ``interval_min`` (the mean time between
        departures at its first stop, twice its boarding wait). Route nodes and edges carry
        the ``route_key`` of their pattern; a platform lists the keys of the patterns
        calling there.

    Examples:
        >>> import iduedu
        >>> bus = iduedu.get_gtfs_public_transport_graph("gtfs.zip", service_date="2026-06-15")
        >>> bus.routes[["ref", "stops"]].drop_duplicates().values.tolist()
        [['10', 3]]
    """

    if single_departure_wait_min is not None and single_departure_wait_min < 0:
        raise ValueError("single_departure_wait_min must be non-negative or None")
    if walk_speed_m_per_min <= 0:
        raise ValueError("walk_speed_m_per_min must be positive")

    parsed_date = _parse_service_date(service_date)
    period = None
    dates = None
    if sum(value is not None for value in (service_date, service_period, service_dates)) > 1:
        raise ValueError("service_date, service_period and service_dates cannot be combined")
    if service_dates is not None:
        dates = [_parse_service_date(day) for day in service_dates]
        if not dates:
            raise ValueError("service_dates must not be empty")
    if service_period is not None:
        period = (_parse_service_date(service_period[0]), _parse_service_date(service_period[1]))
        if period[1] < period[0]:
            raise ValueError("service_period must run forwards: (first, last)")
    parsed_start = _parse_time_bound(start_time, "start_time")
    parsed_end = _parse_time_bound(end_time, "end_time")
    source = _resolve_feed(feed)
    validate_gtfs_feed(source)
    trips = _prepare_trips(source, parsed_date)
    day_types = None
    if parsed_date is None and not trips.empty:
        window = period
        if period is None and dates is None:
            window = _default_period(source, trips)
            if window is not None:
                logger.info(f"Averaging boarding waits over {window[0]}..{window[1]}, around the busiest week")
        day_types = _day_types(source, trips, window, dates)
        if day_types == [] and period is None and dates is None:
            # a calendar that switches every day off (all weekday flags 0, no exceptions)
            # describes no day at all; its trips are kept as one day rather than dropped
            logger.warning("The feed's calendar gives no service day; all its trips are taken as one service day")
            day_types = None
        elif day_types is None:
            if period is not None or dates is not None:
                raise ValueError("service_period/service_dates need calendar.txt or calendar_dates.txt in the feed")
            logger.warning("The feed has no calendar; all its trips are taken as one service day")
        else:
            running = set().union(*(services for services, _ in day_types))
            kept = trips["service_id"].astype(str).isin(running)
            if window is not None and period is None and kept.mean() < 0.5:
                logger.warning(
                    f"The default service window {window[0]}..{window[1]} keeps {int(kept.sum())} of {len(trips)} "
                    "trips; pass service_period or service_dates to choose the days"
                )
            trips = trips.loc[kept].copy()
    if trips.empty:
        logger.warning("No GTFS trips match the requested service date or period")
        return _empty_gtfs_graph(crs)
    stop_times = _prepare_stop_times(source, trips)
    if stop_times.empty:
        logger.warning("No GTFS stop times match the requested service filters")
        return _empty_gtfs_graph(crs)
    trips, stop_times = _assign_patterns(trips, stop_times)
    segment_times = _segment_times(stop_times)
    one_service_day = parsed_date is not None or sum(count for _, count in day_types or ()) == 1
    with_timetable = timetable and one_service_day
    waits = _boarding_wait_times(
        source,
        trips,
        stop_times,
        parsed_start,
        parsed_end,
        single_departure_wait_min,
        day_types,
        keep_unboardable=with_timetable,
    )
    if feed_id is not None and (not str(feed_id) or ":" in str(feed_id)):
        raise ValueError("feed_id must be a non-empty name without ':'")
    return _build_graph_tables(
        source,
        trips,
        stop_times,
        waits,
        segment_times,
        crs,
        walk_speed_m_per_min,
        feed_id=str(feed_id) if feed_id is not None else feed_id_of(source),
        timetable=_build_timetable(source, trips, stop_times) if with_timetable else None,
    )
