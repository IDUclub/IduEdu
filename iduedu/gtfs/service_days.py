"""Service days of a GTFS feed: which service runs on which calendar day.

Used by the GTFS graph builder to average boarding waits over the days a feed runs:
a gap between departures is only a gap between departures of the same day.
"""

from datetime import date
from typing import Iterable

import numpy as np
import pandas as pd

from iduedu.gtfs.reader import GTFSFeed

#: Without ``service_period`` a feed is averaged over its own calendar, but at most over
#: this many days around its busiest week (:func:`default_period`): calendars running to
#: 2099 would otherwise build a matrix of decades for what is a weekly cycle.
MAX_AVERAGED_DAYS = 366

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def _dates(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, format="%Y%m%d", errors="coerce")


def _calendar(feed: GTFSFeed) -> pd.DataFrame | None:
    """``calendar`` without the rows that end before they start (``validate_gtfs_feed`` warns of them)."""
    calendar = feed.get("calendar")
    if calendar is None or calendar.empty:
        return calendar
    return calendar.loc[~(_dates(calendar["start_date"]) > _dates(calendar["end_date"])).to_numpy()]


def _span(calendar: pd.DataFrame | None, exceptions: pd.DataFrame | None) -> list[pd.Timestamp]:
    """First and last days of the calendar and of the added exception days."""
    bounds: list[pd.Timestamp] = []
    if calendar is not None and not calendar.empty:
        bounds.append(_dates(calendar["start_date"]).min())
        bounds.append(_dates(calendar["end_date"]).max())
    if exceptions is not None and not exceptions.empty:
        # only added days define the span; a removal is no day of service
        added = exceptions.loc[exceptions["exception_type"].astype(str).eq("1"), "date"]
        exception_days = _dates(added)
        bounds += [exception_days.min(), exception_days.max()]
    return [bound for bound in bounds if pd.notna(bound)]


def _weekday(days: np.ndarray) -> np.ndarray:
    """Monday = 0 for ``datetime64[D]`` days; 1970-01-01 was a Thursday."""
    return (days.astype("datetime64[D]").astype(np.int64) + 3) % 7


def default_period(feed: GTFSFeed, trips: pd.DataFrame) -> tuple[date, date] | None:
    """The ``MAX_AVERAGED_DAYS`` around the busiest week of a feed whose calendar is longer.

    Every day of the calendar counts the trips that run on it (``calendar`` and
    ``calendar_dates``); the window is centred on the 7 days with the most trips, the
    latest of equally busy ones, and shifted to stay inside the calendar. ``None`` when
    the calendar is not longer than ``MAX_AVERAGED_DAYS`` (it is averaged whole) or
    carries no trip.
    """
    daily = daily_trips(feed, trips)
    if daily is None or len(daily[1]) <= MAX_AVERAGED_DAYS:
        return None
    first, counts = daily
    length = len(counts)
    weekly = np.convolve(counts, np.ones(7), mode="valid")
    if not weekly.any():
        return None
    centre = len(weekly) - 1 - int(np.argmax(weekly[::-1])) + 3
    start = min(max(centre - MAX_AVERAGED_DAYS // 2, 0), length - MAX_AVERAGED_DAYS)
    begin = first + pd.Timedelta(days=start)
    return begin.date(), (begin + pd.Timedelta(days=MAX_AVERAGED_DAYS - 1)).date()


def daily_trips(feed: GTFSFeed, trips: pd.DataFrame) -> tuple[pd.Timestamp, np.ndarray] | None:
    """Trips running on every day of the feed's calendar: ``(first day, counts)``; ``None`` without a calendar."""
    calendar, exceptions = _calendar(feed), feed.get("calendar_dates")
    bounds = _span(calendar, exceptions)
    if not bounds:
        return None
    first, last = min(bounds), max(bounds)
    length = (last - first).days + 1
    per_service = trips["service_id"].astype(str).value_counts()
    counts = np.zeros(length + 1)
    weekday_of = _weekday(first.to_datetime64().astype("datetime64[D]") + np.arange(length))
    if calendar is not None and not calendar.empty:
        rows = calendar.assign(weight=calendar["service_id"].astype(str).map(per_service).fillna(0.0))
        rows = rows.loc[rows["weight"] > 0]
        starts = (_dates(rows["start_date"]) - first).dt.days.to_numpy()
        ends = (_dates(rows["end_date"]) - first).dt.days.to_numpy()
        weights = rows["weight"].to_numpy(dtype=float)
        valid = ~(np.isnan(starts) | np.isnan(ends))
        for index, name in enumerate(_WEEKDAYS):
            if name not in rows:
                continue
            on = valid & rows[name].astype(str).eq("1").to_numpy()
            ranges = np.zeros(length + 1)
            np.add.at(ranges, starts[on].astype(np.int64), weights[on])
            np.add.at(ranges, ends[on].astype(np.int64) + 1, -weights[on])
            counts[:length] += np.where(weekday_of == index, np.cumsum(ranges)[:length], 0.0)
    if exceptions is not None and not exceptions.empty:
        days = _dates(exceptions["date"])
        weight = exceptions["service_id"].astype(str).map(per_service).fillna(0.0).to_numpy(dtype=float)
        inside = days.notna().to_numpy() & (weight > 0)
        inside &= ((days >= first) & (days <= last)).to_numpy()
        services = exceptions["service_id"].astype(str).to_numpy()[inside]
        positions = (days[inside] - first).dt.days.to_numpy()
        active = _running_on(calendar, services, days[inside].to_numpy())
        added = exceptions["exception_type"].astype(str).eq("1").to_numpy()[inside]
        change = np.where(added & ~active, weight[inside], 0.0) - np.where(~added & active, weight[inside], 0.0)
        np.add.at(counts, positions, change)
    return first, counts[:length]


def _running_on(calendar: pd.DataFrame | None, services: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Whether ``calendar`` runs ``services[i]`` on ``days[i]``."""
    active = np.zeros(len(services), dtype=bool)
    if calendar is None or calendar.empty or services.size == 0:
        return active
    pairs = pd.DataFrame({"service_id": services, "day": days, "position": np.arange(len(services))})
    rows = calendar.assign(
        service_id=calendar["service_id"].astype(str),
        start=_dates(calendar["start_date"]),
        end=_dates(calendar["end_date"]),
    )
    joined = pairs.merge(rows, on="service_id")
    if joined.empty:
        return active
    weekday = _weekday(joined["day"].to_numpy())
    flags = np.column_stack(
        [
            joined[name].astype(str).eq("1").to_numpy() if name in joined else np.zeros(len(joined), bool)
            for name in _WEEKDAYS
        ]
    )
    hit = flags[np.arange(len(joined)), weekday] & (joined["day"] >= joined["start"]).to_numpy()
    hit &= (joined["day"] <= joined["end"]).to_numpy()
    active[joined.loc[hit, "position"].to_numpy()] = True
    return active


def service_days(
    feed: GTFSFeed,
    service_ids: set[str],
    first: date | None = None,
    last: date | None = None,
    dates: Iterable[date] | None = None,
) -> tuple[pd.DatetimeIndex, list[str], np.ndarray] | None:
    """Which service runs on which day: ``(days, services, matrix[service, day])``.

    The days are ``dates`` when given; else the feed's own calendar span (``calendar``
    and ``calendar_dates``), clipped to ``first``..``last`` when given, else to
    ``MAX_AVERAGED_DAYS`` from its start. ``None`` when the feed carries no calendar.
    """
    calendar = _calendar(feed)
    exceptions = feed.get("calendar_dates")
    bounds = _span(calendar, exceptions)
    if not bounds:
        return None
    services = sorted(service_ids)
    if dates is not None:
        days = pd.DatetimeIndex(sorted({pd.Timestamp(day) for day in dates}))
    else:
        start = pd.Timestamp(first) if first is not None else min(bounds)
        if last is not None:
            end = pd.Timestamp(last)
        else:
            end = min(max(bounds), start + pd.Timedelta(days=MAX_AVERAGED_DAYS - 1))
        if end < start:
            return pd.DatetimeIndex([]), services, np.zeros((len(services), 0), dtype=bool)
        days = pd.date_range(start, end, freq="D")
    position = {service: index for index, service in enumerate(services)}
    matrix = np.zeros((len(services), len(days)), dtype=bool)
    if calendar is not None and not calendar.empty:
        rows = calendar[calendar["service_id"].astype(str).isin(position)]
        starts = _dates(rows["start_date"])
        ends = _dates(rows["end_date"])
        day_of_week = _weekday(days.to_numpy())
        flags = np.column_stack(
            [
                rows[name].astype(str).eq("1").to_numpy() if name in rows else np.zeros(len(rows), bool)
                for name in _WEEKDAYS
            ]
        )
        for index, (service, row_start, row_end) in enumerate(zip(rows["service_id"].astype(str), starts, ends)):
            if pd.isna(row_start) or pd.isna(row_end):
                continue
            active = flags[index][day_of_week] & (days >= row_start) & (days <= row_end)
            matrix[position[service]] |= active
    if exceptions is not None and not exceptions.empty:
        rows = exceptions[exceptions["service_id"].astype(str).isin(position)]
        exception_days = _dates(rows["date"])
        column = pd.Series(np.arange(len(days)), index=days)
        for service, when, kind in zip(
            rows["service_id"].astype(str), exception_days, rows["exception_type"].astype(str)
        ):
            if pd.notna(when) and when in column.index:
                matrix[position[service], column[when]] = kind == "1"
    return days, services, matrix


def day_types(
    feed: GTFSFeed, trips: pd.DataFrame, period: tuple[date, date] | None = None, dates: Iterable[date] | None = None
) -> list[tuple[frozenset[str], int]] | None:
    """The feed's distinct service days as ``(active services, number of such days)``.

    Days with the same set of active services have the same timetable, so each set is
    computed once and weighted by its days. ``None`` when the feed has no calendar.
    """
    first, last = period if period is not None else (None, None)
    found = service_days(feed, set(trips["service_id"].astype(str)), first, last, dates)
    if found is None:
        return None
    _, services, matrix = found
    if matrix.shape[1] == 0 or not services:
        return []
    keys, counts = np.unique(np.packbits(matrix, axis=0).T, axis=0, return_counts=True)
    names = np.array(services)
    types = []
    for key, count in zip(keys, counts):
        active = np.unpackbits(key)[: len(services)].astype(bool)
        if active.any():
            types.append((frozenset(names[active]), int(count)))
    return types
