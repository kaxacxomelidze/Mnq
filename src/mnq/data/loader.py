"""Historical bar loading and validation (audit D-02, spec Phase 10).

Raw files are NEVER modified. `load_bars` reads CSV or Parquet, normalizes to the internal
convention (UTC index = bar OPEN time, columns open/high/low/close/volume) and returns the
frame together with a `DataQualityReport`. Nothing is silently repaired:
  - duplicates are dropped (keep first) and COUNTED,
  - unsorted input is sorted and FLAGGED,
  - invalid rows (OHLC inconsistent, non-positive, off tick grid) are dropped and COUNTED,
  - gaps during open market hours are listed in a gap ledger (not filled),
  - stale runs (identical OHLC for many bars with zero range) are listed.
`quality_ok` is False if anything exceeds the tolerance; research should refuse such data.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from mnq.instrument import MNQ, Instrument
from mnq.session import is_market_open

TS_CANDIDATES = ("ts", "timestamp", "time", "datetime", "date")


@dataclass
class DataQualityReport:
    source: str
    rows_raw: int
    rows_clean: int
    start: str | None
    end: str | None
    duplicates: int = 0
    was_unsorted: bool = False
    invalid_ohlc: int = 0
    non_positive: int = 0
    off_grid: int = 0
    gaps: list[dict] = field(default_factory=list)          # gap ledger during open market
    missing_open_bars: int = 0
    stale_runs: list[dict] = field(default_factory=list)
    timestamp_convention: str = "open"
    tolerance_missing_pct: float = 0.5
    notes: list[str] = field(default_factory=list)

    @property
    def missing_pct(self) -> float:
        expected = self.rows_clean + self.missing_open_bars
        return 100.0 * self.missing_open_bars / expected if expected else 0.0

    @property
    def quality_ok(self) -> bool:
        bad = self.rows_raw and (self.invalid_ohlc + self.non_positive + self.off_grid) / self.rows_raw > 0.001
        return (not bad) and self.missing_pct <= self.tolerance_missing_pct and not self.stale_runs \
            and self.rows_clean > 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(missing_pct=self.missing_pct, quality_ok=self.quality_ok)
        return d


def _read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".parquet", ".pq"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def normalize(raw: pd.DataFrame, tz: str = "UTC", timestamp: str = "open",
              bar_length: timedelta = timedelta(minutes=1)) -> pd.DataFrame:
    """Return OHLCV with a UTC DatetimeIndex of bar OPEN times. timestamp='close' shifts back."""
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if not isinstance(df.index, pd.DatetimeIndex):
        col = next((c for c in TS_CANDIDATES if c in df.columns), None)
        if col is None:
            raise ValueError(f"no timestamp column found (tried {TS_CANDIDATES})")
        df.index = pd.DatetimeIndex(pd.to_datetime(df.pop(col)))
    idx = df.index
    idx = idx.tz_localize(tz) if idx.tz is None else idx
    idx = idx.tz_convert("UTC")
    if timestamp == "close":
        idx = idx - bar_length
    elif timestamp != "open":
        raise ValueError("timestamp must be 'open' or 'close'")
    df.index = idx.rename("ts")
    missing = [c for c in ("open", "high", "low", "close") if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if "volume" not in df.columns:
        df["volume"] = np.nan
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def validate(df: pd.DataFrame, source: str = "unknown", instrument: Instrument = MNQ,
             bar_length: timedelta = timedelta(minutes=1), stale_bars: int = 30,
             check_gaps: bool = True) -> tuple[pd.DataFrame, DataQualityReport]:
    rep = DataQualityReport(source, len(df), 0, None, None)
    if not df.index.is_monotonic_increasing:
        rep.was_unsorted = True
        df = df.sort_index(kind="stable")
    dup = df.index.duplicated(keep="first")
    rep.duplicates = int(dup.sum())
    df = df[~dup]
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    nonpos = (np.minimum.reduce([o, h, l, c]) <= 0) | ~np.isfinite(np.c_[o, h, l, c]).all(axis=1)
    incons = (h < np.maximum(o, c)) | (l > np.minimum(o, c)) | (h < l)
    t = instrument.tick_size
    off = np.zeros(len(df), dtype=bool)
    for x in (o, h, l, c):
        with np.errstate(invalid="ignore"):
            off |= np.abs(x / t - np.round(x / t)) > 1e-6
    rep.non_positive, rep.invalid_ohlc = int(nonpos.sum()), int((incons & ~nonpos).sum())
    rep.off_grid = int((off & ~nonpos & ~incons).sum())
    df = df[~(nonpos | incons | off)]
    rep.rows_clean = len(df)
    if len(df):
        rep.start, rep.end = df.index[0].isoformat(), df.index[-1].isoformat()
    if check_gaps and len(df) > 1:
        idx = df.index
        d = idx[1:] - idx[:-1]
        for i in np.flatnonzero(d > bar_length):
            a, b = idx[i], idx[i + 1]
            # count expected open-market bars strictly between a and b
            rng = pd.date_range(a + bar_length, b - bar_length, freq=bar_length)
            miss = sum(1 for ts in rng if is_market_open((ts + bar_length).to_pydatetime())
                       and is_market_open(ts.to_pydatetime()))
            if miss:
                rep.gaps.append({"after": a.isoformat(), "before": b.isoformat(), "missing_bars": miss})
                rep.missing_open_bars += miss
    if len(df) >= stale_bars:
        flat = (df["high"] == df["low"]).to_numpy() & (df["close"].diff() == 0).to_numpy()
        run = 0
        for i, f in enumerate(flat):
            run = run + 1 if f else 0
            if run == stale_bars:
                rep.stale_runs.append({"from": df.index[i - stale_bars + 1].isoformat(), "bars": stale_bars})
    return df, rep


def load_bars(path: str | Path, tz: str = "UTC", timestamp: str = "open",
              instrument: Instrument = MNQ, **kw) -> tuple[pd.DataFrame, DataQualityReport]:
    path = Path(path)
    df = normalize(_read(path), tz, timestamp)
    df, rep = validate(df, str(path), instrument, **kw)
    df.attrs["source"] = str(path)
    rep.timestamp_convention = timestamp
    return df, rep


def back_adjust(contracts: list[tuple[str, pd.DataFrame]], roll_times: list[pd.Timestamp]) -> pd.DataFrame:
    """Panama (additive) back-adjustment for a continuous series.

    contracts: [(symbol, bars), ...] oldest first; roll_times[i] = switch from contract i to i+1.
    The offset at each roll is new_close - old_close at the last bar BOTH contracts traded at or
    before the roll time (requires overlapping data; raises otherwise — never guessed).
    Prices of older contracts are shifted so the series is continuous; returns are preserved,
    absolute levels of old data are not (do not use adjusted prices for % calculations far back).
    """
    if len(roll_times) != len(contracts) - 1:
        raise ValueError("need one roll time per contract switch")
    pieces, offsets = [], [0.0] * len(contracts)
    for i in range(len(contracts) - 2, -1, -1):
        (_, old), (_, new) = contracts[i], contracts[i + 1]
        rt = roll_times[i]
        common = old.index.intersection(new.index)
        common = common[common <= rt]
        if len(common) == 0:
            raise ValueError(f"no overlapping bars for roll at {rt}")
        ts = common[-1]
        offsets[i] = offsets[i + 1] + float(new.at[ts, "close"] - old.at[ts, "close"])
    for i, (sym, bars) in enumerate(contracts):
        lo = roll_times[i - 1] if i > 0 else None
        hi = roll_times[i] if i < len(roll_times) else None
        part = bars
        if lo is not None:
            part = part[part.index > lo]
        if hi is not None:
            part = part[part.index <= hi]
        part = part.copy()
        for k in ("open", "high", "low", "close"):
            part[k] = part[k] + offsets[i]
        part["contract"] = sym
        pieces.append(part)
    out = pd.concat(pieces)
    out.attrs["adjustment"] = "panama"
    return out
