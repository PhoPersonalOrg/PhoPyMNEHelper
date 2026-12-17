from __future__ import annotations

import logging
import re
import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import polars as pl

from phopylslhelper.datetime_helpers import DISPLAY_TIMEZONE

logger = logging.getLogger(__name__)

IOGRAPH_SQLITE_FILENAME = "iograph_mouse.sqlite"
_MASTER_COLUMNS = ["session_index", "sample_time", "time", "x", "y", "source_file_name", "parsed_filename_dt_start", "parsed_filename_dt_end"]
_SQLITE_MERGE_TOLERANCE_NS = 1_000_000

_IOGRAPH_FILENAME_ABSOLUTE_RE = re.compile(
    r"(\d{4}-\d{2}-\d{2})_(\d{2})-(\d{2})-(\d{2})_(\d+(?:\.\d+)?)h",
    re.IGNORECASE,
)
_IOGRAPH_FILENAME_TIME_RANGE_RE = re.compile(r"\(from\s+(\d{1,2})-(\d{2})\s+to\s+(\d{1,2})-(\d{2})\)", re.IGNORECASE)
_IOGRAPH_FILENAME_TIME_RANGE_DATED_RE = re.compile(r"\(from\s+(\d{1,2})-(\d{2})\s+([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?)\s+to\s+(\d{1,2})-(\d{2})\s+([A-Za-z]+\s+\d{1,2}(?:st|nd|rd|th)?)\)", re.IGNORECASE)


class IOGraphProcessor:
    """ 

    """
    all_psychometric_detail_cols = ["backtrack_severity", "impairment_metric", "grab_failed_event"]


    def __init__(self, *, directory: Optional[Path] = None, file_table_df: Optional[pd.DataFrame] = None, master_df: Optional[pd.DataFrame] = None, recursive: bool = False, drop_na_coords: bool = True):
        self.directory = Path(directory).resolve() if directory is not None else None
        self.recursive = bool(recursive)
        self.drop_na_coords = bool(drop_na_coords)
        self.file_table_df = file_table_df.copy() if file_table_df is not None else pd.DataFrame()
        if master_df is None and (not self.file_table_df.empty):
            computed_master_df, _ = self.build_master_df(self.file_table_df, output_csv=None, drop_na_coords=self.drop_na_coords)
            self.master_df = computed_master_df
        elif master_df is not None:
            self.master_df = master_df.copy()
        else:
            self.master_df = pd.DataFrame(
                columns=[
                    "session_index",
                    "sample_time",
                    "time",
                    "x",
                    "y",
                    "source_file_name",
                    "parsed_filename_dt_start",
                    "parsed_filename_dt_end",
                ]
            )


    @classmethod
    def from_directory(cls, directory: Path, *, recursive: bool = False, drop_na_coords: bool = True) -> "IOGraphProcessor":
        file_table_df, _ = cls.scan_csv_directory(directory, output_csv=None, recursive=recursive)
        master_df, _ = cls.build_master_df(file_table_df, output_csv=None, drop_na_coords=drop_na_coords)
        sqlite_path = Path(directory) / IOGRAPH_SQLITE_FILENAME
        if sqlite_path.is_file():
            sqlite_master = cls.read_sqlite_master(sqlite_path, drop_na_coords=drop_na_coords)
            master_df = cls._merge_sqlite_master(master_df, sqlite_master)
        return cls(
            directory=directory,
            file_table_df=file_table_df,
            master_df=master_df,
            recursive=recursive,
            drop_na_coords=drop_na_coords,
        )


    @classmethod
    def from_sqlite(cls, path: Path, *, drop_na_coords: bool = True) -> "IOGraphProcessor":
        path = Path(path)
        master_df = cls.read_sqlite_master(path, drop_na_coords=drop_na_coords)
        return cls(directory=path.parent, master_df=master_df, drop_na_coords=drop_na_coords)


    @classmethod
    def read_sqlite_master(cls, path: Path, *, t_start_us: Optional[int] = None, t_end_us: Optional[int] = None, drop_na_coords: bool = True) -> pd.DataFrame:
        """Read ``iograph_mouse.sqlite`` into the CSV master frame. ``sample_time`` is naive local wall time."""
        path = Path(path)
        if not path.is_file():
            return cls._empty_master_df()
        where_sql, params = cls._sqlite_bounds_clause(t_start_us=t_start_us, t_end_us=t_end_us, drop_na_coords=drop_na_coords)
        sql = (
            "SELECT samples.session_id, samples.t_wall_us, samples.t_mono_us, samples.x, samples.y, "
            "sessions.started_at_us, sessions.ended_at_us "
            "FROM samples JOIN sessions ON sessions.session_id = samples.session_id"
            f"{where_sql} ORDER BY samples.t_wall_us ASC, samples.rowid ASC"
        )
        conn = cls._connect_sqlite_readonly(path)
        try:
            frame = pd.read_sql_query(sql, conn, params=params)
        finally:
            conn.close()
        if frame.empty:
            return cls._empty_master_df()
        sample_time = cls._wall_us_to_local_naive(frame["t_wall_us"])
        sample_min = frame.groupby("session_id")["t_wall_us"].transform("min")
        sample_max = frame.groupby("session_id")["t_wall_us"].transform("max")
        started = pd.to_numeric(frame["started_at_us"], errors="coerce")
        ended = pd.to_numeric(frame["ended_at_us"], errors="coerce")
        start_us = started.where(started.notna() & (started > 0), sample_min)
        end_us = ended.where(ended.notna() & (ended > 0), sample_max)
        source_name = path.name
        return pd.DataFrame(
            {
                "session_index": pd.to_numeric(frame["session_id"], errors="coerce").fillna(0).astype("int64"),
                "sample_time": sample_time,
                "time": (pd.to_numeric(frame["t_mono_us"], errors="coerce").fillna(0).astype("int64") // 1000),
                "x": pd.to_numeric(frame["x"], errors="coerce"),
                "y": pd.to_numeric(frame["y"], errors="coerce"),
                "source_file_name": frame["session_id"].map(lambda session_id: f"{source_name}#session_{int(session_id)}"),
                "parsed_filename_dt_start": cls._wall_us_to_local_naive(start_us),
                "parsed_filename_dt_end": cls._wall_us_to_local_naive(end_us),
            }
        )


    @classmethod
    def sqlite_detail_df(cls, path: Path, *, t_start_us: Optional[int] = None, t_end_us: Optional[int] = None) -> pd.DataFrame:
        """Read coordinate samples as ``t,x,y`` with ``t`` in true Unix seconds."""
        path = Path(path)
        empty = pd.DataFrame(columns=["t", "x", "y"])
        if not path.is_file():
            return cls.ensure_kinematics_on_detail_df(empty)
        where_sql, params = cls._sqlite_bounds_clause(t_start_us=t_start_us, t_end_us=t_end_us, drop_na_coords=True)
        sql = f"SELECT samples.t_wall_us, samples.x, samples.y FROM samples{where_sql} ORDER BY samples.t_wall_us ASC, samples.rowid ASC"
        conn = cls._connect_sqlite_readonly(path)
        try:
            frame = pd.read_sql_query(sql, conn, params=params)
        finally:
            conn.close()
        if frame.empty:
            return cls.ensure_kinematics_on_detail_df(empty)
        detail = pd.DataFrame(
            {
                "t": pd.to_numeric(frame["t_wall_us"], errors="coerce").to_numpy(dtype=float) / 1_000_000.0,
                "x": pd.to_numeric(frame["x"], errors="coerce").to_numpy(dtype=float),
                "y": pd.to_numeric(frame["y"], errors="coerce").to_numpy(dtype=float),
            }
        )
        return cls.ensure_kinematics_on_detail_df(detail)


    @classmethod
    def _empty_master_df(cls) -> pd.DataFrame:
        return pd.DataFrame(columns=_MASTER_COLUMNS)


    @classmethod
    def _connect_sqlite_readonly(cls, path: Path) -> sqlite3.Connection:
        resolved = Path(path).resolve()
        conn = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)
        conn.execute("PRAGMA query_only = ON")
        return conn


    @classmethod
    def _sqlite_bounds_clause(cls, *, t_start_us: Optional[int], t_end_us: Optional[int], drop_na_coords: bool) -> tuple[str, list]:
        where: list[str] = []
        params: list[int] = []
        if drop_na_coords:
            where.append("samples.x IS NOT NULL AND samples.y IS NOT NULL")
        if t_start_us is not None:
            where.append("samples.t_wall_us >= ?")
            params.append(int(t_start_us))
        if t_end_us is not None:
            where.append("samples.t_wall_us < ?")
            params.append(int(t_end_us))
        if not where:
            return "", params
        return " WHERE " + " AND ".join(where), params


    @classmethod
    def _wall_us_to_local_naive(cls, wall_us: pd.Series) -> pd.Series:
        numeric = pd.to_numeric(wall_us, errors="coerce")
        utc = pd.to_datetime(numeric, unit="us", utc=True)
        return pd.Series(utc.dt.tz_convert(DISPLAY_TIMEZONE).dt.tz_localize(None), index=getattr(wall_us, "index", None))


    @classmethod
    def _merge_sqlite_master(cls, csv_master: pd.DataFrame, sqlite_master: pd.DataFrame) -> pd.DataFrame:
        """Keep SQLite samples and drop CSV samples within 1 ms of a SQLite ``sample_time``."""
        if sqlite_master is None or len(sqlite_master) == 0:
            return csv_master
        sqlite_master = sqlite_master.copy()
        if csv_master is None or len(csv_master) == 0:
            return sqlite_master.reset_index(drop=True)
        csv_ids = pd.to_numeric(csv_master["session_index"], errors="coerce")
        csv_max = csv_ids.max()
        offset = int(csv_max) + 1 if pd.notna(csv_max) else 0
        sqlite_master["session_index"] = pd.to_numeric(sqlite_master["session_index"], errors="coerce").fillna(0).astype("int64") + int(offset)
        sqlite_ns = pd.to_datetime(sqlite_master["sample_time"]).astype("int64").to_numpy(dtype=np.float64, na_value=np.nan)
        csv_ns = pd.to_datetime(csv_master["sample_time"]).astype("int64").to_numpy(dtype=np.float64, na_value=np.nan)
        sorted_ns = np.sort(sqlite_ns[np.isfinite(sqlite_ns)])
        if sorted_ns.size == 0:
            merged = pd.concat([sqlite_master, csv_master], ignore_index=True)
            return merged.sort_values("sample_time", kind="stable").reset_index(drop=True)
        idx = np.searchsorted(sorted_ns, np.nan_to_num(csv_ns, nan=0.0))
        left = np.clip(idx - 1, 0, len(sorted_ns) - 1)
        right = np.clip(idx, 0, len(sorted_ns) - 1)
        nearest = np.minimum(np.abs(csv_ns - sorted_ns[left]), np.abs(csv_ns - sorted_ns[right]))
        within = np.isfinite(csv_ns) & (nearest <= _SQLITE_MERGE_TOLERANCE_NS)
        kept_csv = csv_master.loc[~within]
        merged = pd.concat([sqlite_master, kept_csv], ignore_index=True)
        return merged.sort_values("sample_time", kind="stable").reset_index(drop=True)


    @property
    def detail_df(self) -> pd.DataFrame:
        return self.master_df_to_detail_df(self.master_df)

    @property
    def intervals_df(self) -> pd.DataFrame:
        return self.master_df_to_intervals_df(self.master_df)

    def save_file_table_csv(self, output_csv: Path) -> Path:
        out_path = Path(output_csv).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.file_table_df.to_csv(out_path, index=False)
        return out_path

    def save_master_csv(self, output_csv: Path) -> Path:
        out_path = Path(output_csv).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.master_df.to_csv(out_path, index=False)
        return out_path

    @classmethod
    def _parsed_filename_dt_range(cls, file_name: str, modified_datetime: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
        def _subfn_parse_iograph_day_label(day_label: str, year: int) -> pd.Timestamp:
            cleaned = re.sub(r"(\d+)(st|nd|rd|th)\b", r"\1", day_label.strip(), flags=re.IGNORECASE)
            return pd.to_datetime(f"{cleaned} {year}", format="%b %d %Y")

        absolute_match = _IOGRAPH_FILENAME_ABSOLUTE_RE.search(file_name)
        if absolute_match is not None:
            date_part, hour, minute, second, duration_h = absolute_match.groups()
            dt_start = pd.Timestamp(f"{date_part} {hour}:{minute}:{second}")
            dt_end = dt_start + pd.Timedelta(hours=float(duration_h))
            return dt_start, dt_end

        if pd.isna(modified_datetime):
            return pd.NaT, pd.NaT
        year = pd.Timestamp(modified_datetime).year
        dated_match = _IOGRAPH_FILENAME_TIME_RANGE_DATED_RE.search(file_name)
        if dated_match is not None:
            start_h, start_m, start_day, end_h, end_m, end_day = dated_match.groups()
            day_start, day_end = _subfn_parse_iograph_day_label(start_day, year), _subfn_parse_iograph_day_label(end_day, year)
            if day_end.normalize() < day_start.normalize():
                day_end = _subfn_parse_iograph_day_label(end_day, year + 1)
            dt_start = day_start + pd.Timedelta(hours=int(start_h), minutes=int(start_m))
            dt_end = day_end + pd.Timedelta(hours=int(end_h), minutes=int(end_m))
            return dt_start, dt_end
        match = _IOGRAPH_FILENAME_TIME_RANGE_RE.search(file_name)
        if match is None:
            return pd.NaT, pd.NaT
        start_h, start_m, end_h, end_m = (int(match.group(i)) for i in range(1, 5))
        base_date = pd.Timestamp(modified_datetime).normalize()
        dt_start = base_date + pd.Timedelta(hours=start_h, minutes=start_m)
        dt_end = base_date + pd.Timedelta(hours=end_h, minutes=end_m)
        if dt_end < dt_start:
            dt_end += pd.Timedelta(days=1)
        return dt_start, dt_end

    @classmethod
    def _parsed_filename_dt_ranges_vectorized(cls, results_df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized filename datetime parsing for scan_csv_directory."""
        starts = pd.Series(pd.NaT, index=results_df.index, dtype="datetime64[ns]")
        ends = pd.Series(pd.NaT, index=results_df.index, dtype="datetime64[ns]")
        if results_df.empty:
            return pd.DataFrame({"parsed_filename_dt_start": starts, "parsed_filename_dt_end": ends})

        absolute_extracted = results_df["file_name"].str.extract(_IOGRAPH_FILENAME_ABSOLUTE_RE)
        absolute_valid = absolute_extracted[0].notna()
        if absolute_valid.any():
            absolute_idx = absolute_extracted.index[absolute_valid]
            date_part = absolute_extracted.loc[absolute_valid, 0]
            hour = absolute_extracted.loc[absolute_valid, 1]
            minute = absolute_extracted.loc[absolute_valid, 2]
            second = absolute_extracted.loc[absolute_valid, 3]
            duration_h = absolute_extracted.loc[absolute_valid, 4].astype(float)
            dt_start = pd.to_datetime(
                date_part + " " + hour + ":" + minute + ":" + second,
                format="%Y-%m-%d %H:%M:%S",
            )
            dt_end = dt_start + pd.to_timedelta(duration_h, unit="h")
            starts.loc[absolute_idx] = dt_start.values
            ends.loc[absolute_idx] = dt_end.values

        valid_mod = results_df["modified_datetime"].notna()
        dated_mask = results_df["file_name"].apply(_IOGRAPH_FILENAME_TIME_RANGE_DATED_RE.search).notna() & valid_mod & starts.isna()
        if dated_mask.any():
            for idx in results_df.index[dated_mask]:
                dt_start, dt_end = cls._parsed_filename_dt_range(
                    results_df.at[idx, "file_name"],
                    results_df.at[idx, "modified_datetime"],
                )
                starts.at[idx] = dt_start
                ends.at[idx] = dt_end

        remaining = valid_mod & starts.isna()
        if remaining.any():
            extracted = results_df.loc[remaining, "file_name"].str.extract(_IOGRAPH_FILENAME_TIME_RANGE_RE)
            simple_valid = extracted[0].notna()
            if simple_valid.any():
                simple_idx = extracted.index[simple_valid]
                start_h = extracted.loc[simple_valid, 0].astype(int)
                start_m = extracted.loc[simple_valid, 1].astype(int)
                end_h = extracted.loc[simple_valid, 2].astype(int)
                end_m = extracted.loc[simple_valid, 3].astype(int)
                base_date = results_df.loc[simple_idx, "modified_datetime"].dt.normalize()
                dt_start = base_date + pd.to_timedelta(start_h, unit="h") + pd.to_timedelta(start_m, unit="m")
                dt_end = base_date + pd.to_timedelta(end_h, unit="h") + pd.to_timedelta(end_m, unit="m")
                rollover = dt_end < dt_start
                dt_end = dt_end.where(~rollover, dt_end + pd.Timedelta(days=1))
                starts.loc[simple_idx] = dt_start.values
                ends.loc[simple_idx] = dt_end.values

        return pd.DataFrame({"parsed_filename_dt_start": starts, "parsed_filename_dt_end": ends})


    @classmethod
    def scan_csv_directory(cls, directory: Path, output_csv: Path | None = None, *, recursive: bool = False) -> tuple[pd.DataFrame, Path | None]:
        root, out_path = Path(directory).resolve(), (Path(output_csv).resolve() if output_csv is not None else None)
        pattern = "**/*.csv" if recursive else "*.csv"
        records = []
        for p in sorted(root.glob(pattern)):
            if not p.is_file() or (out_path is not None and p.resolve() == out_path):
                continue
            st = p.stat()
            modified_local = pd.to_datetime(st.st_mtime, unit="s", utc=True).tz_convert(DISPLAY_TIMEZONE).tz_localize(None)
            created_local = pd.to_datetime(st.st_ctime, unit="s", utc=True).tz_convert(DISPLAY_TIMEZONE).tz_localize(None)
            records.append({"file_path": str(p.resolve()), "file_name": p.name, "created_datetime": created_local, "modified_datetime": modified_local, "size_bytes": st.st_size})
        results_df = pd.DataFrame(records)
        if not results_df.empty:
            parsed = cls._parsed_filename_dt_ranges_vectorized(results_df)
            results_df = pd.concat([results_df, parsed], axis=1)
        else:
            results_df["parsed_filename_dt_start"] = pd.Series(dtype="datetime64[ns]")
            results_df["parsed_filename_dt_end"] = pd.Series(dtype="datetime64[ns]")
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            results_df.to_csv(out_path, index=False)
        return results_df, out_path


    @classmethod
    def build_master_df(cls, file_table_df: pd.DataFrame, output_csv: Path | None = None, *, drop_na_coords: bool = True) -> tuple[pd.DataFrame, Path | None]:
        """ build the complete dataframe with all non-duplicate entries
        """
        def _subfn_intervals_overlap(start_a: pd.Timestamp, end_a: pd.Timestamp, start_b: pd.Timestamp, end_b: pd.Timestamp) -> bool:
            return start_a < end_b and start_b < end_a

        def _subfn_drop_shorter_absolute_same_start(session_table: pd.DataFrame) -> pd.DataFrame:
            """Keep only the longest absolute-format export per exact parsed start.

            Absolute names encode a reliable same-instance start stamp; later saves are supersets.
            Legacy from-to names are left unchanged.
            """
            if session_table.empty:
                return session_table
            name_col = "file_name" if "file_name" in session_table.columns else None
            if name_col is None:
                names = session_table["file_path"].map(lambda p: Path(p).name)
            else:
                names = session_table[name_col].astype(str)
            is_absolute = names.map(lambda n: _IOGRAPH_FILENAME_ABSOLUTE_RE.search(n) is not None)
            if not bool(is_absolute.any()):
                return session_table
            absolute_rows = session_table.loc[is_absolute].copy()
            legacy_rows = session_table.loc[~is_absolute].copy()
            for col in ("size_bytes", "modified_datetime"):
                if col not in absolute_rows.columns:
                    absolute_rows[col] = 0 if col == "size_bytes" else pd.NaT
            ## END for col in ("size_bytes", "modified_datetime")...

            absolute_rows = absolute_rows.sort_values(
                ["parsed_filename_dt_start", "parsed_filename_dt_end", "size_bytes", "modified_datetime"],
                ascending=[True, False, False, False],
                kind="stable",
            )
            kept_absolute = absolute_rows.drop_duplicates(subset=["parsed_filename_dt_start"], keep="first")
            dropped = absolute_rows.loc[~absolute_rows.index.isin(kept_absolute.index)]
            if not dropped.empty:
                dropped_names = dropped[name_col].tolist() if name_col is not None else [Path(p).name for p in dropped["file_path"]]
                kept_names = kept_absolute[name_col].tolist() if name_col is not None else [Path(p).name for p in kept_absolute["file_path"]]
                logger.info(
                    "Dropped %s shorter absolute same-start export(s) in favor of longest: dropped=%s kept=%s",
                    len(dropped_names),
                    ", ".join(dropped_names),
                    ", ".join(kept_names),
                )
            return pd.concat([kept_absolute, legacy_rows], axis=0, ignore_index=True)


        def _subfn_assign_session_groups(session_table: pd.DataFrame) -> pd.DataFrame:
            """Merge files whose filename intervals overlap; rank by earliest snapshot for dedupe.

            Absolute same-start supersets are removed upstream. Remaining overlaps (typically
            legacy from-to names) keep data from the earliest/shorter export on duplicate sample_time.
            """

            n = len(session_table)
            parent = list(range(n))

            def find(i: int) -> int:
                while parent[i] != i:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i

            def union(i: int, j: int) -> None:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri

            starts = session_table["parsed_filename_dt_start"].values
            ends = session_table["parsed_filename_dt_end"].values
            for i in range(n):
                for j in range(i + 1, n):
                    if _subfn_intervals_overlap(starts[i], ends[i], starts[j], ends[j]):
                        union(i, j)
            session_table = session_table.copy()
            session_table["_merge_root"] = [find(i) for i in range(n)]
            group_starts = session_table.groupby("_merge_root")["parsed_filename_dt_start"].min()
            root_to_session = {root: idx for idx, root in enumerate(group_starts.sort_values(kind="stable").index)}
            session_table["session_index"] = session_table["_merge_root"].map(root_to_session)
            rank_cols = ["parsed_filename_dt_end", "parsed_filename_dt_start", "modified_datetime", "size_bytes"]
            for col in rank_cols:
                if col not in session_table.columns:
                    session_table[col] = pd.NaT if col != "size_bytes" else 0
            session_table = session_table.sort_values(["session_index"] + rank_cols, kind="stable")
            session_table["file_rank_in_session"] = session_table.groupby("session_index", sort=False).cumcount()
            for sess_idx, grp in session_table.groupby("session_index", sort=True):
                if len(grp) > 1:
                    ordered = grp.sort_values(rank_cols, kind="stable")
                    names = ordered["file_name"].tolist() if "file_name" in ordered.columns else [Path(p).name for p in ordered["file_path"]]
                    logger.info("Merged %s files into session %s: %s", len(grp), sess_idx, ", ".join(names))
            return session_table.drop(columns=["_merge_root"])

        # ==================================================================================================================================================================================================================================================================================== #
        # BEGIN FUNCTION BODY                                                                                                                                                                                                                                                                  #
        # ==================================================================================================================================================================================================================================================================================== #
        required_cols = ["file_path", "parsed_filename_dt_start", "parsed_filename_dt_end"]
        missing_cols = [c for c in required_cols if c not in file_table_df.columns]
        if missing_cols:
            raise ValueError(f"file_table_df missing required columns: {missing_cols}")
        session_table = file_table_df.dropna(subset=["parsed_filename_dt_end"]).copy()
        session_table["parsed_filename_dt_start"] = pd.to_datetime(session_table["parsed_filename_dt_start"])
        session_table["parsed_filename_dt_end"] = pd.to_datetime(session_table["parsed_filename_dt_end"])
        session_table = session_table.sort_values("parsed_filename_dt_start", kind="stable").reset_index(drop=True)
        session_table = _subfn_drop_shorter_absolute_same_start(session_table)
        session_table = _subfn_assign_session_groups(session_table)
        parts: list[pl.DataFrame] = []
        skipped_empty = 0
        for row in session_table.itertuples(index=False):
            try:
                df_pl = pl.read_csv(row.file_path)
            except Exception:
                logger.warning("Failed to read IOGraph CSV: %s", row.file_path)
                continue
            if drop_na_coords:
                df_pl = df_pl.filter(pl.col("x").is_not_null() & pl.col("y").is_not_null())
            if df_pl.is_empty():
                skipped_empty += 1
                continue
            time_vals = df_pl.get_column("time").to_numpy()
            source_file_name = getattr(row, "file_name", None) or Path(row.file_path).name
            if _IOGRAPH_FILENAME_ABSOLUTE_RE.search(source_file_name) is not None:
                dt_start = pd.Timestamp(row.parsed_filename_dt_start)
                sample_times = dt_start + pd.to_timedelta(time_vals, unit="ms")
            else:
                t_max = df_pl.select(pl.col("time").max()).item()
                dt_end = pd.Timestamp(row.parsed_filename_dt_end)
                sample_times = dt_end - pd.to_timedelta(t_max - time_vals, unit="ms")
            df_pl = df_pl.select(["time", "x", "y"]).with_columns(
                pl.Series("sample_time", sample_times),
                pl.lit(int(row.session_index)).alias("session_index"),
                pl.lit(int(row.file_rank_in_session)).alias("file_rank_in_session"),
                pl.lit(source_file_name).alias("source_file_name"),
                pl.lit(row.parsed_filename_dt_start).alias("parsed_filename_dt_start"),
                pl.lit(row.parsed_filename_dt_end).alias("parsed_filename_dt_end"),
            )
            parts.append(df_pl)
        if skipped_empty:
            logger.info("Skipped %s session(s) with no valid coordinates after drop_na_coords.", skipped_empty)
        master_cols = ["session_index", "sample_time", "time", "x", "y", "source_file_name", "parsed_filename_dt_start", "parsed_filename_dt_end"]
        if parts:
            master_pl = (
                pl.concat(parts)
                .sort(["session_index", "file_rank_in_session", "sample_time"])
                .unique(subset=["session_index", "sample_time"], keep="first")
                .drop("file_rank_in_session")
                .sort("sample_time")
            )
            master_df = master_pl.to_pandas()
        else:
            master_df = pd.DataFrame(columns=master_cols)
        out_path = Path(output_csv).resolve() if output_csv is not None else None
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            master_df.to_csv(out_path, index=False)
        return master_df, out_path


    @classmethod
    def master_df_to_detail_df(cls, master_df: pd.DataFrame) -> pd.DataFrame:
        present_psychometric_cols = [c for c in cls.all_psychometric_detail_cols if c in master_df.columns]
        kinematics_cols = ["speed", "jerk"]
        base_cols = ["t", "x", "y", "session_index", "source_file_name"]
        if master_df.empty:
            return pd.DataFrame(columns=[*base_cols, *present_psychometric_cols, *kinematics_cols])
        take_cols = ["sample_time", "x", "y", "session_index", "source_file_name", *present_psychometric_cols]
        detail_df = master_df[take_cols].copy()
        detail_df["t"] = (
            pl.from_pandas(detail_df[["sample_time"]], include_index=False)
            .select(pl.col("sample_time").cast(pl.Datetime).dt.timestamp("us") / 1_000_000.0)
            .to_series()
            .to_numpy()
        )
        detail_df = detail_df.drop(columns=["sample_time"]).sort_values("t", kind="stable").reset_index(drop=True)
        detail_df = detail_df[[*base_cols, *present_psychometric_cols]]
        return cls.ensure_kinematics_on_detail_df(detail_df)

    @classmethod
    def compute_2d_speed_jerk(cls, detail_df: pd.DataFrame) -> pd.DataFrame:
        """Compute per-sample 2D speed and jerk from a detail dataframe (`t`, `x`, `y`).

        speed = sqrt(dx^2 + dy^2) with dx/dy = np.diff(..., prepend=first) so index 0 is 0.
        jerk = 2nd-order difference of speed (np.diff(speed, n=2)), padded with two leading zeros.

        Returns an index-aligned DataFrame with columns ``['speed', 'jerk']``.
        """
        out_cols = ["speed", "jerk"]
        if detail_df is None or detail_df.empty or not {"x", "y"}.issubset(detail_df.columns):
            return pd.DataFrame(columns=out_cols)

        n = len(detail_df)
        if n < 1:
            return pd.DataFrame(columns=out_cols, index=detail_df.index)

        x = pd.to_numeric(detail_df["x"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(detail_df["y"], errors="coerce").to_numpy(dtype=float)
        dx = np.diff(x, prepend=x[0])
        dy = np.diff(y, prepend=y[0])
        speed = np.sqrt(dx**2 + dy**2)

        jerk = np.zeros(n, dtype=float)
        if n >= 3:
            jerk[2:] = np.diff(speed, n=2)

        return pd.DataFrame({"speed": speed, "jerk": jerk}, index=detail_df.index)


    @classmethod
    def ensure_kinematics_on_detail_df(cls, detail_df: Optional[pd.DataFrame]) -> pd.DataFrame:
        """Ensure ``speed``/``jerk`` columns exist on a detail dataframe (copy when adding)."""
        if detail_df is None:
            return pd.DataFrame(columns=["t", "x", "y", "speed", "jerk"])
        if not isinstance(detail_df, pd.DataFrame):
            return detail_df
        if detail_df.empty:
            out = detail_df.copy()
            for col in ("speed", "jerk"):
                if col not in out.columns:
                    out[col] = pd.Series(dtype=float)
            return out
        if "speed" in detail_df.columns and "jerk" in detail_df.columns:
            return detail_df
        if not {"x", "y"}.issubset(detail_df.columns):
            return detail_df
        kin_df = cls.compute_2d_speed_jerk(detail_df)
        if kin_df.empty:
            return detail_df
        out = detail_df.copy()
        out["speed"] = kin_df["speed"].to_numpy(dtype=float, copy=False)
        out["jerk"] = kin_df["jerk"].to_numpy(dtype=float, copy=False)
        return out


    @classmethod
    def compute_psychomotor_metrics(cls, detail_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Compute psychomotor metrics from a detail dataframe (`t`, `x`, `y`).

        new_cols_df, intervals_df = IOGraphProcessor.compute_psychomotor_metrics(detail_df=self.detail_df)

        Vectorized implementation: prefix sums plus ``np.searchsorted`` replace the
        original nested Python loops so cost is ~O(n log n) instead of O(n * window),
        with no per-row ``df.loc`` scalar access. Behavior matches the original for a
        ``t``-sorted ``detail_df`` (as produced by ``master_df_to_detail_df``).
        """
        detail_cols = ["t", *cls.all_psychometric_detail_cols] # ["backtrack_severity", "impairment_metric", "grab_failed_event"]
        interval_cols = ["t_start", "t_duration", *cls.all_psychometric_detail_cols] # ["backtrack_severity", "impairment_metric", "grab_failed_event"]
        if detail_df.empty or len(detail_df) < 2:
            return pd.DataFrame(columns=detail_cols), pd.DataFrame(columns=interval_cols)

        t = detail_df["t"].to_numpy(dtype=float)
        x = detail_df["x"].to_numpy(dtype=float)
        y = detail_df["y"].to_numpy(dtype=float)
        n = t.shape[0]

        # Per-step deltas (index 0 == 0.0, matching the original `.diff().fillna(0)`).
        dt = np.diff(t, prepend=t[0])
        dx = np.diff(x, prepend=x[0])
        dy = np.diff(y, prepend=y[0])
        dist = np.sqrt(dx**2 + dy**2)
        angle = np.arctan2(dy, dx)
        angle_diff = np.diff(angle, prepend=angle[0])
        angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi
        abs_adiff = np.abs(angle_diff)

        # Prefix sums over [0, k): sum(arr[a..b]) inclusive == prefix[b + 1] - prefix[a].
        # `dt >= 0` for t-sorted input keeps `p_dt` monotone so searchsorted is valid.
        p_dt = np.concatenate(([0.0], np.cumsum(dt)))
        p_dist = np.concatenate(([0.0], np.cumsum(dist)))
        p_grab = np.concatenate(([0], np.cumsum(abs_adiff > (np.pi / 2))))

        # Trigger indices: a "backtrack" is a sharp reversal; outer loop starts at i=1.
        triggers = np.nonzero(abs_adiff > (3 * np.pi / 4))[0]
        triggers = triggers[triggers >= 1]

        bs = np.zeros(n)
        im = np.zeros(n)
        gf = np.zeros(n)

        if triggers.size == 0:
            result_df = pd.DataFrame(
                {"t": t, "backtrack_severity": bs, "impairment_metric": im, "grab_failed_event": gf},
                index=detail_df.index,
            )
            return result_df, pd.DataFrame(columns=interval_cols)

        # Forward window per trigger: largest q with sum(dt[i..q-1]) <= 1.0.
        q_max = np.searchsorted(p_dt, p_dt[triggers] + 1.0, side="right") - 1
        backtrack_dur = p_dt[q_max] - p_dt[triggers]
        backtrack_dist = p_dist[q_max] - p_dist[triggers]
        end_idx = np.minimum(q_max, n - 1)

        # grab_fail_count: reversals > pi/2 among window indices (i, q_max - 1].
        gi1 = np.minimum(triggers + 1, n)
        grab_count = np.where(q_max >= triggers + 1, p_grab[q_max] - p_grab[gi1], 0)

        # Trajectory accumulated over non-trigger steps since the previous trigger
        # (index 0 acts as the initial boundary), which resets at every trigger.
        prev = np.empty_like(triggers)
        prev[0] = 0
        prev[1:] = triggers[:-1]
        traj_dist = p_dist[triggers] - p_dist[prev + 1]
        traj_dur = p_dt[triggers] - p_dt[prev + 1]

        recorded = (
            (backtrack_dur > 0)
            & (backtrack_dur < 1.0)
            & (traj_dist > 0)
            & (traj_dur > 0)
            & (backtrack_dist < traj_dist)
        )

        severity = np.zeros(triggers.shape[0])
        np.divide(backtrack_dist, traj_dist, out=severity, where=recorded)
        severity *= 100.0
        impairment = np.minimum(severity / 100.0, 1.0)
        grab_failed = np.where(grab_count >= 2, 1.0, 0.0)

        rec_pos = np.nonzero(recorded)[0]
        # Fill per-row columns in ascending trigger order so overlapping windows keep
        # the original "last writer wins" semantics.
        for k in rec_pos:
            i0 = triggers[k]
            e = end_idx[k] + 1
            bs[i0:e] = severity[k]
            im[i0:e] = impairment[k]
            gf[i0:e] = grab_failed[k]
        ## END for k in rec_pos...

        result_df = pd.DataFrame(
            {"t": t, "backtrack_severity": bs, "impairment_metric": im, "grab_failed_event": gf},
            index=detail_df.index,
        )

        if rec_pos.size == 0:
            intervals_df = pd.DataFrame(columns=interval_cols)
        else:
            intervals_df = pd.DataFrame(
                {
                    "t_start": t[triggers[rec_pos]],
                    "t_duration": backtrack_dur[rec_pos],
                    "backtrack_severity": severity[rec_pos],
                    "impairment_metric": impairment[rec_pos],
                    "grab_failed_event": grab_failed[rec_pos],
                }
            )

        return result_df, intervals_df


    @classmethod
    def master_df_to_intervals_df(cls, master_df: pd.DataFrame) -> pd.DataFrame:
        present_psychometric_cols = [c for c in cls.all_psychometric_detail_cols if c in master_df.columns]
        if master_df.empty:
            return pd.DataFrame(columns=["t_start", "t_duration", "session_index", "source_file_names", "parsed_filename_dt_start", "parsed_filename_dt_end", *present_psychometric_cols])
        import polars as pl
        df = pl.from_pandas(master_df)

        # Convert any potential string columns to datetime first to ensure safety
        for col_name in ["parsed_filename_dt_start", "parsed_filename_dt_end"]:
            if df.schema[col_name].base_type() != pl.Datetime:
                try:
                    df = df.with_columns(pl.col(col_name).str.to_datetime())
                except Exception:
                    try:
                        df = df.with_columns(pl.col(col_name).cast(pl.Datetime))
                    except Exception:
                        pass

        out = (
            df.group_by("session_index", maintain_order=False)
            .agg(
                pl.col("parsed_filename_dt_start").min().alias("parsed_filename_dt_start"),
                pl.col("parsed_filename_dt_end").max().alias("parsed_filename_dt_end"),
                pl.col("source_file_name").unique().sort().str.join(", ").alias("source_file_names"),
                *[pl.col(c).max().alias(c) for c in present_psychometric_cols]
            )
            .sort("session_index")
            .with_columns(
                # Use microseconds then divide to float seconds to match float(datetime_to_unix_timestamp)
                (pl.col("parsed_filename_dt_start").cast(pl.Datetime).dt.timestamp("us") / 1000000.0).alias("t_start"),
                (pl.col("parsed_filename_dt_end").cast(pl.Datetime).dt.timestamp("us") / 1000000.0).alias("t_end")
            )
            .with_columns(
                (pl.col("t_end") - pl.col("t_start")).alias("t_duration")
            )
            .select(
                "t_start",
                "t_duration",
                "session_index",
                "source_file_names",
                "parsed_filename_dt_start",
                "parsed_filename_dt_end",
                *present_psychometric_cols
            )
        )
        # Ensure proper output type for psychometric columns if any (converting them to float)
        out_pandas = out.to_pandas()
        for col in present_psychometric_cols:
            out_pandas[col] = out_pandas[col].astype(float)
        return out_pandas


    # ==================================================================================================================================================================================================================================================================================== #
    # Instance Methods                                                                                                                                                                                                                                                                     #
    # ==================================================================================================================================================================================================================================================================================== #
    def computing_psychomotor_metric_columns(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Compute psychomotor metrics from a detail dataframe (`t`, `x`, `y`).

        master_df, intervals_df = a_processor.computing_psychomotor_metric_columns()

        Vectorized implementation: prefix sums plus ``np.searchsorted`` replace the
        original nested Python loops so cost is ~O(n log n) instead of O(n * window),
        with no per-row ``df.loc`` scalar access. Behavior matches the original for a
        ``t``-sorted ``detail_df`` (as produced by ``master_df_to_detail_df``).
        """
        detail_cols = self.all_psychometric_detail_cols # ["backtrack_severity", "impairment_metric", "grab_failed_event"]

        new_cols_df, intervals_df = self.compute_psychomotor_metrics(detail_df=self.detail_df)
        ## add the columns to self
        assert len(self.master_df) == len(new_cols_df), f"len(self.master_df): {len(self.master_df)} != len(new_cols_df): {len(new_cols_df)}"
        self.master_df[detail_cols] = new_cols_df[detail_cols] ## add new columns to master_df
        return self.master_df, intervals_df




__all__ = ["IOGRAPH_SQLITE_FILENAME", "IOGraphProcessor"]
