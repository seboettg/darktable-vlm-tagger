"""Read-only access to darktable's library.db.

This module never writes to the database - resolving a folder or file to a
darktable image id is the only thing it is used for. All actual tagging
output goes through sidecar.py instead.
"""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

DEFAULT_LIBRARY_DIR = Path.home() / ".config" / "darktable"

# darktable packs star rating and reject state into images.flags.
_RATING_MASK = 0x7
_REJECTED_FLAG = 0x8


@dataclass(frozen=True)
class ImageFilter:
    """Criteria narrowing find_images(); None means "don't care"."""

    min_rating: int | None = None  # stars, 0-5
    max_rating: int | None = None
    taken_from: date | None = None  # capture day, inclusive
    taken_before: date | None = None  # capture day, exclusive

    @property
    def active(self) -> bool:
        return self != ImageFilter()


def parse_date_period(text: str) -> tuple[date, date]:
    """`YYYY`, `YYYY-MM` or `YYYY-MM-DD` as (first day, day after the last)."""
    for fmt in ("%Y", "%Y-%m", "%Y-%m-%d"):
        try:
            start = datetime.strptime(text, fmt).date()
        except ValueError:
            continue
        if fmt == "%Y":
            return start, date(start.year + 1, 1, 1)
        if fmt == "%Y-%m":
            # day 1 + 31 days always lands in the following month
            return start, (start + timedelta(days=31)).replace(day=1)
        return start, start + timedelta(days=1)
    raise ValueError(f"expected YYYY, YYYY-MM or YYYY-MM-DD, got {text!r}")


def _darktable_time(day: date) -> int:
    """images.datetime_taken is microseconds since 0001-01-01, in the
    camera's local time - so no timezone conversion applies here."""
    return (day - date(1, 1, 1)) // timedelta(microseconds=1)


@dataclass(frozen=True)
class ImageRecord:
    id: int | None  # darktable image id; None if the file was never imported
    path: Path  # absolute path to the RAW/JPEG file
    version: int  # darktable duplicate/version number, 0 for the base image
    write_timestamp: int | None  # unix epoch seconds, informational only
    group_id: int | None = None  # darktable's "same shot" group; == id for a
    # lone image, shared by RAW+JPEG siblings. None only for a file darktable
    # has never imported. Used by pairing.py to tag a RAW+JPEG shot once.

    @property
    def sidecar_path(self) -> Path:
        """darktable's on-disk sidecar naming: plain `<file>.xmp` for version
        0, but `<stem>_<NN><suffix>.xmp` for duplicates - e.g. version 1 of
        `photo.RAF` is `photo_01.RAF.xmp`, sharing the same physical RAW.
        Getting this wrong either overwrites the wrong duplicate's tags or
        renders with the wrong duplicate's development history."""
        if self.version == 0:
            return Path(f"{self.path}.xmp")
        return self.path.with_name(
            f"{self.path.stem}_{self.version:02d}{self.path.suffix}.xmp")


def _connect(library_dir: Path) -> sqlite3.Connection:
    db_path = library_dir / "library.db"
    if not db_path.exists():
        raise FileNotFoundError(f"no library.db found under {library_dir}")
    return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)


def find_images(library_dir: Path, folder: Path | None = None,
                 recursive: bool = False,
                 filters: ImageFilter = ImageFilter()) -> list[ImageRecord]:
    """Images darktable has imported from this exact folder (film roll), with
    `recursive` from every film roll at or below it, or without a folder from
    the whole library - in each case narrowed by `filters`.

    Files physically present in `folder` but never imported into this
    library are not returned - the caller falls back to a direct render for
    those, since there is no image id and thus no mipmap cache entry.

    A rating filter never matches rejected images, even though darktable
    keeps their former star count. Images without a capture time never match
    a date filter.

    The recursive match is a plain string prefix on `film_rolls.folder`, not
    LIKE: LIKE would treat `_`/`%` in folder names as wildcards and match
    ASCII case-insensitively. The trailing slash on the prefix keeps
    `/photos/2024` from also matching `/photos/2024-old`.
    """
    conditions, params = [], {}
    if folder is not None:
        folder = folder.resolve()
        conditions.append(
            "(film_rolls.folder = :folder OR (:recursive AND "
            "substr(film_rolls.folder, 1, length(:prefix)) = :prefix))")
        params.update(folder=str(folder), recursive=recursive,
                      prefix=str(folder).rstrip("/") + "/")
    if filters.min_rating is not None or filters.max_rating is not None:
        conditions.append(f"(images.flags & {_REJECTED_FLAG}) = 0")
    for value, name, condition in (
        (filters.min_rating, "min_rating",
         f"(images.flags & {_RATING_MASK}) >= :min_rating"),
        (filters.max_rating, "max_rating",
         f"(images.flags & {_RATING_MASK}) <= :max_rating"),
        (filters.taken_from and _darktable_time(filters.taken_from), "taken_from",
         "images.datetime_taken >= :taken_from"),
        (filters.taken_before and _darktable_time(filters.taken_before), "taken_before",
         "images.datetime_taken > 0 AND images.datetime_taken < :taken_before"),
    ):
        if value is not None:
            conditions.append(condition)
            params[name] = value

    where = " AND ".join(conditions) or "1"
    with closing(_connect(library_dir)) as conn:
        rows = conn.execute(
            f"""
            SELECT images.id, film_rolls.folder, images.filename, images.version,
                   images.write_timestamp, images.group_id
            FROM images
            JOIN film_rolls ON film_rolls.id = images.film_id
            WHERE {where}
            ORDER BY film_rolls.folder, images.filename, images.version
            """,
            params,
        ).fetchall()
    return [
        ImageRecord(id=row[0], path=Path(row[1]) / row[2], version=row[3],
                    write_timestamp=row[4], group_id=row[5])
        for row in rows
    ]


def image_for_id(library_dir: Path, image_id: int) -> ImageRecord | None:
    """Look up a single image by darktable's own image id - the only way to
    address a specific duplicate/version unambiguously (image_for_file can
    only ever resolve version 0). Used by the Lua/UI integration, which
    always has the exact id from the live selection. Returns None if this
    id doesn't exist in the library.
    """
    with closing(_connect(library_dir)) as conn:
        row = conn.execute(
            """
            SELECT images.filename, film_rolls.folder, images.version,
                   images.write_timestamp, images.group_id
            FROM images
            JOIN film_rolls ON film_rolls.id = images.film_id
            WHERE images.id = ?
            """,
            (image_id,),
        ).fetchone()
    if row is None:
        return None
    filename, folder, version, write_timestamp, group_id = row
    return ImageRecord(id=image_id, path=Path(folder) / filename,
                        version=version, write_timestamp=write_timestamp,
                        group_id=group_id)


def image_for_file(library_dir: Path, file_path: Path) -> ImageRecord:
    """Look up a single file; falls back to an id-less record if darktable
    has never imported it.

    If the file has duplicates/versions in darktable, this returns the base
    version (0) - a specific duplicate can only be addressed via --folder or filters,
    since a bare file path can't disambiguate between them.
    """
    file_path = file_path.resolve()
    with closing(_connect(library_dir)) as conn:
        row = conn.execute(
            """
            SELECT images.id, images.write_timestamp, images.group_id
            FROM images
            JOIN film_rolls ON film_rolls.id = images.film_id
            WHERE film_rolls.folder = ? AND images.filename = ? AND images.version = 0
            """,
            (str(file_path.parent), file_path.name),
        ).fetchone()
    if row is None:
        return ImageRecord(id=None, path=file_path, version=0, write_timestamp=None)
    return ImageRecord(id=row[0], path=file_path, version=0, write_timestamp=row[1],
                        group_id=row[2])
