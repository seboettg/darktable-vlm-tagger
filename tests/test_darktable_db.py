import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from darktable_vlm_tagger.darktable_db import (
    ImageFilter,
    ImageRecord,
    find_images,
    image_for_id,
    parse_date_period,
)


def _make_library(tmp_path):
    db_path = tmp_path / "library.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE film_rolls (id INTEGER PRIMARY KEY, folder TEXT)")
    conn.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, film_id INTEGER, "
                  "filename TEXT, version INTEGER, write_timestamp INTEGER, "
                  "group_id INTEGER)")
    conn.execute("INSERT INTO film_rolls VALUES (1, '/roll')")
    conn.execute("INSERT INTO images VALUES (10, 1, 'photo.RAF', 0, 1000, 10)")
    conn.execute("INSERT INTO images VALUES (11, 1, 'photo.RAF', 1, 1001, 10)")
    conn.commit()
    conn.close()
    return tmp_path


def test_sidecar_path_for_base_version():
    record = ImageRecord(id=1, path=Path("/roll/photo.RAF"), version=0, write_timestamp=None)
    assert record.sidecar_path == Path("/roll/photo.RAF.xmp")


def test_sidecar_path_for_duplicate_version():
    # darktable duplicates share the physical RAW but get their own sidecar,
    # named with a zero-padded version suffix before the original extension.
    record = ImageRecord(id=2, path=Path("/roll/photo.RAF"), version=1, write_timestamp=None)
    assert record.sidecar_path == Path("/roll/photo_01.RAF.xmp")


def test_sidecar_path_for_higher_duplicate_version():
    record = ImageRecord(id=3, path=Path("/roll/photo.RAF"), version=12, write_timestamp=None)
    assert record.sidecar_path == Path("/roll/photo_12.RAF.xmp")


def test_image_for_id_finds_base_version(tmp_path):
    library_dir = _make_library(tmp_path)
    record = image_for_id(library_dir, 10)
    assert record == ImageRecord(id=10, path=Path("/roll/photo.RAF"),
                                  version=0, write_timestamp=1000, group_id=10)


def test_image_for_id_finds_specific_duplicate(tmp_path):
    # this is the whole point of image_for_id over image_for_file: it can
    # address a duplicate/version > 0 unambiguously by darktable's own id.
    library_dir = _make_library(tmp_path)
    record = image_for_id(library_dir, 11)
    assert record == ImageRecord(id=11, path=Path("/roll/photo.RAF"),
                                  version=1, write_timestamp=1001, group_id=10)
    assert record.sidecar_path == Path("/roll/photo_01.RAF.xmp")


def test_image_for_id_returns_none_for_unknown_id(tmp_path):
    library_dir = _make_library(tmp_path)
    assert image_for_id(library_dir, 999) is None


def test_find_images_populates_shared_group_id(tmp_path):
    # darktable auto-groups a RAW+JPEG frame on import: both rows carry the
    # same group_id, which pairing.py keys off.
    db_path = tmp_path / "library.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE film_rolls (id INTEGER PRIMARY KEY, folder TEXT)")
    conn.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, film_id INTEGER, "
                  "filename TEXT, version INTEGER, write_timestamp INTEGER, "
                  "group_id INTEGER)")
    folder = tmp_path.resolve()
    conn.execute("INSERT INTO film_rolls VALUES (1, ?)", (str(folder),))
    conn.execute("INSERT INTO images VALUES (10, 1, 'shot.RAF', 0, 1000, 10)")
    conn.execute("INSERT INTO images VALUES (11, 1, 'shot.JPG', 0, 1000, 10)")
    conn.commit()
    conn.close()

    records = find_images(tmp_path, folder)
    assert {r.path.name: r.group_id for r in records} == {
        "shot.RAF": 10, "shot.JPG": 10,
    }


def _make_multi_roll_library(tmp_path, folders):
    """One film roll per folder, one image `<n>.JPG` in each."""
    db_path = tmp_path / "library.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE film_rolls (id INTEGER PRIMARY KEY, folder TEXT)")
    conn.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, film_id INTEGER, "
                  "filename TEXT, version INTEGER, write_timestamp INTEGER, "
                  "group_id INTEGER)")
    for n, folder in enumerate(folders, 1):
        conn.execute("INSERT INTO film_rolls VALUES (?, ?)", (n, folder))
        conn.execute("INSERT INTO images VALUES (?, ?, ?, 0, 1000, ?)",
                      (n, n, f"{n}.JPG", n))
    conn.commit()
    conn.close()
    return tmp_path


def test_find_images_is_not_recursive_by_default(tmp_path):
    library_dir = _make_multi_roll_library(tmp_path, ["/photos", "/photos/2024"])
    records = find_images(library_dir, Path("/photos"))
    assert [r.path for r in records] == [Path("/photos/1.JPG")]


def test_find_images_recursive_includes_subfolder_rolls(tmp_path):
    library_dir = _make_multi_roll_library(
        tmp_path, ["/photos", "/photos/2024", "/photos/2024/tuscany", "/other"])
    records = find_images(library_dir, Path("/photos"), recursive=True)
    # each record's path comes from its own film roll, not the root folder
    assert [r.path for r in records] == [
        Path("/photos/1.JPG"),
        Path("/photos/2024/2.JPG"),
        Path("/photos/2024/tuscany/3.JPG"),
    ]


def test_find_images_recursive_does_not_match_sibling_with_same_prefix(tmp_path):
    library_dir = _make_multi_roll_library(
        tmp_path, ["/photos/2024", "/photos/2024-old", "/photos/2024/a"])
    records = find_images(library_dir, Path("/photos/2024"), recursive=True)
    assert [r.path.parent for r in records] == [Path("/photos/2024"),
                                                 Path("/photos/2024/a")]


def test_find_images_recursive_treats_like_wildcards_literally(tmp_path):
    # `_` and `%` are LIKE wildcards, and LIKE is ASCII case-insensitive -
    # none of that may leak into the prefix match.
    library_dir = _make_multi_roll_library(
        tmp_path, ["/photos/2024_01/a", "/photos/2024x01/a", "/photos/2024_01X/a",
                   "/PHOTOS/2024_01/a"])
    records = find_images(library_dir, Path("/photos/2024_01"), recursive=True)
    assert [r.path.parent for r in records] == [Path("/photos/2024_01/a")]


def _taken(*args):
    """darktable's datetime_taken: microseconds since 0001-01-01."""
    return (datetime(*args) - datetime(1, 1, 1)) // timedelta(microseconds=1)


def _make_filter_library(tmp_path):
    conn = sqlite3.connect(tmp_path / "library.db")
    conn.execute("CREATE TABLE film_rolls (id INTEGER PRIMARY KEY, folder TEXT)")
    conn.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, film_id INTEGER, "
                  "filename TEXT, version INTEGER, write_timestamp INTEGER, "
                  "group_id INTEGER, flags INTEGER, datetime_taken INTEGER)")
    conn.execute("INSERT INTO film_rolls VALUES (1, '/a')")
    conn.execute("INSERT INTO film_rolls VALUES (2, '/b')")
    rows = [
        # id, roll, flags, taken
        (1, 1, 5, _taken(2026, 6, 30, 23, 59, 59)),
        (2, 1, 5, _taken(2026, 7, 1)),
        (3, 2, 4 | 64, _taken(2026, 7, 31, 23, 59, 59)),  # unrelated flag set
        (4, 2, 5 | 8, _taken(2026, 8, 1)),  # rejected
        (5, 2, 0, 0),  # unrated, no capture time
        (6, 2, 0, None),
    ]
    for img_id, roll, flags, taken in rows:
        conn.execute("INSERT INTO images VALUES (?, ?, ?, 0, 1000, ?, ?, ?)",
                      (img_id, roll, f"{img_id}.JPG", img_id, flags, taken))
    conn.commit()
    conn.close()
    return tmp_path


def _ids(library_dir, folder=None, **criteria):
    return [r.id for r in find_images(library_dir, folder,
                                       filters=ImageFilter(**criteria))]


def test_rating_filter_spans_film_rolls_and_skips_rejected(tmp_path):
    library_dir = _make_filter_library(tmp_path)
    assert _ids(library_dir, min_rating=5, max_rating=5) == [1, 2]
    assert _ids(library_dir, min_rating=4) == [1, 2, 3]
    assert _ids(library_dir, min_rating=0, max_rating=0) == [5, 6]


@pytest.mark.parametrize("period, expected", [
    ("2026", [1, 2, 3, 4]),
    ("2026-07", [2, 3]),
    ("2026-07-31", [3]),
    ("2025", []),
])
def test_date_filter(tmp_path, period, expected):
    library_dir = _make_filter_library(tmp_path)
    start, end = parse_date_period(period)
    assert _ids(library_dir, taken_from=start, taken_before=end) == expected


def test_filters_combine_with_each_other_and_with_folder(tmp_path):
    library_dir = _make_filter_library(tmp_path)
    assert _ids(library_dir, Path("/b"), min_rating=4,
                taken_from=date(2026, 7, 1), taken_before=date(2026, 8, 1)) == [3]


def test_parse_date_period_handles_year_end():
    assert parse_date_period("2026-12") == (date(2026, 12, 1), date(2027, 1, 1))
    assert parse_date_period("2026-12-31") == (date(2026, 12, 31), date(2027, 1, 1))


@pytest.mark.parametrize("text", ["juli", "2026-13", "2026-02-30", "26"])
def test_parse_date_period_rejects_nonsense(text):
    with pytest.raises(ValueError):
        parse_date_period(text)
