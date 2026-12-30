"""dt-vlm-tag: tag, title and describe darktable photographs with a local VLM."""

import argparse
import json
import sys
from pathlib import Path

from . import batch, config, darktable_db, image_source, pairing, vocab


def _date_period(text: str):
    try:
        return darktable_db.parse_date_period(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _image_filter(args: argparse.Namespace) -> darktable_db.ImageFilter:
    taken_from, taken_before = args.date or (None, None)
    return darktable_db.ImageFilter(
        min_rating=args.rating if args.rating is not None else args.min_rating,
        max_rating=args.rating,
        taken_from=taken_from,
        taken_before=taken_before,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="dt-vlm-tag",
        description="Tag, title and describe darktable photographs with a local "
                     "vision-language model.",
    )
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--folder", type=Path,
                         help="a darktable film roll (folder) to process")
    source.add_argument("--file", type=Path,
                         help="a single image file to process")
    source.add_argument("--image-id", type=int,
                         help="darktable image id to process (used by the Lua/UI "
                              "integration to address a specific duplicate/version)")

    filters = ap.add_argument_group(
        "filters",
        "Narrow --folder by darktable metadata. Without --folder they select "
        "from the whole library. All given filters must match.")
    rating = filters.add_mutually_exclusive_group()
    rating.add_argument("--rating", type=int, choices=range(6), metavar="N",
                         help="exactly N stars (0-5); rejected images never match")
    rating.add_argument("--min-rating", type=int, choices=range(6), metavar="N",
                         help="at least N stars (0-5); rejected images never match")
    filters.add_argument("--date", type=_date_period, metavar="YYYY[-MM[-DD]]",
                          help="captured in this year, month or on this day")

    ap.add_argument("--source-file", type=Path,
                     help="use this already-rendered image file directly instead of "
                          "sourcing one from the mipmap cache/render fallback - for use "
                          "with --image-id when darktable itself has already exported "
                          "the current develop state (the Lua/UI integration does this, "
                          "since no external process can safely re-render while "
                          "darktable is open)")
    ap.add_argument("--mode", choices=["print", "json", "sidecar"],
                     help="output mode (default: from config.toml, initially 'print')")
    ap.add_argument("--out", type=Path, default=Path("results.json"),
                     help="output file for --mode json (default: ./results.json)")
    ap.add_argument("--library", type=Path,
                     help="darktable config dir (default: ~/.config/darktable)")
    ap.add_argument("--config-dir", type=Path,
                     help="tool config dir (default: ~/.darktable-vlm-tagger)")
    ap.add_argument("--model", help="Ollama model tag (default: from config.toml)")
    ap.add_argument("--target-long-edge", type=int,
                     help="long edge in px sent to the model (default: from config.toml)")
    ap.add_argument("--mip-level", type=int,
                     help="darktable mipmap cache level to source from (default: from config.toml)")
    ap.add_argument("--force", action="store_true",
                     help="reprocess images that already carry the tagger's marker tag")
    ap.add_argument("--pair-raw-jpeg", action="store_true",
                     help="--folder/filter runs: when darktable has grouped a frame as a "
                          "single RAW + single JPEG with matching names, render and "
                          "run the model once and copy the identical tags/title/"
                          "description to both. Which file is rendered is set by "
                          "[pairing] render_source in config.toml (default: raw). "
                          "The skip check looks at that file's sidecar only; use "
                          "--force to rewrite both.")
    ap.add_argument("-r", "--recursive", action="store_true",
                     help="--folder only: also process every film roll in "
                          "subfolders of --folder, as far as darktable has "
                          "imported them")
    ap.add_argument("--log-file", type=Path,
                     help="JSON-lines log file (default: <config-dir>/run.log)")
    return ap


def _load_existing_results(out_path: Path) -> dict:
    """Existing --mode json results to merge new ones into, if any.

    A pre-existing but empty file is treated as "nothing to merge yet", not
    an error - callers (e.g. the Lua integration's tmp-file helper) may
    pre-create the path to check writability before dt-vlm-tag ever runs.
    """
    if out_path.exists() and out_path.stat().st_size > 0:
        return json.loads(out_path.read_text(encoding="utf-8"))
    return {}


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    filters = _image_filter(args)
    single = args.file is not None or args.image_id is not None
    if single and filters.active:
        parser.error("--rating/--min-rating/--date cannot be combined with "
                     "--file or --image-id")
    if not single and args.folder is None and not filters.active:
        parser.error("one of --folder, --file, --image-id or a filter "
                     "(--rating, --min-rating, --date) is required")

    cfg = config.load_config(
        config_dir=args.config_dir or config.DEFAULT_CONFIG_DIR,
        model=args.model,
        target_long_edge=args.target_long_edge,
        mip_level=args.mip_level,
        library=args.library,
        mode=args.mode,
    )
    library_dir = cfg.library or darktable_db.DEFAULT_LIBRARY_DIR

    if cfg.mode == "sidecar" and image_source.darktable_is_running():
        print("darktable is running - close it before writing sidecars, or "
              "the changes race with darktable's own database.", file=sys.stderr)
        return 1

    vocab_data = vocab.load_vocab(cfg.vocab_path)
    schema = vocab.build_schema(vocab_data)
    closed_values = vocab.closed_values(vocab_data)
    prompt = cfg.prompt_path.read_text(encoding="utf-8").replace(
        "{VOCAB}", vocab.vocab_block(vocab_data))

    recursive = bool(args.recursive and args.folder)
    if args.recursive and not args.folder:
        print("--recursive only applies to --folder; ignoring it.",
              file=sys.stderr)

    if not single:
        records = darktable_db.find_images(library_dir, args.folder,
                                            recursive=recursive, filters=filters)
        if not records:
            if args.folder is None:
                what = "No images match the filters"
            else:
                where = "in or below" if recursive else "for"
                what = f"No images found {where} {args.folder}"
            hint = ("" if filters.active else
                    " - has this folder been imported into this darktable library?")
            print(f"{what} in {library_dir}{hint}", file=sys.stderr)
            return 1
        if recursive or filters.active:
            rolls = len({r.path.parent for r in records})
            scope = f" below {args.folder.resolve()}" if recursive else ""
            print(f"{len(records)} images in {rolls} film roll(s){scope}")
    elif args.file:
        records = [darktable_db.image_for_file(library_dir, args.file)]
    else:
        record = darktable_db.image_for_id(library_dir, args.image_id)
        if record is None:
            print(f"No image with id {args.image_id} found in {library_dir}.",
                  file=sys.stderr)
            return 1
        records = [record]

    pair = bool(args.pair_raw_jpeg and not single)
    if args.pair_raw_jpeg and single:
        print("--pair-raw-jpeg does not apply to a single image; ignoring it.",
              file=sys.stderr)
    if pair and cfg.pair_render_source not in config.PAIR_RENDER_SOURCES:
        print(f"config.toml [pairing] render_source must be one of "
              f"{list(config.PAIR_RENDER_SOURCES)}, got "
              f"{cfg.pair_render_source!r}.", file=sys.stderr)
        return 1
    units = pairing.build_work_units(records, pair_raw_jpeg=pair,
                                      render_source=cfg.pair_render_source)

    log_path = args.log_file or (cfg.config_dir / "run.log")

    results = {}
    if cfg.mode == "json":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        results = _load_existing_results(args.out)

    # Across several film rolls the bare filename doesn't say which roll an
    # image is in, so recursive runs label it relative to --folder instead.
    root = args.folder.resolve() if recursive else None

    def display_name(rec: darktable_db.ImageRecord) -> str:
        if root:
            return str(rec.path.relative_to(root))
        # A library-wide run has no common root, so only the full path says
        # which film roll an image is in.
        library_wide = not single and args.folder is None
        return str(rec.path) if library_wide else rec.path.name

    total = len(units)
    exit_code = 0
    for i, unit in enumerate(units, 1):
        record = unit.primary
        label = display_name(record) if record.version == 0 else \
            f"{display_name(record)} (v{record.version})"
        if unit.secondaries:
            label += " +{} paired ({})".format(
                len(unit.secondaries),
                ", ".join(s.path.name for s in unit.secondaries))
        status = batch.process_image(record, cfg, library_dir, schema, prompt,
                                      closed_values=closed_values,
                                      source_file=args.source_file, force=args.force)
        batch.append_log(log_path, record, status)
        for sec in unit.secondaries:
            batch.append_log(log_path, sec,
                              {**status, "paired_with": str(record.sidecar_path)})

        outcome = status["outcome"]
        if outcome == "error":
            exit_code = 1
            print(f"[{i}/{total}] {label}: ERROR - {status['reason']}", file=sys.stderr)
            continue
        if outcome == "skipped":
            print(f"[{i}/{total}] {label}: skipped ({status['reason']})")
            continue

        data = status["data"]
        print(f"[{i}/{total}] {label}: {status['seconds']}s, "
              f"{len(data.get('subject') or [])} subject tags")

        if cfg.mode == "print":
            print(json.dumps(data, indent=2, ensure_ascii=False))
        elif cfg.mode == "json":
            # sidecar_path (not path) is the key: two duplicates/versions of
            # the same RAW share a path but have distinct edits and tags. A
            # paired sibling gets the same result under its own key.
            for rec in unit.all_records:
                results[str(rec.sidecar_path)] = data
            args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                 encoding="utf-8")
        elif cfg.mode == "sidecar":
            # process_image already wrote record.sidecar_path; fan the same
            # result out to the paired sibling(s).
            for sec in unit.secondaries:
                try:
                    batch.write_result_to_sidecar(sec.sidecar_path, data)
                except Exception as exc:
                    exit_code = 1
                    print(f"[{i}/{total}] {sec.path.name}: ERROR - could not "
                          f"write paired sidecar: {exc}", file=sys.stderr)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
