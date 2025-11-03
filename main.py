"""Command line interface for ClipingScanner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from clippingscanner.feature_extractor import ClipEncoder
from clippingscanner.search_service import SearchResult, SearchService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Video frame search powered by CLIP")
    subparsers = parser.add_subparsers(dest="command", required=True)

    scan_parser = subparsers.add_parser("scan", help="Scan a directory and build the index")
    scan_parser.add_argument("video_dir", type=Path, help="Directory containing videos to index")
    scan_parser.add_argument(
        "--frame-interval", type=float, default=1.0, help="Seconds between sampled frames (default: 1.0)"
    )
    scan_parser.add_argument("--batch-size", type=int, default=32, help="Number of frames per encoding batch")
    scan_parser.add_argument(
        "--index-dir", type=Path, default=Path("index_store"), help="Directory where the index will be stored"
    )

    query_parser = subparsers.add_parser("query", help="Query the index with a text prompt")
    query_parser.add_argument("--index-dir", type=Path, default=Path("index_store"), help="Index directory")
    query_parser.add_argument("--text", required=True, help="Search prompt")
    query_parser.add_argument("--top-k", type=int, default=5, help="Number of results to return")
    query_parser.add_argument(
        "--window",
        type=float,
        default=1.0,
        help="Window (seconds) to merge consecutive frames into a single segment",
    )
    query_parser.add_argument(
        "--no-aggregate",
        action="store_true",
        help="Return frame-level hits without aggregating into segments",
    )

    return parser


def cmd_scan(args: argparse.Namespace) -> None:
    service = SearchService(index_dir=args.index_dir)
    service.build_index(
        args.video_dir,
        frame_interval=args.frame_interval,
        batch_size=args.batch_size,
    )


def format_results(results: list[SearchResult]) -> list[dict[str, object]]:
    formatted: list[dict[str, object]] = []
    for result in results:
        formatted.append(
            {
                "video": str(result.video_path),
                "start": result.start,
                "end": result.end,
                "timestamp": result.representative_timestamp,
                "score": result.score,
            }
        )
    return formatted


def cmd_query(args: argparse.Namespace) -> None:
    encoder = ClipEncoder()
    service = SearchService(encoder=encoder, index_dir=args.index_dir)
    service.load_index()
    results = service.search(
        args.text,
        top_k=args.top_k,
        window=args.window,
        aggregate=not args.no_aggregate,
    )

    print(json.dumps(format_results(results), indent=2, ensure_ascii=False))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "scan":
        cmd_scan(args)
    elif args.command == "query":
        cmd_query(args)
    else:  # pragma: no cover - defensive fallback
        parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":  # pragma: no cover
    main()
