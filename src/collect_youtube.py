from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from datetime import date as dt_date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anonymize import anonymize
from src.lang_filter import is_amharic
from src.preprocess import configure_windows_utf8

DEFAULT_VIDEO_IDS_PATH = PROJECT_ROOT / "data" / "self_collected" / "video_ids.txt"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "data" / "self_collected" / "youtube_unlabeled.csv"
DEFAULT_COLLECTION_LOG = PROJECT_ROOT / "results" / "collection_log.json"
DEFAULT_REJECTED_CSV = PROJECT_ROOT / "results" / "rejected_samples.csv"

OUTPUT_COLUMNS = ["text", "label", "source", "video_topic", "date"]


def _load_api_key() -> str:
    """Read YOUTUBE_API_KEY from environment (or local .env if present), never hard-coded."""
    api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if api_key:
        return api_key

    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "YOUTUBE_API_KEY":
                cleaned = val.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned

    raise SystemExit(
        "ERROR: YOUTUBE_API_KEY environment variable is not set.\n"
        "Set it in PowerShell before running:\n"
        '  $env:YOUTUBE_API_KEY = "your_api_key_here"\n'
        "or place YOUTUBE_API_KEY=... inside a gitignored .env file in the project root."
    )


def parse_video_ids_file(video_ids_path: Path) -> List[Tuple[str, str]]:
    """Parse video_ids.txt lines of '<video_id>' or '<video_id>, <topic>'."""
    if not video_ids_path.exists():
        raise FileNotFoundError(f"Video IDs file not found: '{video_ids_path}'")

    entries: List[Tuple[str, str]] = []
    for line_no, raw_line in enumerate(video_ids_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "," in line:
            vid_part, topic_part = line.split(",", 1)
            video_id = vid_part.strip()
            topic = topic_part.strip() or "unspecified"
        else:
            video_id = line
            topic = "unspecified"

        if not video_id:
            print(f"[WARN] Skipping empty video ID on line {line_no} of {video_ids_path}")
            continue
        entries.append((video_id, topic))

    if not entries:
        raise ValueError(f"No video IDs found in '{video_ids_path}'.")
    return entries


def _extract_http_error_reason(err: HttpError) -> Tuple[int, str]:
    """Extract HTTP status code and YouTube API error reason string from HttpError."""
    status = int(getattr(err.resp, "status", 0) or 0)
    reason = ""
    try:
        payload = json.loads(err.content.decode("utf-8", errors="ignore"))
        errors = payload.get("error", {}).get("errors", [])
        if errors:
            reason = str(errors[0].get("reason", ""))
    except Exception:
        pass
    return status, reason


def fetch_top_level_comments(
    youtube_client: Any,
    video_id: str,
    max_comments: int = 150,
    page_size: int = 100,
) -> Tuple[List[str], Optional[str]]:
    """Fetch up to max_comments top-level plain-text comments for a single video."""
    comments: List[str] = []
    page_token: Optional[str] = None

    while len(comments) < max_comments:
        batch_limit = min(page_size, max_comments - len(comments))
        try:
            request = youtube_client.commentThreads().list(
                part="snippet",
                videoId=video_id,
                maxResults=batch_limit,
                textFormat="plainText",
                pageToken=page_token,
            )
            response = request.execute()
        except HttpError as err:
            status, reason = _extract_http_error_reason(err)
            if reason == "commentsDisabled":
                return comments, "commentsDisabled"
            if reason in ("quotaExceeded", "dailyLimitExceeded"):
                return comments, "quotaExceeded"
            if status == 404 or reason == "videoNotFound":
                return comments, "videoNotFound"
            return comments, f"http_{status}_{reason or 'error'}"
        except Exception as exc:
            return comments, f"unexpected_error:{exc}"

        items = response.get("items", [])
        if not items:
            break

        for item in items:
            text_val = (
                item.get("snippet", {})
                .get("topLevelComment", {})
                .get("snippet", {})
                .get("textDisplay", "")
            )
            if text_val:
                comments.append(str(text_val))

        page_token = response.get("nextPageToken")
        if not page_token:
            break

    return comments[:max_comments], None


def collect_youtube_comments(
    video_ids_path: Path = DEFAULT_VIDEO_IDS_PATH,
    output_csv: Path = DEFAULT_OUTPUT_CSV,
    log_json: Path = DEFAULT_COLLECTION_LOG,
    rejected_csv: Path = DEFAULT_REJECTED_CSV,
    max_per_video: int = 150,
    use_langid: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Collect, language-filter, anonymize, and deduplicate YouTube comments."""
    configure_windows_utf8()

    api_key = _load_api_key()
    video_entries = parse_video_ids_file(video_ids_path)
    youtube = build("youtube", "v3", developerKey=api_key)

    collection_date = dt_date.today().isoformat()
    kept_rows: List[Dict[str, str]] = []
    rejected_pool: List[Dict[str, str]] = []
    total_rejected_by_reason: Counter[str] = Counter()
    per_video_stats: List[Dict[str, Any]] = []

    total_fetched = 0
    quota_hit = False

    print(f"Starting YouTube collection for {len(video_entries)} video(s) (use_langid={use_langid})...")

    for video_id, topic in video_entries:
        if quota_hit:
            per_video_stats.append(
                {
                    "video_id": video_id,
                    "video_topic": topic,
                    "fetched": 0,
                    "kept": 0,
                    "rejected_by_reason": {},
                    "error": "skipped_after_quotaExceeded",
                }
            )
            continue

        raw_comments, err_status = fetch_top_level_comments(
            youtube, video_id=video_id, max_comments=max_per_video, page_size=100
        )

        if err_status == "commentsDisabled":
            print(f"[WARN] {video_id} ({topic}): comments are disabled — skipping.")
        elif err_status == "videoNotFound":
            print(f"[WARN] {video_id} ({topic}): video not found — skipping.")
        elif err_status == "quotaExceeded":
            print(f"[ERROR] {video_id} ({topic}): YouTube API quota exceeded — stopping further API calls.")
            quota_hit = True
        elif err_status is not None:
            print(f"[WARN] {video_id} ({topic}): API error ({err_status}) — continuing.")

        vid_rejected: Counter[str] = Counter()
        vid_kept = 0
        total_fetched += len(raw_comments)

        for raw_text in raw_comments:
            passed, reason = is_amharic(raw_text, use_langid=use_langid)
            anon_single_line = " ".join(anonymize(raw_text).split())

            if not passed:
                vid_rejected[reason] += 1
                total_rejected_by_reason[reason] += 1
                if anon_single_line:
                    rejected_pool.append(
                        {
                            "text": anon_single_line,
                            "reason": reason,
                            "video_topic": topic,
                        }
                    )
                continue

            if not anon_single_line:
                vid_rejected["empty_after_anonymize"] += 1
                total_rejected_by_reason["empty_after_anonymize"] += 1
                continue

            kept_rows.append(
                {
                    "text": anon_single_line,
                    "label": "",
                    "source": "youtube",
                    "video_topic": topic,
                    "date": collection_date,
                }
            )
            vid_kept += 1

        print(
            f"  - {video_id} ({topic}): fetched={len(raw_comments)}, kept={vid_kept}, "
            f"rejected={dict(vid_rejected)}"
        )
        per_video_stats.append(
            {
                "video_id": video_id,
                "video_topic": topic,
                "fetched": int(len(raw_comments)),
                "kept": int(vid_kept),
                "rejected_by_reason": {k: int(v) for k, v in vid_rejected.items()},
                "error": err_status,
            }
        )

    out_df = pd.DataFrame(kept_rows, columns=OUTPUT_COLUMNS)
    before_dedup = len(out_df)
    if before_dedup > 0:
        out_df = out_df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
    duplicates_dropped = before_dedup - len(out_df)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False, encoding="utf-8")

    rng = random.Random(seed)
    sample_size = min(20, len(rejected_pool))
    sampled_rejected = rng.sample(rejected_pool, sample_size) if sample_size > 0 else []
    rejected_df = pd.DataFrame(sampled_rejected, columns=["text", "reason", "video_topic"])
    rejected_csv.parent.mkdir(parents=True, exist_ok=True)
    rejected_df.to_csv(rejected_csv, index=False, encoding="utf-8")

    log_payload = {
        "method": "YouTube Data API v3 (commentThreads.list, top-level comments, anonymized)",
        "use_langid": bool(use_langid),
        "max_comments_per_video": int(max_per_video),
        "date_range": {
            "start_date": collection_date,
            "end_date": collection_date,
        },
        "number_of_videos": int(len(video_entries)),
        "comments_fetched": int(total_fetched),
        "comments_kept_before_dedup": int(before_dedup),
        "duplicates_dropped": int(duplicates_dropped),
        "comments_kept": int(len(out_df)),
        "rejected_counts_by_reason": {k: int(v) for k, v in total_rejected_by_reason.items()},
        "per_video": per_video_stats,
        "outputs": {
            "unlabeled_csv": str(output_csv),
            "rejected_samples_csv": str(rejected_csv),
        },
    }

    log_json.parent.mkdir(parents=True, exist_ok=True)
    with log_json.open("w", encoding="utf-8") as fh:
        json.dump(log_payload, fh, ensure_ascii=False, indent=2)

    print("\n=== YouTube Collection Summary ===")
    print(f"Videos processed:           {len(video_entries)}")
    print(f"Total comments fetched:     {total_fetched}")
    print(f"Rejected by reason:         {dict(total_rejected_by_reason)}")
    print(f"Exact duplicates dropped:   {duplicates_dropped}")
    print(f"Final unlabeled rows kept:  {len(out_df)}")
    print(f"Saved unlabeled CSV to:     {output_csv}")
    print(f"Saved {len(rejected_df)} rejected samples to: {rejected_csv}")
    print(f"Saved collection log to:    {log_json}")
    return log_payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect and filter Amharic YouTube comments via API v3.")
    parser.add_argument(
        "--video-ids",
        default=str(DEFAULT_VIDEO_IDS_PATH),
        help="Path to video_ids.txt (default: data/self_collected/video_ids.txt).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=str(DEFAULT_OUTPUT_CSV),
        help="Output unlabeled CSV path (default: data/self_collected/youtube_unlabeled.csv).",
    )
    parser.add_argument(
        "--log",
        default=str(DEFAULT_COLLECTION_LOG),
        help="Collection log JSON path (default: results/collection_log.json).",
    )
    parser.add_argument(
        "--rejected-out",
        default=str(DEFAULT_REJECTED_CSV),
        help="Rejected samples CSV path (default: results/rejected_samples.csv).",
    )
    parser.add_argument(
        "--max-per-video",
        type=int,
        default=150,
        help="Maximum top-level comments to fetch per video (default: 150).",
    )
    parser.add_argument(
        "--langid",
        action="store_true",
        help="Enable optional GlotLID fastText Amharic verification.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    collect_youtube_comments(
        video_ids_path=Path(args.video_ids),
        output_csv=Path(args.output),
        log_json=Path(args.log),
        rejected_csv=Path(args.rejected_out),
        max_per_video=args.max_per_video,
        use_langid=args.langid,
    )
