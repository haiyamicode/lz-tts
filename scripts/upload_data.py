#!/usr/bin/env python3
"""
Upload data files to Wasabi S3

Uploads model data to S3.

Usage:
    uv run python scripts/upload_data.py
    uv run python scripts/upload_data.py --model lzspeech-enzhja-1000-bert
    uv run python scripts/upload_data.py --data-dir ./data

A dir with a manifest.json uploads only the files it lists, and its S3 objects the manifest no
longer lists are deleted (retired models must leave the bucket: every bootstrap lists the prefix).
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

load_dotenv()

PRIORITY_DATA_DIRS = ("runtime-wheels",)

# HF cache dirs: snapshots/ hold the real files (symlinks into blobs/ that the
# upload follows), so blobs/ would store every weight twice.
HF_BLOBS_MARKER = "/hf_cache/"


def _is_hf_blob(rel: str) -> bool:
    return HF_BLOBS_MARKER in f"/{rel}" and "/blobs/" in f"/{rel}"


def get_s3_client():
    """Create and return S3 client with Wasabi configuration"""
    return boto3.client(
        "s3",
        endpoint_url=f"https://{os.getenv('AWS_S3_ENDPOINT')}",
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        region_name=os.getenv("AWS_REGION", "us-east-1"),
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Upload LZ-TTS data to Wasabi S3"
    )
    parser.add_argument(
        "--data-dir",
        default="./data",
        help="Source directory containing model data (default: ./data)",
    )
    parser.add_argument(
        "--model",
        help=(
            "Specific model directory or top-level data file to upload "
            "(e.g., 'seed-vc' or 'voice-presets.json'). If omitted, uploads all data."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Upload even if file exists with same size",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be uploaded without writing to S3.",
    )
    return parser.parse_args()


def _multipart_md5(file_path: str, part_size: int = 8 * 1024 * 1024) -> tuple[str, int]:
    file_size = os.path.getsize(file_path)
    part_count = max(1, (file_size + part_size - 1) // part_size)
    part_md5s = []
    with open(file_path, "rb") as f:
        for _ in range(part_count):
            part_md5s.append(hashlib.md5(f.read(part_size)).digest())
    if part_count == 1:
        return part_md5s[0].hex(), 1
    return hashlib.md5(b"".join(part_md5s)).hexdigest(), part_count


def _local_etag(file_path: str) -> str:
    """Compute the S3-equivalent ETag for a local file."""
    md5_hex, part_count = _multipart_md5(str(file_path))
    if part_count == 1:
        return md5_hex
    return f"{md5_hex}-{part_count}"


def upload_file(s3_client, local_path, bucket, s3_key, display_path, force=False, dry_run=False):
    """Upload a single file to S3"""
    file_size_mb = local_path.stat().st_size / (1024 * 1024)

    # Compare local ETag vs S3 ETag (multipart-aware)
    if not force:
        try:
            response = s3_client.head_object(Bucket=bucket, Key=s3_key)
            s3_etag = response.get("ETag", "").strip('"')
            if s3_etag and _local_etag(str(local_path)) == s3_etag:
                print(f"Skipping {display_path} (same content)")
                return "skipped"
        except ClientError as e:
            if e.response["Error"]["Code"] != "404":
                print(f"Error checking {s3_key}: {e}")
                return "failed"

    if dry_run:
        print(f"WOULD UPLOAD {display_path} ({file_size_mb:.2f} MB)")
        return "would_upload"

    print(f"Uploading {display_path} ({file_size_mb:.2f} MB)...", end=" ", flush=True)
    try:
        s3_client.upload_file(str(local_path), bucket, s3_key)
        print("done")
        return "uploaded"
    except ClientError as e:
        print(f"FAILED: {e}")
        return "failed"


def _manifest_files(model_dir: Path) -> tuple[list[Path], list[Path]]:
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.exists():
        files = [
            f for f in model_dir.rglob("*")
            if f.is_file() and not _is_hf_blob(f.relative_to(model_dir.parent).as_posix())
        ]
        return sorted(files), []

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    entries = manifest.get("files")
    if not isinstance(entries, list) or not all(isinstance(item, str) for item in entries):
        raise ValueError(f"{manifest_path} must contain a string array field named 'files'")

    files = [manifest_path]
    missing: list[Path] = []
    for entry in entries:
        rel = Path(entry)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"{manifest_path} contains unsafe path: {entry}")
        file_path = model_dir / rel
        if file_path.is_file():
            files.append(file_path)
        else:
            missing.append(file_path)

    return sorted(dict.fromkeys(files)), missing


def _prune_unlisted(s3_client, bucket: str, s3_data_path: str, data_dir: Path, model_dir: Path,
                    files: list[Path], dry_run: bool) -> int:
    """Delete the S3 objects of a manifest dir that its manifest no longer lists.

    The manifest is what the dir is: a file it dropped (a retired model) must leave the bucket too,
    or every bootstrap that lists the prefix keeps paying for it. Returns the number deleted.
    """
    listed = {f"{s3_data_path}/{path.relative_to(data_dir).as_posix()}" for path in files}
    prefix = f"{s3_data_path}/{model_dir.relative_to(data_dir).as_posix()}/"
    stale = [
        (obj["Key"], obj["Size"])
        for page in s3_client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        for obj in page.get("Contents", [])
        if obj["Key"] not in listed
    ]
    for key, size in stale:
        print(f"  {'WOULD DELETE' if dry_run else 'DELETE'} {key[len(s3_data_path) + 1:]} ({size / 1e6:.1f} MB)")
    if not dry_run:
        for start in range(0, len(stale), 1000):
            batch = stale[start:start + 1000]
            response = s3_client.delete_objects(
                Bucket=bucket, Delete={"Objects": [{"Key": key} for key, _ in batch], "Quiet": True})
            if response.get("Errors"):
                raise RuntimeError(f"S3 delete failed: {response['Errors'][:3]}")
    if stale:
        print(f"  {len(stale)} unlisted object(s), {sum(size for _, size in stale) / 1e9:.2f} GB"
              f"{' would be' if dry_run else ''} deleted")
    return len(stale)


def upload_data_to_s3(
    data_dir: Path,
    model_name: str | None = None,
    force: bool = False,
    dry_run: bool = False,
):
    """Upload model data files from local to S3"""
    bucket = os.getenv("AWS_S3_BUCKET_NAME")
    s3_data_path = os.getenv("S3_DATA_PATH", "lz-tts/data")

    if not bucket:
        print("Error: AWS_S3_BUCKET_NAME not set in .env")
        return 1

    if not data_dir.exists():
        print(f"Error: Data directory not found: {data_dir}")
        return 1

    print(f"Connecting to Wasabi S3...")
    s3_client = get_s3_client()

    # Determine which models to upload
    if model_name:
        selected_path = data_dir / model_name
        if not selected_path.exists():
            print(f"Error: Data path not found: {selected_path}")
            return 1
        if selected_path.is_file():
            s3_key = f"{s3_data_path}/{selected_path.relative_to(data_dir)}"
            result = upload_file(
                s3_client,
                selected_path,
                bucket,
                s3_key,
                str(selected_path.relative_to(data_dir)),
                force,
                dry_run,
            )
            failed = int(result == "failed")
            print(f"Upload complete: {result}")
            return 1 if failed else 0
        model_dirs = [selected_path]
    else:
        top_level_files = sorted(path for path in data_dir.iterdir() if path.is_file())
        all_dirs = {d.name: d for d in data_dir.iterdir() if d.is_dir()}
        model_dirs = [
            all_dirs.pop(name)
            for name in PRIORITY_DATA_DIRS
            if name in all_dirs
        ]
        model_dirs.extend(all_dirs[name] for name in sorted(all_dirs))
        if not model_dirs and not top_level_files:
            print(f"No data files or model directories found in {data_dir}")
            return 0

    print(f"Uploading from: {data_dir}/")
    print(f"Target: s3://{bucket}/{s3_data_path}/")
    print()

    uploaded = 0
    would_upload = 0
    skipped = 0
    failed = 0

    if not model_name:
        for file_path in top_level_files:
            relative_path = file_path.relative_to(data_dir)
            result = upload_file(
                s3_client,
                file_path,
                bucket,
                f"{s3_data_path}/{relative_path}",
                str(relative_path),
                force,
                dry_run,
            )
            if result == "uploaded":
                uploaded += 1
            elif result == "would_upload":
                would_upload += 1
            elif result == "skipped":
                skipped += 1
            elif result == "failed":
                failed += 1

    for model_dir in sorted(model_dirs):
        print(f"\n=== Processing {model_dir.name} ===")

        try:
            files, missing = _manifest_files(model_dir)
        except (OSError, ValueError, json.JSONDecodeError) as e:
            print(f"Error reading manifest for {model_dir.name}: {e}")
            failed += 1
            continue

        if missing:
            for path in missing:
                print(f"Missing manifest file: {path}")
            failed += len(missing)
            continue

        if not files:
            print(f"No files found in {model_dir.name}")
            continue

        if (model_dir / "manifest.json").exists():
            print(f"Found manifest with {len(files) - 1} file(s)")
        else:
            print(f"Found {len(files)} files")

        dir_failed = failed
        for file_path in sorted(files):
            # Calculate relative path from data_dir
            relative_path = file_path.relative_to(data_dir)
            s3_key = f"{s3_data_path}/{relative_path}"

            result = upload_file(
                s3_client,
                file_path,
                bucket,
                s3_key,
                str(relative_path),
                force,
                dry_run,
            )

            if result == "uploaded":
                uploaded += 1
            elif result == "would_upload":
                would_upload += 1
            elif result == "skipped":
                skipped += 1
            elif result == "failed":
                failed += 1

        # Only a manifest dir whose files all reached the bucket: its manifest is then the whole truth.
        if (model_dir / "manifest.json").exists() and failed == dir_failed:
            _prune_unlisted(s3_client, bucket, s3_data_path, data_dir, model_dir, files, dry_run)

    print()
    if dry_run:
        print(f"Dry run complete: {would_upload} would upload, {skipped} skipped, {failed} failed")
    else:
        print(f"Upload complete: {uploaded} uploaded, {skipped} skipped, {failed} failed")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    args = parse_args()
    data_dir = Path(args.data_dir)
    sys.exit(
        upload_data_to_s3(
            data_dir=data_dir,
            model_name=args.model,
            force=args.force,
            dry_run=args.dry_run,
        )
    )
