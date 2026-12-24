"""Voice references are cached in buckets, each with room of its own, so that none pushes out another:
Lazybird's own voices, the voices users saved, and direct clones, whose references (a line's own audio)
are new nearly every time.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from typing import Literal, Mapping, get_args
from urllib.parse import urlsplit

ReferenceBucket = Literal["official", "saved", "direct"]
REFERENCE_BUCKETS: tuple[ReferenceBucket, ...] = get_args(ReferenceBucket)

# Where Lazybird's API keeps them: a direct clone's sample is a user's file too, so it is told first.
_DIRECT_PATH = re.compile(r"/clone-samples/")
_OFFICIAL_PATH = re.compile(r"^/+global/")


def reference_bucket(url: str) -> ReferenceBucket:
    """The bucket of a reference (or an accent anchor, or audio to continue from) by its URL."""
    path = urlsplit(url).path
    if _DIRECT_PATH.search(path):
        return "direct"
    return "official" if _OFFICIAL_PATH.search(path) else "saved"


class ReferenceAudio(bytes):
    """A reference's encoded audio, with the bucket it is cached in."""

    bucket: ReferenceBucket

    def __new__(cls, audio: bytes, bucket: ReferenceBucket) -> "ReferenceAudio":
        self = super().__new__(cls, audio)
        self.bucket = bucket
        return self


class ReferenceLatents:
    """Encoded references, the least recently used of a bucket leaving when that bucket is full."""

    def __init__(self) -> None:
        self._buckets: dict[str, OrderedDict[str, bytes]] = {name: OrderedDict() for name in REFERENCE_BUCKETS}

    def get(self, bucket: ReferenceBucket, key: str) -> bytes | None:
        entries = self._buckets[bucket]
        if key in entries:
            entries.move_to_end(key)
        return entries.get(key)

    def put(self, bucket: ReferenceBucket, key: str, latents: bytes, sizes: Mapping[str, int]) -> None:
        entries = self._buckets[bucket]
        entries[key] = latents
        entries.move_to_end(key)
        while len(entries) > int(sizes[bucket]):
            entries.popitem(last=False)

    def clear(self) -> None:
        for entries in self._buckets.values():
            entries.clear()
