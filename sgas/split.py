"""The split file, and the lock on its test ids (week 3 B5 and C5).

The analysis reads train, validation and test from data/b5/split.jsonl,
never from the manifest's split field: B5 moved 189 prompts when it
redrew the split by cluster, so the manifest's field is stale for those.

    from sgas.split import read_split

    split = read_split("data/b5/split.jsonl", "data/manifest.jsonl")
    train = split.ids("train")
    split.ids("test")            # raises TestSetLocked

The test split is read once, in week 4, after everything is fixed. A rule
about that with no mechanism is the one most reliably broken under
deadline, so asking for test ids raises unless the split was opened with
`allow_test=True`, and every such read is logged with who, when and which
commit.
"""

from __future__ import annotations

import getpass
import json
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from .schemas import PromptRecord, read_jsonl

TRAINABLE_SPLITS: tuple[str, ...] = ("train", "val", "test")
DEFAULT_LOG = Path("results/read/test_reads.jsonl")


class TestSetLocked(PermissionError):
    """Raised when test ids are requested without the explicit flag."""

    __test__ = False  # not a pytest test class, despite the name


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@dataclass
class Split:
    """The B5 split, with test ids behind the lock."""

    split_of: dict[str, str]
    cluster_of: dict[str, str]
    allow_test: bool = False
    log_path: Path = DEFAULT_LOG
    purpose: str = ""
    _logged: bool = field(default=False, repr=False)

    def _open_test(self) -> None:
        if not self.allow_test:
            raise TestSetLocked(
                "the test split is locked; open the split with allow_test=True "
                "only for the week 4 read, and every such read is logged"
            )
        if not self._logged:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "time": datetime.now(timezone.utc).isoformat(),
                    "user": getpass.getuser(),
                    "commit": _commit(),
                    "purpose": self.purpose,
                }) + "\n")
            self._logged = True

    def ids(self, split: str) -> list[str]:
        """Prompt ids in one split, sorted."""
        if split not in TRAINABLE_SPLITS:
            raise ValueError(f"split {split!r} not in {TRAINABLE_SPLITS}")
        if split == "test":
            self._open_test()
        return sorted(pid for pid, s in self.split_of.items() if s == split)

    def guard(self, prompt_ids: Iterable[str]) -> None:
        """Raise if any of these ids is a test id and the lock is closed.

        Feature and label loaders call this on whatever they are asked for,
        so a test id cannot reach a fit by a route other than `ids`.
        """
        if any(self.split_of.get(pid) == "test" for pid in prompt_ids):
            self._open_test()

    def clusters(self, prompt_ids: Iterable[str]) -> dict[str, list[str]]:
        """Group prompt ids by cluster, for a cluster bootstrap."""
        out: dict[str, list[str]] = defaultdict(list)
        for pid in prompt_ids:
            out[self.cluster_of[pid]].append(pid)
        return dict(out)


def read_split(
    path: str | Path, manifest_path: str | Path, *, allow_test: bool = False,
    log_path: str | Path = DEFAULT_LOG, purpose: str = "",
) -> Split:
    """Read the split file, checking it covers exactly the trainable rows.

    Trainable rows are the manifest's train, val and test rows. Vector and
    eval-only rows keep their own splits and must not appear. Every cluster
    must sit inside one split, which is the property B5 exists to give.
    """
    manifest = {r.prompt_id: r for r in read_jsonl(manifest_path, PromptRecord)}
    trainable = {pid for pid, r in manifest.items() if r.split in TRAINABLE_SPLITS}

    split_of: dict[str, str] = {}
    cluster_of: dict[str, str] = {}
    with Path(path).open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            pid, split = row["prompt_id"], row["split"]
            if pid in split_of:
                raise ValueError(f"{path}:{lineno}: duplicate prompt_id {pid}")
            if split not in TRAINABLE_SPLITS:
                raise ValueError(f"{path}:{lineno}: split {split!r} not in {TRAINABLE_SPLITS}")
            split_of[pid] = split
            cluster_of[pid] = str(row["cluster_id"])

    extra = sorted(set(split_of) - trainable)
    missing = sorted(trainable - set(split_of))
    if extra or missing:
        raise ValueError(
            f"{path} must cover exactly the manifest's {len(trainable):,} trainable rows: "
            f"{len(missing)} missing (e.g. {missing[:1]}), "
            f"{len(extra)} not trainable (e.g. {extra[:1]})"
        )

    splits_of_cluster: dict[str, set[str]] = defaultdict(set)
    for pid, cid in cluster_of.items():
        splits_of_cluster[cid].add(split_of[pid])
    spanning = sorted(cid for cid, s in splits_of_cluster.items() if len(s) > 1)
    if spanning:
        raise ValueError(
            f"{path}: {len(spanning)} clusters span more than one split, e.g. {spanning[0]}"
        )

    return Split(split_of=split_of, cluster_of=cluster_of, allow_test=allow_test,
                 log_path=Path(log_path), purpose=purpose)
