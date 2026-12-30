"""Prepare a private, training-only timing file from pinned annotations."""

import argparse
from collections.abc import Iterator
import json
from pathlib import Path
import tempfile
from typing import Any

from examples.turn_detection import challenge_sample
from examples.turn_detection import cue_inventory
from examples.turn_detection import extra_corpora
from minifield_training.artifacts import files
from minifield_training.core import json_io

RAW_SHA256 = "7a1f4b83ae8f5dff766e86e9869119d397e08e05c4c8382c34ad7f7348a774ae"
_INVENTORY = "05329843b2d87da3c750f01cdc235744049581bb3ea5bdd622594f58126f4a8f"
FORMAT = "minifield.training-cues/1"
type Record = dict[str, Any]


def selected(raw: Record, inventory: Record) -> Iterator[tuple[str, Record]]:
    """Intersect the ranked items with the actual retained training split."""
    if (
        not raw["training_only"]
        or raw["revisions"]["turn"] != extra_corpora.REVISIONS["turn"]
        or inventory["revision"] != raw["revisions"]["turn"]
    ):
        raise ValueError("Wrong annotation source")
    for row in inventory["ranking"]:
        digest = challenge_sample.digest(row["item"])
        name = "turn-" + digest[:24]
        session = raw["sessions"].get(name)
        if session is None:
            continue
        if (
            session["split"] != "train"
            or session["source"] != "turn"
            or session["session_hash"] != digest
        ):
            raise ValueError("Invalid training membership")
        yield name, row


def read_pair(hub: extra_corpora.Hub, row: Record) -> list[Record]:
    """Retain cue timing, including unlabelled spans for overlap exclusion."""
    result = []
    totals = {3: 0, 4: 0}
    item = row["item"]
    for side in (1, 2):
        source = cue_inventory.read_track(
            hub.get, f"{item}/speaker_{side}_annotation_a.srt"
        )
        spans = []
        for cue in extra_corpora.events(source.read_bytes()):
            label = cue_inventory.TARGETS.get(cue.kind)
            if label is not None:
                totals[label] += 1
            spans.append([cue.start, cue.stop, cue.kind if label else ""])
        result.append({"sha256": json_io.digest_file(source), "spans": spans})
    if totals != {3: row["interruptions"], 4: row["backchannels"]}:
        raise ValueError("Source counts changed")
    return result


def binding() -> Record:
    """Bind the timing file to the same source on both hosts."""
    return {
        "format": FORMAT,
        "raw_sha256": RAW_SHA256,
        "inventory_sha256": _INVENTORY,
        "revision": extra_corpora.REVISIONS["turn"],
    }


def prepare(
    data: Path, output: Path, hub: extra_corpora.Hub, limit: int
) -> None:
    """Save complete pairs in rank order with restartable private progress."""
    raw = files.contained_file(data, "all/raw/manifest.json")
    summary = files.contained_file(data, "independent/inventory/summary.json")
    if (
        json_io.digest_file(raw) != RAW_SHA256
        or json_io.digest_file(summary) != _INVENTORY
    ):
        raise ValueError("Expected frozen raw and annotation manifests")
    candidates = list(
        selected(json.loads(raw.read_bytes()), json.loads(summary.read_bytes()))
    )
    if not 1 <= limit <= len(candidates):
        raise ValueError("Requested subset exceeds ranked training inventory")
    if hub.source != "turn" or hub.revision != extra_corpora.REVISIONS["turn"]:
        raise ValueError("Unexpected annotation revision")
    source = binding()
    output.parent.mkdir(parents=True, exist_ok=True)
    pairs: Record = {}
    if output.exists():
        saved = files.read_json(output.parent, output.name)
        pairs = saved.pop("pairs")
        expected = {name for name, _ in candidates[: len(pairs)]}
        if saved != source or pairs.keys() != expected or len(pairs) > limit:
            raise ValueError("Mismatched annotation progress")
    for name, row in candidates[len(pairs) : limit]:
        pairs[name] = read_pair(hub, row)
        if len(pairs) % 16 == 0 or len(pairs) == limit:
            files.write_json(output, {**source, "pairs": pairs})
            print("Prepared pairs", len(pairs), "/", limit, flush=True)
    print("Training cues", output.stat().st_size, json_io.digest_file(output))


def main() -> None:
    """Fetch annotation text only inside the Colab data runtime."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", required=True, type=int)
    args = parser.parse_args()
    api = extra_corpora.colab_client(parser)
    with tempfile.TemporaryDirectory() as temp:
        hub = extra_corpora.Hub(
            api, "turn", extra_corpora.REVISIONS["turn"], Path(temp)
        )
        prepare(args.data, args.output, hub, args.limit)


if __name__ == "__main__":
    main()
