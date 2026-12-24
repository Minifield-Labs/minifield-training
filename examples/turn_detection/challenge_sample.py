"""Freeze an annotation-enriched holdout before processing any audio."""

import collections
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

from examples.turn_detection import cue_inventory
from minifield_training.artifacts import files
from minifield_training.core import json_io

type Record = dict[str, Any]
type Pair = tuple[str, str]
_STRATA = ("competitive", "cooperative")


def digest(value: str) -> str:
    """Match the independent cache's speaker and recording namespace."""
    return hashlib.sha256(value.encode()).hexdigest()


def _select(
    ranking: list[Record],
    original: Record,
    independent: Record,
    actors: Callable[[str], Pair],
    seed: int,
    count: int,
) -> Record:
    previous = {digest(key) for key in original}
    previous.update(row["session_hash"] for row in independent.values())
    pairs = {
        tuple(sorted(digest(x) for x in row["speakers"]))
        for row in original.values()
    }
    pairs.update(tuple(sorted(r["speakers"])) for r in independent.values())
    prior = {speaker for pair in pairs for speaker in pair}
    candidates: dict[str, dict[str, Pair]] = {s: {} for s in _STRATA}
    excluded: dict[str, dict[str, str]] = {s: {} for s in _STRATA}
    pools: collections.Counter[str] = collections.Counter()
    for row in ranking:
        if row["competitive"] >= 4:
            group = "competitive"
        elif row["cooperative"] >= 8:
            group = "cooperative"
        else:
            continue
        pools[group] += 1
        item = row["item"]
        if digest(item) in previous:
            excluded[group][item] = "session"
            continue
        pair = actors(item)
        if tuple(sorted(pair)) in pairs:
            excluded[group][item] = "prior_pair"
        else:
            candidates[group][item] = pair

    seen: collections.Counter[str] = collections.Counter()
    chosen: dict[str, Record] = {}

    def priority(entry: tuple[str, Pair]) -> tuple[int, int, str]:
        key, ids = entry
        return (
            len(set(ids) & prior) + len(set(ids).intersection(seen)),
            len(set(ids) & prior),
            digest(f"{seed}:{key}"),
        )

    for group in _STRATA * count:
        pool = candidates[group]
        if not pool:
            raise ValueError(f"Insufficient disjoint pairs in {group}")

        item, pair = min(pool.items(), key=priority)
        del pool[item]
        chosen[item] = {
            "stratum": group,
            "speakers": list(pair),
            "prior_speaker_count": len(set(pair) & prior),
        }
        seen.update(pair)
        for other, remaining in candidates.items():
            for key, ids in list(remaining.items()):
                if set(ids) == set(pair):
                    excluded[other][key] = "selected_pair"
                    del remaining[key]
    return {
        "chosen": chosen,
        "unique_speakers": len(seen),
        "prior_speakers": len(set(seen) & prior),
        "repeated_speakers": sum(n > 1 for n in seen.values()),
        "strata": {
            group: {
                "pool": pools[group],
                "selected": count,
                "items": [
                    k for k, r in chosen.items() if r["stratum"] == group
                ],
                "excluded": excluded[group],
            }
            for group in _STRATA
        },
    }


def freeze(
    extra: Path,
    raw: Path,
    binding: dict[str, str],
    actors: Callable[[str], Pair],
    count: int,
    seed: int,
) -> Record:
    """Verify the complete chain of pinned metadata before selection."""
    probe = files.contained_file(extra, "probe.json")
    source = files.contained_file(raw, "manifest.json")
    holdout_path = files.contained_file(extra, "raw/manifest.json")
    holdout = json.loads(holdout_path.read_bytes())
    summary = files.contained_file(extra, "inventory/summary.json")
    inventory = json.loads(summary.read_bytes())
    items = set(json.loads(probe.read_bytes())["turn"]["items"])
    ranked = [r["item"] for r in inventory["ranking"]]
    if (
        count < 1
        or inventory["format"] != "minifield.turn-cues/1"
        or any(inventory[k] != v for k, v in binding.items() if k != "format")
        or holdout["excluded_sha256"] != json_io.digest_file(source)
        or len(ranked) != len(set(ranked))
        or not set(ranked).issubset(items)
        or any(len(files.relative_path(k).parts) != 1 for k in ranked)
    ):
        raise ValueError("Invalid challenge inventory or exclusions")
    identity = {
        **binding,
        "format": "minifield.turn-challenge/1",
        "inventory_sha256": json_io.digest_file(summary),
        "excluded_sha256": holdout["excluded_sha256"],
        "seed": seed,
        "count": count,
    }
    root = extra.parent / "challenge"
    if root.exists():
        path = files.contained_file(root, "selection.json")
        plan = json.loads(path.read_bytes())
        if (
            plan["identity"] != identity
            or json_io.digest_file(files.contained_file(root, "probe.json"))
            != binding["probe_sha256"]
        ):
            raise ValueError("Challenge selection changed")
        return dict(plan)
    selection = _select(
        inventory["ranking"],
        json.loads(source.read_bytes())["sessions"],
        holdout["sessions"],
        actors,
        seed,
        count,
    )
    for record in inventory["ranking"]:
        if record["item"] in selection["chosen"]:
            selection["chosen"][record["item"]]["expected"] = {
                key: record[key] for key in _STRATA
            }
    plan = {"identity": identity, **selection}
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        staging = Path(temp) / "challenge"
        staging.mkdir()
        (staging / "probe.json").write_bytes(probe.read_bytes())
        files.write_json(staging / "selection.json", plan)
        staging.rename(root)
    return plan


def publish(
    root: Path, plan: Record, fetch: Callable[[Path, str], Record]
) -> None:
    """Checkpoint both roles together and publish only a complete manifest."""
    identity = plan["identity"]
    selection_hash = json_io.digest_file(root / "selection.json")
    final = root / "raw"
    if final.exists():
        path = files.contained_file(final, "manifest.json")
        manifest = json.loads(path.read_bytes())
        if manifest["selection_sha256"] != selection_hash:
            raise ValueError("Wrong challenge manifest")
        return
    pending = root / "pending"
    test = pending / "test"
    test.mkdir(parents=True, exist_ok=True)
    sessions = {}
    for item, selected in plan["chosen"].items():
        name = "turn-" + digest(item)[:24]
        receipt = pending / f"{name}.json"
        if not receipt.exists():
            with tempfile.TemporaryDirectory(dir=root) as temp:
                directory = Path(temp)
                row = fetch(directory, item)
                if (
                    row["speakers"] != selected["speakers"]
                    or row["item"] != item
                ):
                    raise ValueError("Selected task changed")
                labels = collections.Counter(
                    cue["kind"]
                    for track in row["annotations"]
                    for cue in track["cues"]
                )
                for subtype, expected in selected["expected"].items():
                    label = f"Floor-taking {subtype.title()} Interruption"
                    if labels[label] != expected:
                        raise ValueError("Selected annotation counts changed")
                for stem in (name, name + "--1"):
                    src = files.contained_file(directory, f"{stem}.npz")
                    src.replace(test / src.name)
                files.write_json(receipt, {**row, **selected})
        path = files.contained_file(pending, receipt.name)
        row = json.loads(path.read_bytes())
        if row["item"] != item or any(row[k] != v for k, v in selected.items()):
            raise ValueError("Mismatched challenge receipt")
        sessions[name] = row
    for group in plan["strata"].values():
        cues = dict.fromkeys(cue_inventory.TARGETS, 0)
        eligible = cues.copy()
        for row in sessions.values():
            if row["item"] in group["items"]:
                for spans in row["events"].values():
                    for span in spans:
                        cues[span["kind"]] += 1
                        if span["step"] is not None:
                            eligible[span["kind"]] += 1
        group.update(cues=cues, eligible=eligible)
    manifest = {
        "evaluation_only": True,
        "reverse": True,
        "seed": identity["seed"],
        "seconds": None,
        "requested_per_source": len(sessions),
        "source_counts": {"turn": len(sessions)},
        "split_counts": {"test": len(sessions)},
        "probe_sha256": identity["probe_sha256"],
        "excluded_sha256": identity["excluded_sha256"],
        "revisions": {"turn": identity["revision"]},
        "selection_sha256": selection_hash,
        "sessions": sessions,
        "challenge": plan,
    }
    files.write_json(pending / "manifest.json", manifest)
    pending.rename(final)
