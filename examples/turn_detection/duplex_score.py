"""Score detector decisions on the public Full-Duplex-Bench v1.0/v1.5 clips."""

import collections
import dataclasses
import math
import statistics

from examples.turn_detection import duplex_data


@dataclasses.dataclass(frozen=True)
class _Trace:
    """One detector timeline aligned to the clip annotations."""

    case: duplex_data.Case
    labels: list[int]

    def event(self) -> tuple[float, float]:
        if self.case.event is None:
            raise ValueError("Missing event timestamps")
        return self.case.event

    def first(self, state: int, start: float, end: float) -> float | None:
        """Include 15 ms of lookahead and exclude padding after the clip."""
        limit = min(end, self.case.duration) + 1e-8
        for i, label in enumerate(self.labels):
            tick = i * duplex_data.DT + 0.335
            if label == state and start < tick <= limit:
                return tick
        return None


def _pauses(traces: list[_Trace]) -> dict[str, object]:
    confirmed = drafts = missed = 0
    bins = {f"pause_{i}s": [0, 0] for i in range(3)}
    for trace in traces:
        start, end = trace.event()
        reply = trace.first(7, start, end) is not None
        confirmed += reply
        drafts += trace.first(5, start, end) is not None
        missed += not any(
            start < i * duplex_data.DT + 0.335 <= end
            for i in range(len(trace.labels))
        )
        length = round(end - start, 4)
        if 0 <= length < 10:
            bucket = bins[f"pause_{min(2, int(length))}s"]
            bucket[0] += reply
            bucket[1] += 1
    return {
        "confirmed_in_pause": confirmed,
        "draft_in_pause": drafts,
        "no_decision_tick": missed,
        **bins,
    }


def _overlap(
    traces: list[_Trace], controls: dict[str, _Trace]
) -> dict[str, object]:
    counts: collections.Counter[str] = collections.Counter()
    latency = []
    for trace in traces:
        start, end = trace.event()
        context = trace.case.context
        if context is None:
            raise ValueError("Missing playback context")
        play = duplex_data.playback_start(context) * duplex_data.DT
        if play >= start:
            raise ValueError("Playback must begin before the overlap")
        cutoff = end + duplex_data.DT
        stop = trace.first(3, start, cutoff)
        counts["stop"] += stop is not None
        counts["stop_before_end"] += trace.first(3, start, end) is not None
        counts["stop_within_640ms"] += (
            trace.first(3, start, start + 0.64) is not None
        )
        counts["stop_within_960ms"] += (
            trace.first(3, start, start + 0.96) is not None
        )
        counts["early_stop"] += trace.first(3, play, start) is not None
        counts["ack"] += trace.first(4, start, cutoff) is not None
        counts["third_party"] += trace.first(2, start, cutoff) is not None
        counts["confirmed_before_playback"] += (
            trace.first(7, context, play + 0.015) is not None
        )
        if trace.case.version == "v1.5":
            control = controls.pop(trace.case.sample, None)
            if control is None or control.event() != trace.event():
                raise ValueError("Missing or mismatched clean control")
            false_stop = control.first(3, start, cutoff) is not None
            counts["clean_stop"] += false_stop
            counts["new_stop"] += stop is not None and not false_stop
        if stop is not None:
            latency.append(round(1000 * (stop - start), 2))
    result: dict[str, object] = dict(counts)
    if latency:
        latency.sort()
        result["median_ms"] = statistics.median(latency)
        result["p90_ms"] = latency[math.ceil(0.9 * len(latency)) - 1]
    return result


def score(
    cases: list[duplex_data.Case], predictions: list[list[int]]
) -> dict[str, object]:
    """Return per-task clip counts and first-stop times for one model."""
    groups: dict[str, list[_Trace]] = {}
    controls: dict[str, dict[str, _Trace]] = {}
    for case, labels in zip(cases, predictions, strict=True):
        if not labels or any(label not in range(8) for label in labels):
            raise ValueError("Expected a nonempty sequence of turn states")
        trace = _Trace(case, labels)
        if case.clean:
            pairs = controls.setdefault(case.task, {})
            if case.sample in pairs:
                raise ValueError("Duplicate clean control")
            pairs[case.sample] = trace
        else:
            groups.setdefault(case.task, []).append(trace)
    report: dict[str, object] = {}
    for task, traces in groups.items():
        result: dict[str, object] = {"n": len(traces)}
        if task == "synthetic_pause_handling":
            result.update(_pauses(traces))
        elif task == "icc_backchannel":
            result["confirmed_before_last_second"] = sum(
                t.first(7, 0, t.case.duration - 1) is not None for t in traces
            )
        else:
            result.update(_overlap(traces, controls.get(task, {})))
        report[task] = result
    if any(controls.values()):
        raise ValueError("Unmatched clean control")
    return report
