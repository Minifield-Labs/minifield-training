# From SkyCUA labels to d1 decisions

`records.parse(stage, row)` reads one JSON object from a
[pinned split](staging.md). Each row predicts one action. The initial
curriculum uses `grounding`, `action`, `handoff`, then `collaboration`.

## What d1 sees

`Record.image` is the lowercase SHA-256 of the current screenshot. The
loader retrieves that image using its digest. The original `width` and
`height` describe the image before resizing. The model receives the pixels
and `prompt`. It never receives the image ID as text.

The prompt contains the task mode, platform, user instruction and up to
3 prior canonical actions. The previous action can supply a page-change,
unchanged-screen or error signal. Typed history omits the payload. Native
calls that lack a canonical action are omitted.

During handoff and collaboration, the prompt can also contain an earlier
planner's instructions. The parser selects the native history event at
`handoff_index` when present. Otherwise it searches backwards. It keeps
numbered plan items or a designated one-line plan, up to 320 characters.
The extracted plan excludes the surrounding rationale and tool call.
The parser skips unstructured thoughts. Current teacher responses, corrected
actions, recovery flags, completion status and verification stay outside
the prompt.

## Targets

The operation IDs follow the
[SkyCUA v4 vocabulary](https://github.com/Accio-org/SkyCUA/blob/41490cd327296e3fdfae4b166487cea679f2cfa6/src/skycua/unified_actions.py).
ID 17 is `absent`. A `done` on a grounding row means the requested control
is missing. A task row uses `done` for completion. Later phases contain
both kinds of row.

| Field | Meaning |
| --- | --- |
| `point`, `end` | Click or drag start, then optional drag end. Divide x and y by 999. |
| `box` | Left, top, right, bottom as fractions of the original frame. A click alone supplies no box. |
| `key` | Combined index into 63 keys and 35 shortcuts. The operation distinguishes key from hotkey. |
| `direction`, `amount` | Index into up, down, left, right and index into 1 through 8. Scroll can omit its point. |
| `flags` | Clear, select, enter. Each flag is binary when present. |
| `text` | Exact string copied from the instruction or prior plan for typing or opening an app. |

Ignore `None` for missing spatial or text targets and `-1` for missing
discrete fields. If tokenization trims a copy target, mask that span before
computing the loss. A host must verify the selected span before execution.

## Routing supervision

The [upstream trainer](https://github.com/Accio-org/SkyCUA/blob/41490cd327296e3fdfae4b166487cea679f2cfa6/scripts/train_skycua.py#L1360-L1369)
uses `collaboration/compile.jsonl` as a length index for batching.
SkyCUA provides no direct target for returning control to the planner.
The `handoff` label is a proxy. It is 1 when a target is absent, the action
is `fail`, the keyboard input is unsupported, or a required payload cannot
be copied. It is 0 for a directly representable action. A recovery example
still teaches its recorded corrective action. A match to these labels
measures agreement with that rule. To measure routing quality, evaluate
actual planner interventions under a separate task protocol.
