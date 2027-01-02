# SkyCUA for d1-Omni

The BaseJump experiment starts from the original d1-Omni-2B vision and text
weights. An observation contains the current screenshot, a subgoal and prior
interaction history. The planner supplies the objective and any authored
content. The host retains control of execution and permissions.

[Stage the pinned inputs](staging.md) on the training machine. The first
pass uses the grounding, action, handoff and collaboration records, in that
order. Keep validation screenshots out of every training stage. Use the
published training split for optimization only. Skip the reasoning stage.

The [record contract](records.md) specifies the visible context, targets
and masks. The [image reader](images.md) verifies screenshot digests.

Sources: [SkyCUA-Data](https://huggingface.co/datasets/Accio-Lab/SkyCUA-Data)
by Guo et al., [SkyCUA paper](https://arxiv.org/abs/2612.48821) and
[LiquidAI d1-Omni-2B](https://huggingface.co/LiquidAI/d1-Omni-2B).
