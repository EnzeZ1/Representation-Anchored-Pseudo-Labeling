# SUPERSEDED — do not launch old UTKFace extra-batch experiment

The original task to train 18 UTKFace Dense-FRONT / EVEN / BACK runs on top of full-strength dense supervision **does not target the current two experimental questions**.

**Correct, current Codex task:** https://github.com/EnzeZ1/Representation-Anchored-Pseudo-Labeling/blob/experiments/utkface-dense-temporal-20261201/tasks/RSNA_DENSE_TUNING_AND_MATCHED_PLACEMENT.md

If already launched, preserve all existing artifacts; audit active jobs and prevent additional obsolete dispatch before any changes. **Do not stop the independently useful RSNA alpha sweep.** The new task covers a validation-tuned RSNA DENSE baseline and cross-method budget-matched RSNA EVEN placement controls.

This file remains only to redirect older Codex prompts that reference it.
