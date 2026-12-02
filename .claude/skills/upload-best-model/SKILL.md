---
name: upload-best-model
description: Pick the best affordance model in data/runs/, point demos/README.md at it, and upload its checkpoint to the project's Google Drive "models" folder. Use when the user asks to upload, share, back up or publish the best/current model, after a training run beats the current best, or asks which model is best.
---

# Upload the best affordance model

Everything goes through `demos/best_model.py` (run from the repo root, uv env). It owns the
"Best affordance model" section of `demos/README.md`; read its docstring for the details.

## Steps

1. **Rank.** `uv run python demos/best_model.py`. It prints every run in `data/runs/`, with
   `*` on the current pointer, and refreshes the README section. If it says a different run
   is top-ranked, tell the user what each run scores (loss vs zero, peak hit) and ask before
   switching: the ranking compares runs evaluated on different recordings, so it's a
   judgement call. Switch with `--set auto` or `--set <run folder>`.
2. **Notes.** After switching, the README's `- **Notes:**` line for the new run is `TODO`.
   Ask the user what changed in that run (training data, settings) if it isn't clear from
   the conversation, and write one or two sentences there. The script keeps that line.
3. **Check the write remote.** `~/.local/bin/rclone listremotes` must list `glide_gdrive_rw:`.
   If it doesn't, or upload fails with an auth error, the user has to sign in themselves
   (browser): tell them to run `! uv run python demos/best_model.py setup`. Don't use the
   Google Drive connector to upload checkpoints: it sends the file inline as base64, and
   checkpoints are tens to hundreds of MB.
4. **Dry run, then upload.** `uv run python demos/best_model.py --upload --dry-run` and show
   the user what will be copied. Uploading publishes to a shared Drive folder, so confirm
   with the user unless they already asked for the upload in this request. Then
   `uv run python demos/best_model.py --upload`.
5. **Report.** Give the run name, its metrics, and the Drive folder link the README now
   shows. `demos/README.md` changed; commit only if the user asks.

## Facts

- Destination: Drive folder "models" (`1_8BxFjjM9oYaHT2CeIkn3-Oi02rFBK4L`, inside the project
  "Data" folder); each run goes in its own subfolder `models/<run>/`. Override with
  `GLIDE_MODELS_FOLDER`.
- Uploaded files: `best.pt`, `log.csv`, `curves.png`, `preview_best*.png`, and a generated
  `model_card.json` (metrics, sha256, git commit, date). Re-uploading skips unchanged files.
- `glide_gdrive` (used by `fetch_bags.sh`) is read-only and can't upload; `glide_gdrive_rw` is
  the separate remote with scope `drive`.
- Never upload anything else from `data/` (bags, robot filesystem copies) to Drive this way.
