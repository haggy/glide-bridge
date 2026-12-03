---
name: best-model
description: Find, download, or upload the best affordance model. Use when the user asks which model is best, to fetch/download/pull/get the latest or best model from Google Drive (e.g. on a new machine), or to upload/share/back up/publish the best model; also after a training run finishes, to see whether it beats the current best.
---

# Best affordance model: rank, download, upload

Everything goes through `demos/best_model.py` (run from the repo root, uv env). It owns the
"Best affordance model" section of `demos/README.md`; read its docstring for details.
Drive folder: "models" (`1_8BxFjjM9oYaHT2CeIkn3-Oi02rFBK4L`, inside the project "Data"
folder). Each uploaded run is in `models/<run>/`; `models/BEST.json` names the current best.

## Download the latest best (e.g. on another laptop)

1. `~/.local/bin/rclone listremotes` must list `glide_gdrive:` (the read-only bag remote) or
   `glide_gdrive_rw:`. If neither, or rclone reports an expired token, the user signs in
   themselves: `! ./fetch_bags.sh setup`.
2. `uv run python demos/best_model.py --download` (or `--download <run>` for a specific one).
   It reads `BEST.json`, copies `models/<run>/` into `data/runs/<run>/`, skips files already
   there, and checks `best.pt` against the card's sha256. A mismatch exits 1: report it and
   don't use the file.
3. Tell the user the run name, its metrics (printed), and how to use it:
   `AFFORDANCE_CKPT=data/runs/<run>/best.pt ./demos/stream_demo.sh BAG`, or
   `--affordance data/runs/<run>/best.pt` for the viewer. Download doesn't edit the README;
   if the user wants this machine's ranking updated, run `uv run python demos/best_model.py`.

## Rank / pick the best

`uv run python demos/best_model.py` prints every local run (`*` = the README's pointer) and
refreshes the README section. If it says another run is top-ranked, show the user both
runs' scores (loss vs zero, peak hit) and ask before switching: runs are evaluated on
different recordings, so it's a judgement call. Switch with `--set auto` or `--set <run>`,
then fill the run's `- **Notes:**` line in the README (what changed in that run; ask if
it isn't clear). The script keeps that line.

## Upload

1. Needs the write remote `glide_gdrive_rw:` (`rclone listremotes`). If it's missing or auth
   fails, the user runs `! uv run python demos/best_model.py setup` (browser sign-in).
2. `uv run python demos/best_model.py --upload --dry-run`, show the user what will be
   copied, and confirm unless they already asked for the upload in this request. Uploading
   publishes to a shared folder and moves `BEST.json`, which is what other machines download.
3. `uv run python demos/best_model.py --upload`, then report the run and the Drive link the
   README now shows. `demos/README.md` changed; commit only if the user asks.

## Rules

- Never move checkpoints through the Google Drive connector: it sends files inline as
  base64, and checkpoints are 10-260 MB. Use the script (rclone).
- Never upload anything else from `data/` (bags, robot filesystem copies) this way.
- Both remotes use rclone's shared Google client_id, which is being retired during 2026; if
  auth or quota errors start, see the client_id note in CLAUDE.md ("Getting data").
