# Blog Bundle: Local Photo Culling (`qwen2.5vl:3b` vs `gemma3:4b`)

This folder contains **sanitized, publish-ready** files with no personal filenames, paths, handles, employer names, or raw image OCR text.

## Contents
- `blog_post.md` — full article ready to publish (Dev.to / Medium / personal site)
- `photo_culler.py` — clean standalone script using `gemma3:4b` (winner) with placeholder paths
- `summary_stats.json` — anonymized aggregate benchmark numbers

## Pre-Publish Privacy Checklist
- **Do NOT commit or share** `C:\maybe_delete\report_qwen.json`, `C:\maybe_delete_gemma\report_gemma.json`, `C:\maybe_delete_gemma\comparison.csv`, or `C:\maybe_delete_gemma\comparison.md` (they contain real local paths, sensitive filenames, and OCR text summaries).
- If adding screenshots to the post, crop/blur local usernames, folder names, and any private photo content.
- Use `..\requirements.txt` if linking dependencies alongside `photo_culler.py`.

## Running on the Remaining >50k Images with `gemma3:4b`
```powershell
# Example (replace with your chosen personal photo folders; excludes system/work dirs)
.\.venv\Scripts\python.exe .\blog\photo_culler.py `
  --roots "YOUR_PHOTOS_FOLDER_1" "YOUR_PHOTOS_FOLDER_2" `
  --recursive `
  --exclude-dirs "OneDrive" "Work"
```
Use `--dry-run` first if you want a report before moving files, and stop/restart anytime—`report.json` saves atomically after every single image.
