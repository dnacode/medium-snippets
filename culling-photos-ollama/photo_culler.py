"""Standalone local photo culler using Ollama (Gemma 3 4B primary).

Categories:
  - keep:        clear, usable personal photo (left in place)
  - informative: infographics, quotes, text-heavy screenshots, diagrams, notes
  - unclear:     blurry, dark, overexposed, accidental, or hard-to-read shots
  - redundant:   lower-ranked copy from a perceptually similar group

Features:
  - Atomic same-drive os.rename moves (never silently creates duplicate copies)
  - Resumable JSON state saved atomically after every image and group
  - Skips OS/cache/emoji directories, macOS ._* metadata, tiny icons, and
    Windows cloud-only placeholders (OneDrive / iCloud)
  - Description-first JSON schema + 2-pass A/B order-swap check for pairs
  - Captures Ollama per-call timing metrics for benchmarking
"""

import argparse
import base64
import errno
import json
import os
import shutil
from collections import Counter
from datetime import datetime
from io import BytesIO
from pathlib import Path

import cv2
import imagehash
import numpy as np
import requests
from PIL import Image, ImageOps
from tqdm import tqdm

# --- CONFIGURATION (edit paths for your machine) ---
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "gemma3:4b"
DEFAULT_OUTPUT_DIR = Path("./maybe_delete_gemma")

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
CLASSIFY_IMAGE_SIZE = 512
COMPARE_IMAGE_SIZE = 768
SHARPNESS_MAX_SIZE = 1024
MIN_DIMENSION = 200
MIN_FILE_BYTES = 5 * 1024
BATCH_SIZE = 4
HASH_THRESHOLD = 10
REQUEST_TIMEOUT = 180

SKIP_DIR_NAMES = {
    "windows",
    "program files",
    "program files (x86)",
    "programdata",
    "$recycle.bin",
    "system volume information",
    "recovery",
    "perflogs",
    "maybe_delete",
    "maybe_delete_gemma",
    "appdata",
    "node_modules",
    ".venv",
    "venv",
    "site-packages",
    ".git",
    ".cache",
    "__pycache__",
    "twemoji",
}

# Windows file attribute flags for cloud-only placeholders
FILE_ATTRIBUTE_OFFLINE = 0x1000
FILE_ATTRIBUTE_RECALL_ON_OPEN = 0x00040000
FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x00400000

CLASSIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "description": {"type": "string"},
        "category": {"type": "string", "enum": ["keep", "unclear", "informative"]},
        "reason": {"type": "string"},
    },
    "required": ["description", "category", "reason"],
}

COMPARE_SCHEMA = {
    "type": "object",
    "properties": {
        "comparison_notes": {"type": "string"},
        "keep_index": {"type": "integer"},
        "reason": {"type": "string"},
    },
    "required": ["comparison_notes", "keep_index", "reason"],
}


def is_cloud_placeholder(path: Path) -> bool:
    try:
        attrs = getattr(os.stat(path), "st_file_attributes", 0)
        return bool(
            attrs
            & (
                FILE_ATTRIBUTE_OFFLINE
                | FILE_ATTRIBUTE_RECALL_ON_OPEN
                | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
            )
        )
    except OSError:
        return True


def collect_images(
    roots: list[Path],
    recursive: bool = True,
    exclude_dirs: set[str] | None = None,
    limit: int | None = None,
) -> tuple[list[Path], int]:
    skip = SKIP_DIR_NAMES | {d.lower() for d in (exclude_dirs or set())}
    found: list[Path] = []
    skipped_cloud = 0

    for root in roots:
        if not root.exists():
            print(f"Skipping missing path: {root}")
            continue
        walker = (
            os.walk(root, topdown=True)
            if recursive
            else [(str(root), [], [p.name for p in root.iterdir() if p.is_file()])]
        )
        for dirpath, dirs, files in walker:
            dirs[:] = sorted(
                d for d in dirs if d.lower() not in skip and not d.startswith(".")
            )
            for name in sorted(files):
                if name.startswith("._"):
                    continue
                p = Path(dirpath) / name
                if p.suffix.lower() not in EXTENSIONS:
                    continue
                if is_cloud_placeholder(p):
                    skipped_cloud += 1
                    continue
                try:
                    if p.stat().st_size < MIN_FILE_BYTES:
                        continue
                except OSError:
                    continue
                found.append(p)
                if limit and len(found) >= limit:
                    return found, skipped_cloud

    return found, skipped_cloud


def open_rgb(image_path: Path) -> Image.Image:
    with Image.open(image_path) as raw:
        img = ImageOps.exif_transpose(raw)
        if img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        ):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            return bg
        return img.convert("RGB")


def encode_b64(image_path: Path, max_size: int) -> str:
    img = open_rgb(image_path)
    img.thumbnail((max_size, max_size))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def sharpness_and_size(image_path: Path) -> tuple[float, int, int]:
    """Unicode-safe sharpness scoring via Pillow + NumPy."""
    img = open_rgb(image_path)
    w, h = img.size
    gray = img.convert("L")
    gray.thumbnail((SHARPNESS_MAX_SIZE, SHARPNESS_MAX_SIZE))
    score = float(cv2.Laplacian(np.array(gray), cv2.CV_64F).var())
    return score, w, h


def save_json_atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def move_file_no_copy(
    src: Path, out_dir: Path, category: str
) -> tuple[str | None, str, str | None]:
    """Move atomically on same drive without leaving duplicate copies on failure."""
    dest_dir = out_dir / category
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    counter = 1
    while dest.exists():
        dest = dest_dir / f"{src.stem}_{counter}{src.suffix}"
        counter += 1

    try:
        os.rename(str(src), str(dest))
        return str(dest), "moved", None
    except OSError as e:
        if getattr(e, "errno", None) == errno.EXDEV:
            try:
                shutil.move(str(src), str(dest))
                return str(dest), "moved", None
            except OSError as move_err:
                return None, "move_blocked", str(move_err)
        return None, "move_blocked", str(e)


def ollama_chat(
    model: str, prompt: str, images_b64: list[str], schema: dict
) -> tuple[dict, dict]:
    payload = {
        "model": model,
        "stream": False,
        "format": schema,
        "options": {"num_ctx": 8192, "temperature": 0},
        "messages": [{"role": "user", "content": prompt, "images": images_b64}],
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    raw = resp.json()
    metrics = {
        "total_s": round(raw.get("total_duration", 0) / 1e9, 2),
        "load_s": round(raw.get("load_duration", 0) / 1e9, 2),
        "prompt_eval_count": raw.get("prompt_eval_count", 0),
        "prompt_eval_s": round(raw.get("prompt_eval_duration", 0) / 1e9, 2),
        "eval_count": raw.get("eval_count", 0),
        "eval_s": round(raw.get("eval_duration", 0) / 1e9, 2),
    }
    return json.loads(raw["message"]["content"]), metrics


def classify_single(model: str, path: Path, sharp: float, dims: tuple[int, int]) -> dict:
    b64 = encode_b64(path, CLASSIFY_IMAGE_SIZE)
    prompt = (
        "Inspect this single image carefully. First describe literally what is in the image "
        "(do not invent people or expressions if none are present).\n"
        f"Technical metadata: resolution {dims[0]}x{dims[1]}, Laplacian sharpness {sharp:.1f} "
        "(higher usually means sharper, though text/noise can raise it).\n\n"
        "Assign exactly one category:\n"
        '- "informative": infographics, quotes, text-heavy screenshots, diagrams, slides, '
        "charts, flyers, receipts, reservation confirmations, notes, or documents.\n"
        '- "unclear": blurry, out of focus, heavy motion blur, badly underexposed/overexposed, '
        "corrupted, accidental pocket shots, or visually hard to make out.\n"
        '- "keep": clear, usable personal photo (people, scenery, food, pets, objects) with '
        "little/no text overlay.\n\n"
        "Respond ONLY with JSON matching the schema."
    )
    res, metrics = ollama_chat(model, prompt, [b64], CLASSIFY_SCHEMA)
    cat = str(res.get("category", "keep")).strip().lower()
    if cat not in ("keep", "unclear", "informative"):
        cat = "keep"
    return {
        "description": str(res.get("description", "")).strip(),
        "category": cat,
        "reason": str(res.get("reason", "")).strip(),
        "metrics": metrics,
    }


def compare_batch(
    model: str, batch_keys: list[str], disk_map: dict[str, Path], sharp_map: dict[str, float]
) -> tuple[str, str, str, dict]:
    images_b64 = [encode_b64(disk_map[k], COMPARE_IMAGE_SIZE) for k in batch_keys]
    notes = [
        f"Image {i} ({Path(k).name}): sharpness {sharp_map.get(k, 0.0):.1f}"
        for i, k in enumerate(batch_keys, start=1)
    ]
    prompt = (
        f"You are comparing {len(batch_keys)} visually similar images to pick the single best copy.\n"
        f"Technical sharpness hints (higher is sharper): {'; '.join(notes)}.\n\n"
        "Step 1: In comparison_notes, briefly note concrete differences across EACH image.\n"
        f"Step 2: Set keep_index to an integer from 1 to {len(batch_keys)} for the single best image.\n"
        "Do NOT default to the first image unless it is genuinely better.\n"
        "Step 3: Give a short specific reason grounded in the actual image content.\n"
        "Respond ONLY with JSON matching the schema."
    )
    res, metrics = ollama_chat(model, prompt, images_b64, COMPARE_SCHEMA)
    try:
        idx = int(res.get("keep_index", 1)) - 1
    except (TypeError, ValueError):
        idx = 0
    if not (0 <= idx < len(batch_keys)):
        idx = 0
    return batch_keys[idx], str(res.get("reason", "")), str(res.get("comparison_notes", "")), metrics


def evaluate_group_unbiased(
    model: str, group_keys: list[str], disk_map: dict[str, Path], sharp_map: dict[str, float]
) -> dict:
    if len(group_keys) == 2:
        a, b = group_keys
        w1, r1, n1, m1 = compare_batch(model, [a, b], disk_map, sharp_map)
        w2, r2, n2, m2 = compare_batch(model, [b, a], disk_map, sharp_map)
        if w1 == w2:
            loser = b if w1 == a else a
            return {
                "winner": w1,
                "redundant": [(loser, f"{r1} (confirmed in reversed order)")],
                "ties": [],
                "notes": f"Pass1(AB)->{Path(w1).name}: {n1} | Pass2(BA)->{Path(w2).name}: {n2}",
                "metrics": [m1, m2],
            }
        return {
            "winner": None,
            "redundant": [],
            "ties": [a, b],
            "notes": f"ORDER-SWAP TIE: Pass1(AB)->{Path(w1).name} vs Pass2(BA)->{Path(w2).name}",
            "metrics": [m1, m2],
        }

    remaining = list(group_keys)
    rejected: list[tuple[str, str]] = []
    metrics_list: list[dict] = []
    champ = remaining.pop(0)
    while remaining:
        batch = [champ] + remaining[: BATCH_SIZE - 1]
        remaining = remaining[BATCH_SIZE - 1 :]
        w, reason, _, m = compare_batch(model, batch, disk_map, sharp_map)
        metrics_list.append(m)
        for k in batch:
            if k != w:
                rejected.append((k, f"{reason} (round winner: {Path(w).name})"))
        champ = w
    return {"winner": champ, "redundant": rejected, "ties": [], "notes": "", "metrics": metrics_list}


def main():
    parser = argparse.ArgumentParser(description="Resumable local photo culler with Ollama")
    parser.add_argument("--roots", nargs="+", required=True, help="Folders to scan")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--exclude-dirs", nargs="*", default=[], help="Extra directory names to skip")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="Classify and report without moving files")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"

    state = {
        "model": args.model,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "images": {},
        "groups": [],
    }
    if report_path.exists():
        loaded = json.loads(report_path.read_text(encoding="utf-8"))
        if loaded.get("model") == args.model:
            state = loaded

    raw_paths, skipped_cloud = collect_images(
        [Path(r) for r in args.roots],
        recursive=args.recursive,
        exclude_dirs=set(args.exclude_dirs),
        limit=args.limit,
    )
    print(f"Found {len(raw_paths)} local images (skipped {skipped_cloud} cloud-only placeholders).")

    hashes, sharp_map, dim_map, disk_map = [], {}, {}, {}
    for p in tqdm(raw_paths, desc="Hashing"):
        try:
            sharp, w, h = sharpness_and_size(p)
            if w < MIN_DIMENSION or h < MIN_DIMENSION:
                continue
            with Image.open(p) as raw:
                ph = imagehash.phash(ImageOps.exif_transpose(raw))
            k = str(p)
            hashes.append((k, ph))
            sharp_map[k], dim_map[k], disk_map[k] = sharp, (w, h), p
        except Exception as e:
            print(f"Skipping {p.name}: {e}")

    groups, visited = [], set()
    for i, (ki, hi) in enumerate(hashes):
        if i in visited:
            continue
        grp = [ki]
        visited.add(i)
        for j in range(i + 1, len(hashes)):
            if j not in visited and hi - hashes[j][1] <= HASH_THRESHOLD:
                grp.append(hashes[j][0])
                visited.add(j)
        if len(grp) > 1:
            groups.append(grp)

    for k in tqdm([k for k, _ in hashes if k not in state["images"]], desc=f"Classifying ({args.model})"):
        try:
            info = classify_single(args.model, disk_map[k], sharp_map[k], dim_map[k])
            info.update({
                "sharpness": round(sharp_map[k], 1),
                "resolution": f"{dim_map[k][0]}x{dim_map[k][1]}",
                "redundant_of": None,
                "order_tie": False,
                "current_path": str(disk_map[k]),
                "moved_to": None,
                "move_status": None,
            })
            if not args.dry_run and info["category"] in ("unclear", "informative"):
                moved_to, status, err = move_file_no_copy(disk_map[k], out_dir, info["category"])
                info["move_status"] = status
                if moved_to:
                    info["moved_to"] = info["current_path"] = moved_to
                elif err:
                    info["move_error"] = err
            state["images"][k] = info
        except Exception as e:
            state["images"][k] = {"category": "error", "reason": str(e)}
        save_json_atomic(report_path, state)

    done_groups = {tuple(g["members"]) for g in state["groups"]}
    for grp in groups:
        if tuple(grp) in done_groups:
            continue
        grp_disk = {
            k: Path(state["images"].get(k, {}).get("current_path") or disk_map[k])
            for k in grp
        }
        res = evaluate_group_unbiased(args.model, grp, grp_disk, sharp_map)
        state["groups"].append({
            "members": grp,
            "winner": res["winner"],
            "redundant": [k for k, _ in res["redundant"]],
            "ties": res["ties"],
            "notes": res["notes"],
            "metrics": res["metrics"],
        })
        for loser, reason in res["redundant"]:
            info = state["images"][loser]
            info["redundant_of"] = Path(res["winner"]).name
            info["redundant_reason"] = reason
            if not args.dry_run:
                src = Path(info.get("current_path") or disk_map[loser])
                moved_to, status, err = move_file_no_copy(src, out_dir, "redundant")
                info["move_status"] = status
                if moved_to:
                    info["moved_to"] = info["current_path"] = moved_to
                elif err:
                    info["move_error"] = err
        for tk in res["ties"]:
            state["images"][tk]["order_tie"] = True
        save_json_atomic(report_path, state)

    counts = Counter(v.get("category", "error") for v in state["images"].values())
    counts["redundant"] = sum(1 for v in state["images"].values() if v.get("redundant_of"))
    counts["order_swap_tie"] = sum(1 for v in state["images"].values() if v.get("order_tie"))
    state["summary"] = dict(counts)
    save_json_atomic(report_path, state)
    print(f"Done! Summary: {state['summary']}")


if __name__ == "__main__":
    main()
