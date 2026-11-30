"""Public project gallery: a static GitHub Pages site in docs/.

The site (docs/index.html) reads docs/gallery.json, so adding a project
is just: copy its images into docs/images/<id>/ and add an entry.

  python -m printshop.gallery add entry.json
      entry.json = {"id", "title", "date", "category", "made_for", "summary",
                    "story": [paragraphs], "specs": {label: value}, "tags": [...],
                    "status": "designed" | "printed",
                    "images": [{"file": "output/.../preview.png", "caption": "...",
                                "kind": "render" | "photo"}]}
  python -m printshop.gallery photo <id> photo.jpg --caption "Finished print"
      adds a real photo (shown first) and marks the project as printed
  python -m printshop.gallery list
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
DATA = DOCS / "gallery.json"
MAX_PX = 1600


def load() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def save(data: dict) -> None:
    data["entries"].sort(key=lambda e: (e.get("date", ""), e["id"]), reverse=True)
    DATA.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def store_image(src: Path, entry_id: str, name: str) -> str:
    """Copy an image into docs/images/<id>/ as a web-sized JPEG. Returns site-relative path."""
    out_dir = DOCS / "images" / entry_id
    out_dir.mkdir(parents=True, exist_ok=True)
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")   # phone photos: fix rotation
    im.thumbnail((MAX_PX, MAX_PX))
    dst = out_dir / f"{_slug(name)}.jpg"
    im.save(dst, "JPEG", quality=84, optimize=True, progressive=True)
    return f"images/{entry_id}/{dst.name}"


def add(entry: dict) -> dict:
    data = load()
    eid = entry["id"] = _slug(entry["id"])
    old = next((e for e in data["entries"] if e["id"] == eid), None)
    images = []
    for i, img in enumerate(entry.get("images", [])):
        if "file" in img:
            src = store_image(Path(img["file"]), eid, img.get("name") or f"{img.get('kind', 'render')}-{i + 1}")
            img = {k: v for k, v in img.items() if k not in ("file", "name")} | {"src": src}
        images.append(img)
    if old:  # keep real photos that were added earlier
        images = [im for im in old.get("images", []) if im.get("kind") == "photo"] + images
    entry["images"] = images
    data["entries"] = [e for e in data["entries"] if e["id"] != eid] + [entry]
    save(data)
    return entry


def add_photo(entry_id: str, file: Path, caption: str) -> dict:
    data = load()
    entry = next(e for e in data["entries"] if e["id"] == entry_id)
    n = sum(1 for im in entry["images"] if im.get("kind") == "photo") + 1
    src = store_image(file, entry_id, f"photo-{n}")
    photos = [im for im in entry["images"] if im.get("kind") == "photo"]
    others = [im for im in entry["images"] if im.get("kind") != "photo"]
    entry["images"] = photos + [{"src": src, "caption": caption, "kind": "photo"}] + others
    entry["status"] = "printed"
    save(data)
    return entry


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("entry_json")
    ph = sub.add_parser("photo")
    ph.add_argument("id")
    ph.add_argument("file")
    ph.add_argument("--caption", default="The finished print")
    sub.add_parser("list")
    args = p.parse_args(argv)
    if args.cmd == "add":
        e = add(json.loads(Path(args.entry_json).read_text(encoding="utf-8")))
        print(f"added {e['id']} ({len(e['images'])} images)")
    elif args.cmd == "photo":
        e = add_photo(args.id, Path(args.file), args.caption)
        print(f"{e['id']}: now {e['status']}, {len(e['images'])} images")
    else:
        for e in load()["entries"]:
            print(f"{e['date']}  {e['id']:<32} {e['status']:<9} {e['title']}")


if __name__ == "__main__":
    main()
