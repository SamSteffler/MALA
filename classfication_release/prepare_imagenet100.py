#!/usr/bin/env python3
"""Build an ImageNet-100 subset (ImageFolder layout) from ImageNet-1K.

Expected --src layout:   src/train/<wnid>/*.JPEG   and   src/val/<wnid>/*.JPEG
(if val is flat, pass --val-solution LOC_val_solution.csv from the Kaggle ILSVRC release)

Class choice: --classes-file (one wnid per line) or, by default, a deterministic
stride over the sorted wnids (1000 classes, n=100 -> every 10th class).
This is NOT the CMC ImageNet-100 list unless you pass that list via --classes-file.

Images are re-encoded with short side = --resize (default 160) to make data loading
cheap for 128x128 training. Use --resize 0 to symlink the original files instead.

Example:
  python prepare_imagenet100.py --src /path/ILSVRC/Data/CLS-LOC --dst ./data/imagenet100 \
      --max-train-per-class 500 --resize 160 --workers 8
"""
import argparse, csv, os, random, sys
from multiprocessing import Pool
from pathlib import Path
from PIL import Image

EXT = {".jpeg", ".jpg", ".png"}

def list_imgs(d: Path):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in EXT)

def process(job):
    src, dst, short = job
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return 1
    try:
        if short <= 0:
            os.symlink(os.path.abspath(src), dst); return 1
        with Image.open(src) as im:
            im = im.convert("RGB")
            w, h = im.size
            s = short / min(w, h)
            if s < 1:
                im = im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BICUBIC)
            im.save(dst, "JPEG", quality=90)
        return 1
    except Exception as e:
        print(f"[warn] {src}: {e}", file=sys.stderr); return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--classes-file", default=None)
    ap.add_argument("--n-classes", type=int, default=100)
    ap.add_argument("--max-train-per-class", type=int, default=500, help="0 = all (~1300)")
    ap.add_argument("--resize", type=int, default=160, help="short side in px; 0 = symlink originals")
    ap.add_argument("--val-solution", default=None, help="CSV (ImageId,PredictionString) if val is flat")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)

    train_dir, val_dir = src / "train", src / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        sys.exit(f"expected source directories {train_dir} and {val_dir}")
    if a.n_classes < 1:
        sys.exit("--n-classes must be positive")

    all_cls = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    if not all_cls:
        sys.exit(f"no class directories found under {train_dir}")
    if a.classes_file:
        with open(a.classes_file) as classes_file:
            classes = [line.strip() for line in classes_file if line.strip()]
        if len(classes) != len(set(classes)):
            sys.exit("--classes-file contains duplicate class names")
        missing = [c for c in classes if c not in all_cls]
        if missing: sys.exit(f"classes not found in src/train: {missing[:5]}...")
    else:
        if len(all_cls) < a.n_classes:
            sys.exit(f"requested {a.n_classes} classes, but found only {len(all_cls)}")
        stride = max(1, len(all_cls) // a.n_classes)
        classes = all_cls[::stride][:a.n_classes]
    if not classes:
        sys.exit("no classes selected")
    print(f"{len(classes)} classes (first: {classes[:3]})")
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "classes.txt").write_text("\n".join(classes) + "\n")

    rng = random.Random(a.seed); jobs = []
    for c in classes:
        (dst / "train" / c).mkdir(parents=True, exist_ok=True)
        imgs = list_imgs(train_dir / c)
        if not imgs:
            sys.exit(f"no training images found for class {c}")
        if a.max_train_per_class > 0 and len(imgs) > a.max_train_per_class:
            imgs = sorted(rng.sample(imgs, a.max_train_per_class))
        jobs += [(str(p), str(dst / "train" / c / (p.stem + ".jpg")), a.resize) for p in imgs]

    if any(p.is_dir() for p in val_dir.iterdir()):
        for c in classes:
            (dst / "val" / c).mkdir(parents=True, exist_ok=True)
            imgs = list_imgs(val_dir / c) if (val_dir / c).is_dir() else []
            if not imgs:
                sys.exit(f"no validation images found for class {c}")
            jobs += [(str(p), str(dst / "val" / c / (p.stem + ".jpg")), a.resize) for p in imgs]
    else:
        if not a.val_solution: sys.exit("val is flat: pass --val-solution LOC_val_solution.csv")
        cs = set(classes)
        for c in classes:
            (dst / "val" / c).mkdir(parents=True, exist_ok=True)
        for row in csv.DictReader(open(a.val_solution)):
            wnid = row["PredictionString"].split()[0]
            if wnid in cs:
                f = val_dir / (row["ImageId"] + ".JPEG")
                jobs.append((str(f), str(dst / "val" / wnid / (row["ImageId"] + ".jpg")), a.resize))

    print(f"processing {len(jobs)} images...")
    with Pool(a.workers) as pool:
        ok = sum(pool.imap_unordered(process, jobs, chunksize=64))
    ntr = sum(1 for _ in (dst / "train").rglob("*.jpg")); nva = sum(1 for _ in (dst / "val").rglob("*.jpg"))
    print(f"done: {ok}/{len(jobs)} ok | train={ntr} val={nva} | {dst}")

if __name__ == "__main__":
    main()
