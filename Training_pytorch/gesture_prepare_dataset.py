# ============================================================
# gesture_prepare_dataset.py      (STEP 1 for the [10.1] gesture branch of train10.1_gesture.py)
#
#   images sorted into one folder per class, from one or more sources
#       <src>/rock/*.jpg   <src>/paper/*.jpg   <src>/scissors/*.jpg   ...
#   -> MediaPipe Hand Landmarker            (21 landmarks x (x, y, z) per image)
#   -> gesture_landmarks.landmarks_to_features()   (63 values: wrist-relative, chirality-canonical, unit scale)
#   -> train / test split (stratified per source and class, or the source's own split)
#   -> <out>.npz            X_train, y_train, X_test, y_test, class_names, feature_spec
#                           (+ file name, handedness and source tag of every sample)
#      <out>_preview.png    a few skeletons per class, to eyeball the extraction
#      <out>_summary.csv    per source and class: images / hands detected / train / test
#
# Sources (repeatable and freely mixed; classes are matched by folder name, ignoring case):
#   --src PATH          split automatically (stratified per source and class, --test-frac, --seed)
#   --src-train PATH    every image of this source goes to the train split
#   --src-test PATH     every image of this source goes to the test split
#   --download          MediaPipe's rock-paper-scissors sample: none, paper, rock, scissors (photos), auto split
#   --download-moroney  Laurence Moroney's Rock Paper Scissors set: paper, rock, scissors (CGI renders,
#                       CC BY 2.0). His own training set -> train, his own test set -> test. Keeping his
#                       split matters: a random split would put near-identical renders of the same
#                       hand model on both sides and overstate test accuracy.
#
#   python gesture_prepare_dataset.py --download                                   # sample set only
#   python gesture_prepare_dataset.py --download --download-moroney \
#          --out ./data/gesture/rps_combined_landmarks.npz                         # sample + Moroney
#   python gesture_prepare_dataset.py --src ./data/gesture/my_gestures             # your own photos
#   python gesture_prepare_dataset.py --download --limit 20                        # quick smoke test
# Then set GESTURE_CFG["npz_path"] in train10.1_gesture.py to the --out path.
#
# Requires: pip install mediapipe   (only this script needs it; training does not).
#   On this lab machine (WSL1 on an ARM Mac) use  pip install "mediapipe==0.10.14":
#   mediapipe 1.x crashes with "Illegal instruction" when the HandLandmarker is created, because
#   its native code reads ARM ID registers (MIDR_EL1) that WSL1 does not emulate.
# ============================================================

import argparse
import csv
import os
import random
import sys
import time
import urllib.request
import zipfile

import numpy as np
from PIL import Image, ImageOps

import gesture_landmarks as GL

RPS_URL = "https://storage.googleapis.com/mediapipe-tasks/gesture_recognizer/rps_data_sample.zip"
MORONEY_TRAIN_URL = "https://storage.googleapis.com/learning-datasets/rps.zip"
MORONEY_TEST_URL = "https://storage.googleapis.com/learning-datasets/rps-test-set.zip"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_SRC = "./data/gesture/rps_data_sample"
DEFAULT_OUT = "./data/gesture/rps_data_sample_landmarks.npz"
DEFAULT_MODEL = "./data/gesture/hand_landmarker.task"


# ------------------------------------------------------------
# files
# ------------------------------------------------------------
def download(url, dst, label):
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    print(f"[Download] {label}\n           {url}\n        -> {dst}")
    tmp = dst + ".part"
    last = [-1]

    def hook(blocks, block_size, total):   # one line per 10 %, so logs / redirected output stay readable
        if total > 0:
            pct = min(blocks * block_size * 100 // total, 100)
            if pct // 10 > last[0]:
                last[0] = pct // 10
                print(f"           {pct:3d}%  ({min(blocks * block_size, total) / 1e6:.1f} / {total / 1e6:.1f} MB)")

    urllib.request.urlretrieve(url, tmp, reporthook=hook)
    os.replace(tmp, dst)
    return dst


def list_classes(root):
    """[(class_name, [image paths]), ...] for every sub-folder of `root` holding images, sorted by name."""
    out = []
    for name in sorted(os.listdir(root)):
        d = os.path.join(root, name)
        if not os.path.isdir(d) or name.startswith((".", "_")):
            continue
        files = sorted(os.path.join(d, f) for f in os.listdir(d)
                       if os.path.splitext(f)[1].lower() in IMAGE_EXTS and not f.startswith("."))
        if files:
            out.append((name, files))
    return out


def find_class_root(start, max_depth=3):
    """Descend from `start` until a folder with >= 2 image-holding sub-folders is found (None if not)."""
    if not os.path.isdir(start):
        return None
    if len(list_classes(start)) >= 2:
        return start
    if max_depth == 0:
        return None
    for name in sorted(os.listdir(start)):
        sub = os.path.join(start, name)
        if os.path.isdir(sub) and not name.startswith((".", "_")):
            found = find_class_root(sub, max_depth - 1)
            if found:
                return found
    return None


def fetch_zip(url, data_dir, zip_name, label):
    """Download `url` to data_dir/zip_name once, unpack it once, return the folder holding the class folders."""
    zip_path = os.path.join(data_dir, zip_name)
    if not os.path.exists(zip_path):
        download(url, zip_path, label)
    else:
        print(f"[Download] using existing {zip_path}")
    with zipfile.ZipFile(zip_path) as z:
        tops = sorted({n.split("/")[0] for n in z.namelist() if n and not n.startswith(("__MACOSX", "."))})
        if len(tops) == 1:                   # normal case: the zip holds one top folder
            dest, target = data_dir, os.path.join(data_dir, tops[0])
        else:                                # loose files: unpack into a folder named after the zip
            dest = target = os.path.join(data_dir, os.path.splitext(zip_name)[0])
        if find_class_root(target) is None:
            print(f"[Unpack]   {zip_path} -> {target}")
            z.extractall(dest)
    root = find_class_root(target)
    if root is None:
        sys.exit(f"[Error] {zip_path} did not unpack into <class>/<images> folders")
    return root


def load_rgb(path):
    """Image file -> RGB uint8 array. Honors EXIF rotation; transparent pixels become white."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
        return np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8))


# ------------------------------------------------------------
# MediaPipe wrapper: Tasks API first, legacy mp.solutions.hands as fallback
# ------------------------------------------------------------
def _preload_gles():
    """MediaPipe's vision tasks are linked against libGLESv2.so.2 (Mesa / libglvnd) even when they run
    on the CPU. If the system copy is missing (Ubuntu fix: `sudo apt-get install libgles2`), load a
    copy placed under <venv>/lib/syslibs/ instead, so the import works without root."""
    import ctypes
    try:
        ctypes.CDLL("libGLESv2.so.2", mode=ctypes.RTLD_GLOBAL)
        return "system"
    except OSError:
        pass
    local = os.path.join(sys.prefix, "lib", "syslibs", "libGLESv2.so.2")
    if os.path.exists(local):
        ctypes.CDLL(local, mode=ctypes.RTLD_GLOBAL)
        return local
    print("[Warning] libGLESv2.so.2 not found; if MediaPipe fails to load run:  sudo apt-get install libgles2")
    return None


class HandLandmarkExtractor:
    """detect(rgb uint8 HxWx3) -> (points (21, 3) float32, handedness 'Left'/'Right'/None, score) or None."""

    def __init__(self, backend="auto", model_path=DEFAULT_MODEL, max_hands=1, min_conf=0.5):
        _preload_gles()
        import mediapipe as mp
        self.mp = mp
        self.version = getattr(mp, "__version__", "?")
        self.backend = None
        self.model_path = None
        errors = []
        if backend in ("auto", "tasks"):
            try:
                self._init_tasks(model_path, max_hands, min_conf)
                self.backend = "tasks"
            except Exception as e:      # noqa: BLE001 - report and try the other backend
                errors.append(f"tasks: {e!r}")
                if backend == "tasks":
                    raise
        if self.backend is None and backend in ("auto", "legacy"):
            try:
                self._init_legacy(max_hands, min_conf)
                self.backend = "legacy"
            except Exception as e:      # noqa: BLE001
                errors.append(f"legacy: {e!r}")
        if self.backend is None:
            raise RuntimeError("no usable MediaPipe backend: " + " | ".join(errors))

    # --- Tasks API (mediapipe >= 0.10) ---
    def _init_tasks(self, model_path, max_hands, min_conf):
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision as mp_vision
        if not os.path.exists(model_path):
            download(MODEL_URL, model_path, "MediaPipe hand_landmarker.task model")
        opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=int(max_hands),
            min_hand_detection_confidence=float(min_conf),
            min_hand_presence_confidence=float(min_conf),
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(opts)
        self.model_path = model_path

    def _detect_tasks(self, rgb):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        r = self._landmarker.detect(image)
        if not r.hand_landmarks:
            return None
        hands = []
        for k, lms in enumerate(r.hand_landmarks):
            cat = r.handedness[k][0] if (r.handedness and r.handedness[k]) else None
            pts = np.array([[l.x, l.y, l.z] for l in lms], dtype=np.float32)
            hands.append((pts, cat.category_name if cat else None, float(cat.score) if cat else 0.0))
        return max(hands, key=lambda h: h[2])

    # --- legacy mp.solutions (older mediapipe) ---
    def _init_legacy(self, max_hands, min_conf):
        hands_mod = self.mp.solutions.hands
        self._hands = hands_mod.Hands(static_image_mode=True, max_num_hands=int(max_hands),
                                      min_detection_confidence=float(min_conf))
        self.model_path = "mp.solutions.hands (bundled)"

    def _detect_legacy(self, rgb):
        r = self._hands.process(rgb)
        if not r.multi_hand_landmarks:
            return None
        hands = []
        for k, lms in enumerate(r.multi_hand_landmarks):
            cat = r.multi_handedness[k].classification[0] if r.multi_handedness else None
            pts = np.array([[l.x, l.y, l.z] for l in lms.landmark], dtype=np.float32)
            hands.append((pts, cat.label if cat else None, float(cat.score) if cat else 0.0))
        return max(hands, key=lambda h: h[2])

    def detect(self, rgb):
        return self._detect_tasks(rgb) if self.backend == "tasks" else self._detect_legacy(rgb)

    def close(self):
        obj = getattr(self, "_landmarker", None) or getattr(self, "_hands", None)
        if obj is not None and hasattr(obj, "close"):
            obj.close()


# ------------------------------------------------------------
# outputs
# ------------------------------------------------------------
def save_preview(png_path, X, y, source, class_names, per_class=4):
    """Rows = classes, columns = samples spread evenly over the class (so every source shows up)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n_cls = len(class_names)
    fig = plt.figure(figsize=(per_class * 2.0, n_cls * 2.2))
    for ci in range(n_cls):
        idx_all = np.where(y == ci)[0]
        if len(idx_all) == 0:
            continue
        picks = np.unique(np.linspace(0, len(idx_all) - 1, min(per_class, len(idx_all))).round().astype(int))
        for k, i in enumerate(idx_all[picks]):
            ax = fig.add_subplot(n_cls, per_class, ci * per_class + k + 1)
            title = f"{class_names[ci]}\n{source[i]}" if k == 0 else f"\n{source[i]}"
            GL.plot_skeleton(ax, X[i], title=title, fontsize=8)
    fig.suptitle("Landmark features after normalisation (train split)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="images sorted by class -> MediaPipe hand landmarks -> .npz for train10.1_gesture.py")
    ap.add_argument("--src", action="append", default=[], metavar="PATH",
                    help="folder with one sub-folder of images per class; split automatically (repeatable)")
    ap.add_argument("--src-train", action="append", default=[], metavar="PATH",
                    help="like --src, but every image goes to the train split (repeatable)")
    ap.add_argument("--src-test", action="append", default=[], metavar="PATH",
                    help="like --src, but every image goes to the test split (repeatable)")
    ap.add_argument("--download", action="store_true",
                    help="add MediaPipe's rock-paper-scissors sample (none/paper/rock/scissors), auto split")
    ap.add_argument("--download-moroney", action="store_true",
                    help="add Laurence Moroney's Rock Paper Scissors set (CGI, CC BY 2.0), keeping his train/test split")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output .npz (set GESTURE_CFG['npz_path'] to it)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="hand_landmarker.task path (auto-downloaded if missing)")
    ap.add_argument("--backend", choices=["auto", "tasks", "legacy"], default="auto")
    ap.add_argument("--max-hands", type=int, default=1, help="hands to look for per image (the best-scored one is used)")
    ap.add_argument("--min-conf", type=float, default=0.5, help="MediaPipe detection / presence confidence")
    ap.add_argument("--test-frac", type=float, default=0.2, help="fraction held out for testing from auto-split sources")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0,
                    help="use at most this many images per class and source, picked at random with --seed (0 = all)")
    ap.add_argument("--preview", type=int, default=4, help="skeletons per class in the preview PNG (0 = none)")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)

    # ---- collect sources: (folder, split) with split in {"auto", "train", "test"}
    sources = []
    if args.download:
        sources.append((fetch_zip(RPS_URL, out_dir, "rps_data_sample.zip",
                                  "MediaPipe rock-paper-scissors sample images"), "auto"))
    if args.download_moroney:
        sources.append((fetch_zip(MORONEY_TRAIN_URL, out_dir, "rps.zip",
                                  "Laurence Moroney's Rock Paper Scissors, training set"), "train"))
        sources.append((fetch_zip(MORONEY_TEST_URL, out_dir, "rps-test-set.zip",
                                  "Laurence Moroney's Rock Paper Scissors, test set"), "test"))
    sources += [(p, "auto") for p in args.src] + [(p, "train") for p in args.src_train] + [(p, "test") for p in args.src_test]
    if not sources:
        sources = [(DEFAULT_SRC, "auto")]

    resolved, tags = [], []
    for path, split in sources:
        root = find_class_root(path)
        if root is None:
            sys.exit(f"[Error] no class sub-folders with images under '{path}'.\n"
                     f"        Expected layout: <src>/<class_name>/*.jpg  (or use --download / --download-moroney)")
        tag, base, k = os.path.basename(os.path.normpath(root)), os.path.basename(os.path.normpath(root)), 2
        while tag in tags:
            tag, k = f"{base}_{k}", k + 1
        resolved.append((root, split))
        tags.append(tag)

    extractor = HandLandmarkExtractor(args.backend, args.model, args.max_hands, args.min_conf)
    print(f"[MediaPipe] version {extractor.version}, backend={extractor.backend}, model={extractor.model_path}")

    # ---- extract landmarks, source by source
    rng = random.Random(args.seed)
    display = {}                 # class key (lower case) -> first spelling seen
    feats, keys, srcs, splits, files, handed = [], [], [], [], [], []
    stats = []                   # (source index, class key, images, hands detected)
    for si, ((root, split), tag) in enumerate(zip(resolved, tags)):
        classes = list_classes(root)
        role = "auto split" if split == "auto" else f"{split} only"
        print(f"[Source] {tag}  ({role})  {os.path.abspath(root)}")
        for cname, paths in classes:
            key = cname.lower()
            display.setdefault(key, cname)
            if 0 < args.limit < len(paths):
                paths = sorted(rng.sample(paths, args.limit))
            n_det = 0
            for j, p in enumerate(paths):
                try:
                    rgb = load_rgb(p)
                except Exception as e:      # noqa: BLE001 - unreadable file, skip it
                    print(f"\n  [skip] {p}: {e}")
                    continue
                r = extractor.detect(rgb)
                if r is not None:
                    pts, hd, _score = r
                    feats.append(GL.landmarks_to_features(pts))
                    keys.append(key)
                    srcs.append(si)
                    splits.append(split)
                    files.append(f"{tag}/{os.path.relpath(p, root)}")
                    handed.append(hd or "")
                    n_det += 1
                if (j + 1) % 10 == 0 or (j + 1) == len(paths):
                    sys.stdout.write(f"\r  [{tag}/{cname}] {j + 1}/{len(paths)} images, {n_det} hands found")
                    sys.stdout.flush()
            print()
            stats.append((si, key, len(paths), n_det))
    extractor.close()

    if not feats:
        sys.exit("[Error] MediaPipe found no hands at all. Check the images (a single, reasonably large hand) or lower --min-conf.")

    X = np.stack(feats).astype(np.float32)
    keys, srcs, splits = np.array(keys), np.array(srcs, dtype=np.int64), np.array(splits)
    files, handed, tag_arr = np.array(files), np.array(handed), np.array(tags)

    # ---- classes: union over all sources; drop any with fewer than 2 detected hands in total
    all_keys = sorted(display)
    class_keys = [k for k in all_keys if int((keys == k).sum()) >= 2]
    dropped = [display[k] for k in all_keys if k not in class_keys]
    if dropped:
        print(f"[Warning] dropping classes with < 2 detected hands: {dropped}")
    keep = np.isin(keys, class_keys)
    X, keys, srcs, splits, files, handed = X[keep], keys[keep], srcs[keep], splits[keep], files[keep], handed[keep]
    class_names = [display[k] for k in class_keys]
    y = np.array([class_keys.index(k) for k in keys], dtype=np.int64)

    # ---- split: fixed sources keep their role, auto sources are stratified per (source, class)
    is_train, is_test = splits == "train", splits == "test"
    auto = np.where(splits == "auto")[0]
    if len(auto):
        tr_a, te_a = GL.stratified_split(srcs[auto] * len(class_names) + y[auto], args.test_frac, args.seed)
        is_train[auto[tr_a]] = True
        is_test[auto[te_a]] = True
    tr, te = np.where(is_train)[0], np.where(is_test)[0]
    for c, name in enumerate(class_names):
        if not (y[tr] == c).any():
            print(f"[Warning] class '{name}' has no training samples")
        if not (y[te] == c).any():
            print(f"[Warning] class '{name}' has no test samples")

    spec = dict(GL.FEATURE_SPEC)
    spec["extractor"] = {
        "mediapipe": extractor.version, "backend": extractor.backend, "model": os.path.basename(str(extractor.model_path)),
        "max_hands": args.max_hands, "min_conf": args.min_conf,
        "sources": [{"tag": t, "path": os.path.abspath(r), "split": s} for (r, s), t in zip(resolved, tags)],
        "test_frac": args.test_frac, "seed": args.seed, "limit": args.limit,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    GL.save_dataset_npz(args.out, X[tr], y[tr], X[te], y[te], class_names, spec,
                        files_train=files[tr], files_test=files[te],
                        handedness_train=handed[tr], handedness_test=handed[te],
                        source_train=tag_arr[srcs[tr]], source_test=tag_arr[srcs[te]])

    # ---- summary CSV + console tables
    stem = os.path.splitext(args.out)[0]
    rows = []
    for si, key, n_img, n_det in stats:
        if key not in class_keys:
            continue
        c = class_keys.index(key)
        n_tr = int(((srcs[tr] == si) & (y[tr] == c)).sum())
        n_te = int(((srcs[te] == si) & (y[te] == c)).sum())
        rows.append((tags[si], resolved[si][1], c, class_names[c], n_img, n_det, n_tr, n_te))
    with open(stem + "_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source", "split", "label", "class", "images", "hands_detected", "train", "test"])
        w.writerows(rows)
    if args.preview > 0:
        save_preview(stem + "_preview.png", X[tr], y[tr], tag_arr[srcs[tr]], class_names, per_class=args.preview)

    print("\n[Summary]  source             split  class         images  hands  train  test")
    for tag, split, _c, name, n_img, n_det, n_tr, n_te in rows:
        print(f"           {tag:<18s} {split:<6s} {name:<12s} {n_img:6d} {n_det:6d} {n_tr:6d} {n_te:5d}")
    print("\n[Classes]  label  class         train  test")
    for c, name in enumerate(class_names):
        print(f"           {c:<6d} {name:<12s} {int((y[tr] == c).sum()):6d} {int((y[te] == c).sum()):5d}")
    print(f"           total  {'':<12s} {len(tr):6d} {len(te):5d}   ({sum(r[4] for r in rows)} images, {len(y)} hands)")
    print(f"[Saved] {os.path.abspath(args.out)}")
    print(f"        {stem}_summary.csv" + (f"\n        {stem}_preview.png" if args.preview > 0 else ""))
    print(f"[Done]  {time.time() - t0:.1f}s.  Next: set GESTURE_CFG['npz_path'] = '{args.out}' in train10.1_gesture.py and run it.")


if __name__ == "__main__":
    main()
