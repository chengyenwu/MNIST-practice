# ============================================================
# gesture_landmarks.py
#
# Shared helpers for the [10.1] gesture branch of train10.1_gesture.py.
# Imported as  "import gesture_landmarks as GL"  by
#   * gesture_prepare_dataset.py  (STEP 1: images -> landmark .npz)
#   * train10.1_gesture.py        (STEP 2: train the crossbar MLP)
#   * gesture_live_demo.py        (STEP 3: webcam demo, if present)
#
# Only numpy / torch / matplotlib are used here, so training never needs MediaPipe.
#
# Contents
#   N_LANDMARKS, FEATURE_DIM, LANDMARK_NAMES, HAND_CONNECTIONS   MediaPipe hand topology
#   FEATURE_SPEC, landmarks_to_features(), features_to_points()  raw landmarks <-> 63-value vector
#   make_torch_dataset(), augment_features()                     torch Dataset (+ train-time augmentation)
#   build_gesture_mlp(), crossbar_footprint()                    the Linear-ReLU MLP and its subArray tiles
#   plot_skeleton()                                              draw a 63-value vector as a hand
#   stratified_split(), save_dataset_npz(), load_dataset_npz()   .npz helpers used by STEP 1
#
# Self-test (no data needed):   python gesture_landmarks.py [preview.png]
# ============================================================

import json
import math
from collections import OrderedDict

import numpy as np

try:
    import torch
    import torch.nn as nn
    _TorchDatasetBase = torch.utils.data.Dataset
except ImportError:            # STEP 1 (gesture_prepare_dataset.py) only needs numpy, so it can run
    torch = nn = None          # in a lightweight environment (e.g. on the Mac host) without torch
    _TorchDatasetBase = object


def _need_torch():
    if torch is None:
        raise ImportError("this function needs torch (pip install torch)")

# ------------------------------------------------------------
# MediaPipe hand topology (21 landmarks, same order for the Tasks API and legacy mp.solutions)
# ------------------------------------------------------------
N_LANDMARKS = 21
N_COORDS = 3                          # x, y, z
FEATURE_DIM = N_LANDMARKS * N_COORDS  # 63 -> input width of the MLP

LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_FINGER_MCP", "INDEX_FINGER_PIP", "INDEX_FINGER_DIP", "INDEX_FINGER_TIP",
    "MIDDLE_FINGER_MCP", "MIDDLE_FINGER_PIP", "MIDDLE_FINGER_DIP", "MIDDLE_FINGER_TIP",
    "RING_FINGER_MCP", "RING_FINGER_PIP", "RING_FINGER_DIP", "RING_FINGER_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
]
assert len(LANDMARK_NAMES) == N_LANDMARKS

WRIST, INDEX_MCP, PINKY_MCP = 0, 5, 17

PALM_CONNECTIONS = [(0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (0, 17)]
FINGER_CHAINS = OrderedDict([
    ("thumb",  [1, 2, 3, 4]),
    ("index",  [5, 6, 7, 8]),
    ("middle", [9, 10, 11, 12]),
    ("ring",   [13, 14, 15, 16]),
    ("pinky",  [17, 18, 19, 20]),
])
HAND_CONNECTIONS = PALM_CONNECTIONS + [
    (chain[i], chain[i + 1]) for chain in FINGER_CHAINS.values() for i in range(len(chain) - 1)
]
FINGER_COLORS = {"thumb": "#e09f1f", "index": "#7b2cbf", "middle": "#0096c7",
                 "ring": "#2a9d3f", "pinky": "#d62839"}
PALM_COLOR = "#8d99ae"

# ------------------------------------------------------------
# Feature definition. Stored verbatim in the .npz (feature_spec) and in gesture_meta.json,
# so a live demo can check it is computing the same thing the network was trained on.
# ------------------------------------------------------------
FEATURE_SPEC = OrderedDict([
    ("version", 1),
    ("n_landmarks", N_LANDMARKS),
    ("coords", ["x", "y", "z"]),
    ("layout", "landmark-major: [x0, y0, z0, x1, y1, z1, ..., x20, y20, z20]"),
    ("origin", "WRIST (landmark 0) subtracted from every landmark -> wrist is always (0, 0, 0)"),
    ("canonical_chirality", True),
    ("chirality_rule", "x is mirrored when (INDEX_FINGER_MCP - WRIST) x (PINKY_FINGER_MCP - WRIST) has "
                       "negative z, so left/right hands and palm/back views give the same vector"),
    ("scale", "divided by the largest 3-D distance from the wrist -> every value lies in [-1, 1]"),
    ("y_axis", "image convention: y grows downwards (MediaPipe normalised coordinates)"),
])


def landmarks_to_features(landmarks, canonical_chirality=None):
    """21 x (x, y, z) MediaPipe landmarks -> the 63-value vector the MLP sees.

    landmarks : array-like (21, 3) or (63,). x, y as MediaPipe gives them (0..1 image units,
                y downwards) and z as MediaPipe gives it (wrist-relative depth, x-like scale).
    Steps (see FEATURE_SPEC): wrist -> origin, canonical chirality, unit scale.
    """
    if canonical_chirality is None:
        canonical_chirality = FEATURE_SPEC["canonical_chirality"]
    pts = np.asarray(landmarks, dtype=np.float64).reshape(N_LANDMARKS, N_COORDS).copy()
    pts -= pts[WRIST]                                      # 1. translate
    if canonical_chirality:                                # 2. mirror x if needed
        i, p = pts[INDEX_MCP], pts[PINKY_MCP]
        if i[0] * p[1] - i[1] * p[0] < 0.0:
            pts[:, 0] *= -1.0
    scale = float(np.linalg.norm(pts, axis=1).max())       # 3. scale
    if scale > 0.0:
        pts /= scale
    return pts.reshape(-1).astype(np.float32)


def features_to_points(features):
    """63-value vector (numpy or torch) -> (21, 3) float64 array."""
    if hasattr(features, "detach"):
        features = features.detach().cpu().numpy()
    return np.asarray(features, dtype=np.float64).reshape(N_LANDMARKS, N_COORDS)


# ------------------------------------------------------------
# torch Dataset + train-time augmentation
# ------------------------------------------------------------
def augment_features(x, rot_deg=15.0, stretch=0.10, jitter=0.01):
    """One random in-plane rotation (+/- rot_deg), independent x/y stretch (1 +/- stretch)
    and Gaussian jitter (std = jitter) on a single 63-value vector. Uses torch's global RNG,
    so torch.manual_seed() in the training script makes it reproducible. The wrist stays (0, 0, 0)
    because the saliency map in train10.1_gesture.py relies on that.
    Rotation is deliberately small: Thumb_Up / Thumb_Down differ only by rotation."""
    _need_torch()
    pts = torch.as_tensor(x, dtype=torch.float32).reshape(N_LANDMARKS, N_COORDS).clone()
    u = (torch.rand(3) * 2.0 - 1.0).tolist()               # three uniforms in [-1, 1)
    th = u[0] * math.radians(rot_deg)
    c, s = math.cos(th), math.sin(th)
    rot = torch.tensor([[c, -s], [s, c]], dtype=torch.float32)
    xy = pts[:, :2] @ rot.T
    xy = xy * torch.tensor([1.0 + u[1] * stretch, 1.0 + u[2] * stretch], dtype=torch.float32)
    pts[:, :2] = xy
    if jitter > 0.0:
        pts[1:] += torch.randn(N_LANDMARKS - 1, N_COORDS) * jitter
    pts[WRIST] = 0.0
    return pts.reshape(-1)


class LandmarkDataset(_TorchDatasetBase):
    """(features float32 [63], label int64) pairs. augment=True applies augment_features() per item."""

    def __init__(self, X, y, augment=False, rot_deg=15.0, stretch=0.10, jitter=0.01):
        _need_torch()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        if X.ndim != 2 or X.shape[1] != FEATURE_DIM:
            raise ValueError(f"X must be (N, {FEATURE_DIM}), got {X.shape}")
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)} labels")
        self.X = torch.from_numpy(np.ascontiguousarray(X))
        self.y = torch.from_numpy(np.ascontiguousarray(y.astype(np.int64)))
        self.augment = bool(augment)
        self.rot_deg, self.stretch, self.jitter = float(rot_deg), float(stretch), float(jitter)

    def __len__(self):
        return int(self.X.shape[0])

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment:
            x = augment_features(x, self.rot_deg, self.stretch, self.jitter)
        return x, self.y[idx]


def make_torch_dataset(X, y, augment=False, **augment_kwargs):
    """X: (N, 63) features, y: (N,) integer labels -> LandmarkDataset."""
    return LandmarkDataset(X, y, augment=augment, **augment_kwargs)


# ------------------------------------------------------------
# The network. Plain nn.Linear / nn.ReLU exactly like the MNIST branch, so the LTP/LTD
# update loop in train10.1_gesture.py (QG + W on every parameter) applies unchanged.
# bias=False by default: then every parameter is a crossbar weight and the footprint below is exact.
# ------------------------------------------------------------
def build_gesture_mlp(in_dim=FEATURE_DIM, hidden=(128, 64), n_classes=3, bias=False):
    _need_torch()
    layers = OrderedDict()
    d = int(in_dim)
    for i, h in enumerate(hidden, start=1):
        layers[f"fc{i}"] = nn.Linear(d, int(h), bias=bias)
        layers[f"relu{i}"] = nn.ReLU()
        d = int(h)
    layers[f"fc{len(hidden) + 1}"] = nn.Linear(d, int(n_classes), bias=bias)
    return nn.Sequential(layers)


def crossbar_footprint(model, sub_array=128):
    """[(layer_name, n_in, n_out, n_weights, n_tiles), ...] for every nn.Linear in `model`.
    A bias (if any) is counted as one extra input row."""
    _need_torch()
    sub_array = int(sub_array)
    rows = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            n_in = m.in_features + (1 if m.bias is not None else 0)
            n_out = m.out_features
            tiles = math.ceil(n_in / sub_array) * math.ceil(n_out / sub_array)
            rows.append((name or "linear", n_in, n_out, n_in * n_out, tiles))
    return rows


# ------------------------------------------------------------
# Drawing
# ------------------------------------------------------------
def plot_skeleton(ax, features, title=None, title_color="black", point_values=None,
                  lim=None, linewidth=1.6, fontsize=8, cmap="Reds"):
    """Draw one 63-value vector as a hand on matplotlib axis `ax` (x-y plane, image orientation).
    point_values : optional 21 values in [0, 1] (e.g. saliency) -> bigger and redder landmark dots."""
    import matplotlib.pyplot as plt

    pts = features_to_points(features)
    x, y = pts[:, 0], pts[:, 1]
    for a, b in PALM_CONNECTIONS:
        ax.plot([x[a], x[b]], [y[a], y[b]], color=PALM_COLOR, lw=linewidth, zorder=1)
    ax.plot([x[0], x[1]], [y[0], y[1]], color=FINGER_COLORS["thumb"], lw=linewidth, zorder=1)
    for finger, chain in FINGER_CHAINS.items():
        ax.plot(x[chain], y[chain], color=FINGER_COLORS[finger], lw=linewidth, zorder=2)

    if point_values is None:
        ax.scatter(x, y, s=14, c="#222222", zorder=3)
    else:
        v = np.clip(np.asarray(point_values, dtype=np.float64).reshape(-1), 0.0, 1.0)
        if v.shape[0] != N_LANDMARKS:
            raise ValueError(f"point_values must have {N_LANDMARKS} entries, got {v.shape[0]}")
        colors = plt.get_cmap(cmap)(0.15 + 0.85 * v)
        ax.scatter(x, y, s=12.0 + 160.0 * v, c=colors, edgecolors="black", linewidths=0.4, zorder=3)
    ax.scatter([x[WRIST]], [y[WRIST]], s=26, marker="s", c="white", edgecolors="black",
               linewidths=0.6, zorder=4)   # wrist = reference point

    # frame: centred on the hand's bounding box, fixed half-span so every panel has the same
    # scale (features are unit-scaled, so 0.7 fits a normal hand), widened only if it would clip
    cx, cy = (x.min() + x.max()) / 2.0, (y.min() + y.max()) / 2.0
    if lim is None:
        lim = max(0.7, (x.max() - x.min()) / 2.0 * 1.15, (y.max() - y.min()) / 2.0 * 1.15)
    ax.set_xlim(cx - lim, cx + lim)
    ax.set_ylim(cy + lim, cy - lim)        # y downwards, like the source image
    ax.set_aspect("equal")
    ax.axis("off")
    if title is not None:
        ax.set_title(title, fontsize=fontsize, color=title_color)
    return ax


# ------------------------------------------------------------
# .npz helpers (STEP 1 writes, STEP 2 / live demo read)
# ------------------------------------------------------------
def stratified_split(y, test_frac=0.2, seed=100):
    """Per-class shuffled split. Returns (train_idx, test_idx) as int64 arrays.
    Every class with >= 2 samples gets at least one test sample."""
    y = np.asarray(y)
    rng = np.random.RandomState(int(seed))
    train_idx, test_idx = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_test = int(round(len(idx) * float(test_frac)))
        if len(idx) >= 2:
            n_test = min(max(n_test, 1), len(idx) - 1)
        else:
            n_test = 0
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    return np.array(sorted(train_idx), dtype=np.int64), np.array(sorted(test_idx), dtype=np.int64)


def save_dataset_npz(path, X_train, y_train, X_test, y_test, class_names, feature_spec=None, **extra):
    """Writes the file train10.1_gesture.py loads. feature_spec is stored as a JSON string."""
    if feature_spec is None:
        feature_spec = FEATURE_SPEC
    if not isinstance(feature_spec, str):
        feature_spec = json.dumps(feature_spec, indent=1)
    np.savez_compressed(
        path,
        X_train=np.asarray(X_train, dtype=np.float32), y_train=np.asarray(y_train, dtype=np.int64),
        X_test=np.asarray(X_test, dtype=np.float32),   y_test=np.asarray(y_test, dtype=np.int64),
        class_names=np.array([str(c) for c in class_names]),
        feature_spec=np.array(feature_spec),
        **{k: np.asarray(v) for k, v in extra.items()},
    )
    return path


def load_dataset_npz(path):
    """dict with X_train, y_train, X_test, y_test, class_names (list[str]) and feature_spec (parsed)."""
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    out["class_names"] = [str(c) for c in d["class_names"]]
    out["feature_spec"] = json.loads(str(d["feature_spec"]))
    return out


# ------------------------------------------------------------
# Self-test
# ------------------------------------------------------------
_TEMPLATE_HAND = np.array([   # a rough open right hand in image units, used only by the self-test
    [0.50, 0.90, 0.00],
    [0.40, 0.84, -0.02], [0.32, 0.74, -0.03], [0.27, 0.64, -0.04], [0.23, 0.56, -0.05],
    [0.44, 0.62, -0.01], [0.42, 0.48, -0.02], [0.41, 0.38, -0.03], [0.40, 0.30, -0.04],
    [0.52, 0.60, -0.01], [0.52, 0.45, -0.02], [0.52, 0.34, -0.03], [0.52, 0.25, -0.04],
    [0.59, 0.62, -0.01], [0.61, 0.48, -0.02], [0.62, 0.38, -0.03], [0.63, 0.30, -0.04],
    [0.66, 0.66, -0.01], [0.70, 0.56, -0.02], [0.72, 0.48, -0.03], [0.74, 0.41, -0.04],
])


def _self_test(png_path=None):
    _need_torch()
    rng = np.random.RandomState(0)
    f = landmarks_to_features(_TEMPLATE_HAND)
    assert f.shape == (FEATURE_DIM,) and f.dtype == np.float32
    assert np.allclose(f[:3], 0.0), "wrist must map to the origin"
    assert abs(np.linalg.norm(f.reshape(-1, 3), axis=1).max() - 1.0) < 1e-6, "unit scale"
    mirrored = _TEMPLATE_HAND * np.array([-1.0, 1.0, 1.0])
    assert np.allclose(landmarks_to_features(mirrored), f, atol=1e-6), "chirality canonicalisation"

    n = 40
    X = np.stack([landmarks_to_features(_TEMPLATE_HAND + rng.normal(0, 0.01, _TEMPLATE_HAND.shape)) for _ in range(n)])
    y = rng.randint(0, 3, n)
    torch.manual_seed(0)
    ds = make_torch_dataset(X, y, augment=True)
    xa, ya = ds[0]
    assert xa.shape == (FEATURE_DIM,) and ya.dtype == torch.int64 and torch.all(xa[:3] == 0)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=True)
    xb, yb = next(iter(loader))
    assert xb.shape == (8, FEATURE_DIM) and yb.shape == (8,)

    model = build_gesture_mlp(FEATURE_DIM, (128, 64), 3)
    out = model(xb)
    assert out.shape == (8, 3)
    print("crossbar footprint (subArray = 128):")
    for row in crossbar_footprint(model, 128):
        print("  layer {}: {} x {} = {} synapses -> {} tile(s)".format(*row))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params}  (all 2-D weight matrices: {all(p.ndim == 2 for p in model.parameters())})")

    try:   # optional: one NeuroSim LTP/LTD update step, exactly as train10.1_gesture.py does it
        from utee import wage_quantizer, wage_util
        wage_quantizer.SR = lambda t: torch.floor(t + torch.rand_like(t))
        loss = wage_util.SSE(model(xb), yb)
        loss.backward()
        for p in model.parameters():
            A = wage_quantizer.GetParamA(np.ones(p.shape, dtype=np.float32) * 1.0) * 32
            g = wage_quantizer.QG(p.data, 5, p.grad.data.clone(), 5, 0.125, torch.from_numpy(A), torch.from_numpy(A), 32, 32)
            p.data = wage_quantizer.W(p.data - g, g, 5, 0.001)
            assert torch.isfinite(p.data).all()
        print("NeuroSim QG/W update step on every parameter: ok")
    except ImportError:
        print("utee not importable from here -> skipped the QG/W step check")

    if png_path:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(9, 3))
        plot_skeleton(fig.add_subplot(1, 3, 1), f, title="canonical")
        plot_skeleton(fig.add_subplot(1, 3, 2), augment_features(torch.from_numpy(f)), title="augmented", title_color="green")
        sal = np.linspace(0, 1, N_LANDMARKS)
        plot_skeleton(fig.add_subplot(1, 3, 3), f, title="saliency dots", point_values=sal)
        fig.tight_layout()
        fig.savefig(png_path, dpi=120)
        plt.close(fig)
        print(f"preview written to {png_path}")
    print("gesture_landmarks self-test: ok")


if __name__ == "__main__":
    import sys
    _self_test(sys.argv[1] if len(sys.argv) > 1 else None)
