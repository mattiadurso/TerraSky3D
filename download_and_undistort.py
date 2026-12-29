"""Download TerraSky3D from Hugging Face and undistort it.

The released photos use COLMAP SIMPLE_RADIAL cameras and are not undistorted. The
depth maps and masks lie on the same distorted pixel grid. This script downloads
the scenes and resamples photos, depth maps and masks together, so that all of
them follow a plain PINHOLE camera. The COLMAP model is updated to match.

    pip install numpy opencv-python h5py huggingface_hub tqdm

    python download_and_undistort.py --list
    python download_and_undistort.py --scenes G_0060 A_0000 --out data
    python download_and_undistort.py --split test --out data_test
    python download_and_undistort.py --split all --out data

Scenes that are already in --out are skipped, so an interrupted run can be
started again. The undistorted camera is the one COLMAP's image_undistorter
makes by default: same focal length, image cropped so it has no blank pixels.

Note: the depth values were estimated without modelling the lens distortion.
This script puts every value at the right pixel, but does not recompute it, so
depth stays less accurate near the corners of strongly distorted photos.
"""

import argparse
import multiprocessing as mp
import shutil
import tarfile
import tempfile
from pathlib import Path

import cv2
import h5py
import numpy as np
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

REPO_ID = "mattia-durso/TerraSky3D"
# Folder of each mask type, and the value that means "not usable" in it.
MASKS = {"depth/geometric_masks": 0, "depth/semantic_masks": 255}


# ------------------------------------------------------------------- cameras
# A camera is a dict: model, w, h, fx, fy, cx, cy, k. Pixel centres are at 0.5.


def distort(xy, k):
    """Applies radial distortion to normalised (N, 2) coordinates."""
    return xy * (1 + k * (xy**2).sum(1, keepdims=True))


def undistort(xy, k):
    """Inverts `distort` with Newton steps on the radius."""
    if k == 0:
        return xy.copy()
    rd = np.linalg.norm(xy, axis=1)
    r = rd.copy()
    for _ in range(50):
        step = (r + k * r**3 - rd) / (1 + 3 * k * r**2)
        r -= step
        if np.abs(step).max(initial=0) < 1e-12:
            break
    if not np.allclose(r + k * r**3, rd, atol=1e-8):
        raise ValueError(f"cannot invert the distortion k={k}")
    return xy * (r / np.maximum(rd, 1e-12))[:, None]


def to_normalised(px, cam):
    """Pixels to undistorted normalised coordinates."""
    xy = (px - [cam["cx"], cam["cy"]]) / [cam["fx"], cam["fy"]]
    return undistort(xy, cam["k"])


def to_pixels(xy, cam):
    """Undistorted normalised coordinates to pixels."""
    return distort(xy, cam["k"]) * [cam["fx"], cam["fy"]] + [cam["cx"], cam["cy"]]


def undistorted_camera(cam):
    """PINHOLE camera without blank pixels, as in COLMAP's UndistortCamera."""
    new = dict(cam, model="PINHOLE", k=0.0)
    w, h, cx, cy = cam["w"], cam["h"], cam["cx"], cam["cy"]
    ys, xs = np.arange(h) + 0.5, np.arange(w) + 0.5

    def border(x, y):
        x, y = np.broadcast_arrays(x, y)
        return to_pixels(to_normalised(np.stack([x, y], 1).astype(float), cam), new)

    left, right = border(0.5, ys)[:, 0], border(w - 0.5, ys)[:, 0]
    top, bottom = border(xs, 0.5)[:, 1], border(xs, h - 0.5)[:, 1]
    scale_x = 1 / max(cx / (cx - left.max()), (w - 0.5 - cx) / (right.min() - cx))
    scale_y = 1 / max(cy / (cy - top.max()), (h - 0.5 - cy) / (bottom.min() - cy))
    new["w"] = max(1, int(np.clip(scale_x, 0.2, 2) * w))
    new["h"] = max(1, int(np.clip(scale_y, 0.2, 2) * h))
    new["cx"] = cx * new["w"] / w
    new["cy"] = cy * new["h"] / h
    return new


def sampling_maps(cam, new):
    """For every undistorted pixel, where to read in the distorted image."""
    ys, xs = np.mgrid[0 : new["h"], 0 : new["w"]]
    px = np.stack([xs.ravel(), ys.ravel()], 1) + 0.5
    src = to_pixels(to_normalised(px, new), cam) - 0.5  # OpenCV: centres at 0
    src = src.reshape(new["h"], new["w"], 2).astype(np.float32)
    return src[..., 0], src[..., 1]


# -------------------------------------------------------------- COLMAP files


def read_cameras(path):
    cams = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cam_id, model, w, h, *p = line.split()
        p = [float(v) for v in p]
        if model == "SIMPLE_RADIAL":
            fx, fy, cx, cy, k = p[0], p[0], p[1], p[2], p[3]
        elif model == "PINHOLE":
            fx, fy, cx, cy, k = *p, 0.0
        else:
            raise ValueError(f"{path}: camera model {model} is not supported")
        cams[cam_id] = dict(
            model=model, w=int(w), h=int(h), fx=fx, fy=fy, cx=cx, cy=cy, k=k
        )
    return cams


def write_cameras(path, cams):
    lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        f"# Number of cameras: {len(cams)}",
    ]
    for cam_id, c in cams.items():
        params = " ".join(repr(float(c[n])) for n in ("fx", "fy", "cx", "cy"))
        lines.append(f"{cam_id} PINHOLE {c['w']} {c['h']} {params}")
    path.write_text("\n".join(lines) + "\n")


def convert_images_txt(src, dst, cams, new_cams):
    """Moves the 2D points to the undistorted images. Returns {name: camera id}."""
    names, cam_id = {}, None
    with open(src) as fin, open(dst, "w") as fout:
        for line in fin:
            if line.startswith("#"):
                fout.write(line)
            elif cam_id is None:  # pose line
                if not line.strip():
                    continue
                parts = line.split(maxsplit=9)
                cam_id = parts[8]
                names[parts[9].strip()] = cam_id
                fout.write(line)
            else:  # points line of the same image, can be empty
                v = line.split()
                if v:
                    px = np.array([v[0::3], v[1::3]], dtype=float).T
                    px = to_pixels(to_normalised(px, cams[cam_id]), new_cams[cam_id])
                    line = " ".join(
                        f"{x:.6f} {y:.6f} {i}" for (x, y), i in zip(px, v[2::3])
                    )
                    line += "\n"
                fout.write(line)
                cam_id = None
    return names


# -------------------------------------------------------------------- images

_maps = {}  # sampling maps of the cameras of the current scene, per process


def init_worker(cams, new_cams):
    cv2.setNumThreads(1)
    _maps.clear()
    _maps.update(cams=cams, new=new_cams)


def remap(img, cam_id, interpolation, fill, path):
    cam = _maps["cams"][cam_id]
    if img is None:
        raise ValueError(f"cannot read {path}")
    if img.shape[:2] != (cam["h"], cam["w"]):
        raise ValueError(f"{path} is {img.shape[:2]}, not {cam['h'], cam['w']}")
    if cam_id not in _maps:
        _maps[cam_id] = sampling_maps(cam, _maps["new"][cam_id])
    x, y = _maps[cam_id]
    # Photos repeat the edge pixel: rounding can read a fraction outside.
    mode = cv2.BORDER_REPLICATE if fill is None else cv2.BORDER_CONSTANT
    return cv2.remap(
        img, x, y, interpolation, borderMode=mode, borderValue=fill or 0
    )


def convert_image(job):
    """Undistorts one photo with its depth map and masks."""
    src, dst, name, cam_id, quality = job

    def paths(folder, suffix):
        rel = Path(folder) / Path(name).with_suffix(suffix)
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        return src / rel, dst / rel

    photo_in, photo_out = paths("frames", Path(name).suffix)
    flags = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
    img = remap(
        cv2.imread(str(photo_in), flags), cam_id, cv2.INTER_CUBIC, None, photo_in
    )
    if not cv2.imwrite(str(photo_out), img, [cv2.IMWRITE_JPEG_QUALITY, quality]):
        raise OSError(f"cannot write {photo_out}")

    # Nearest neighbour: never mix depths across an edge, or with 0 (= no depth).
    # Depth along the optical axis is not changed by undistortion.
    depth_in, depth_out = paths("depth/maps", ".h5")
    if depth_in.exists():
        with h5py.File(depth_in, "r") as f:
            depth = f["depth"][()]
        out = remap(depth.astype(np.float32), cam_id, cv2.INTER_NEAREST, 0, depth_in)
        with h5py.File(depth_out, "w") as f:
            f.create_dataset(
                "depth",
                data=out.astype(depth.dtype),
                compression="gzip",
                compression_opts=4,
            )

    for folder, fill in MASKS.items():
        mask_in, mask_out = paths(folder, ".png")
        if mask_in.exists():
            mask = cv2.imread(str(mask_in), cv2.IMREAD_UNCHANGED)
            mask = remap(mask, cam_id, cv2.INTER_NEAREST, fill, mask_in)
            if not cv2.imwrite(str(mask_out), mask):
                raise OSError(f"cannot write {mask_out}")


def convert_scene(src, dst, workers, quality):
    """Writes the undistorted copy of scene folder `src` to `dst`."""
    model_in, model_out = src / "colmap/sparse/0", dst / "colmap/sparse/0"
    model_out.mkdir(parents=True)
    cams = read_cameras(model_in / "cameras.txt")
    new_cams = {
        i: undistorted_camera(c) if c["k"] else dict(c) for i, c in cams.items()
    }
    write_cameras(model_out / "cameras.txt", new_cams)
    names = convert_images_txt(
        model_in / "images.txt", model_out / "images.txt", cams, new_cams
    )
    shutil.copy2(model_in / "points3D.txt", model_out)  # 3D does not change
    for extra in src.glob("*.csv"):
        shutil.copy2(extra, dst)

    jobs = [(src, dst, n, c, quality) for n, c in names.items()]
    with mp.get_context("spawn").Pool(
        workers, initializer=init_worker, initargs=(cams, new_cams)
    ) as pool:
        for _ in tqdm(
            pool.imap_unordered(convert_image, jobs), total=len(jobs), desc=dst.name
        ):
            pass


# ------------------------------------------------------------------ download


def extract(tar_path, folder):
    with tarfile.open(tar_path) as tar:
        tar.extractall(folder, filter="data")


def convert_test_pairs(scene, scene_dir, out_dir, revision):
    """Copies the official pairs of a test scene with the undistorted K."""
    src = hf_hub_download(
        REPO_ID,
        f"test_pairs/scenes/{scene}.txt",
        repo_type="dataset",
        revision=revision,
    )
    model = scene_dir / "colmap/sparse/0"
    cams = read_cameras(model / "cameras.txt")
    k_of = {}
    with open(model / "images.txt") as f:
        rows = (line for line in f if not line.startswith("#"))
        for pose in rows:
            parts = pose.split(maxsplit=9)
            c = cams[parts[8]]
            k = [c["fx"], 0.0, c["cx"], 0.0, c["fy"], c["cy"], 0.0, 0.0, 1.0]
            k_of[f"{scene}/frames/{parts[9].strip()}"] = [repr(float(v)) for v in k]
            next(rows, None)  # points line
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(src) as fin, open(out_dir / f"{scene}.txt", "w") as fout:
        for line in fin:
            v = line.split()
            if not v or line.startswith("#"):
                fout.write(line)
                continue
            v[2:20] = k_of[v[0]] + k_of[v[1]]
            fout.write(" ".join(v) + "\n")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--out", type=Path, default=Path("data"), help="default: data")
    ap.add_argument("--split", choices=["train", "test", "all"])
    ap.add_argument("--scenes", nargs="+", help="scene names, e.g. G_0060")
    ap.add_argument("--list", action="store_true", help="list the scenes and exit")
    ap.add_argument(
        "--no-undistort", action="store_true", help="only download and extract"
    )
    ap.add_argument("--workers", type=int, default=min(8, mp.cpu_count()))
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--revision", default="main", help="version of the HF repo")
    args = ap.parse_args()

    remote = {}
    for split in ("train", "test"):
        for f in HfApi().list_repo_tree(
            REPO_ID, split, repo_type="dataset", revision=args.revision
        ):
            if f.path.endswith(".tar"):
                remote[Path(f.path).stem] = (split, f.path, f.size)
    if args.list:
        for scene, (split, _, size) in sorted(remote.items()):
            print(f"{split:5s} {size / 1e9:6.2f} GB  {scene}")
        return
    if not args.scenes and not args.split:
        ap.error("choose --scenes or --split (--list shows the scenes)")
    unknown = sorted(set(args.scenes or []) - set(remote))
    if unknown:
        ap.error(f"unknown scenes: {', '.join(unknown)}")
    todo = sorted(
        s
        for s, (split, _, _) in remote.items()
        if (not args.scenes or s in args.scenes)
        and (args.split in (None, "all") or split == args.split)
    )
    if not todo:
        ap.error("no scene matches both --scenes and --split")

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(todo)} scenes, {sum(remote[s][2] for s in todo) / 1e9:.1f} GB")
    for scene in todo:
        split, tar_name, _ = remote[scene]
        final = args.out / scene
        if final.exists():
            cams = read_cameras(final / "colmap/sparse/0/cameras.txt")
            if not args.no_undistort and any(c["k"] for c in cams.values()):
                raise SystemExit(f"{final} is not undistorted: move it or change --out")
            print(f"{scene}: already in {args.out}, skipped")
        else:
            # Work in a temporary folder and move the finished scene into place.
            with tempfile.TemporaryDirectory(dir=args.out, prefix=".tmp_") as tmp:
                tmp = Path(tmp)
                tar_path = hf_hub_download(
                    REPO_ID,
                    tar_name,
                    repo_type="dataset",
                    revision=args.revision,
                    local_dir=tmp / "download",
                )
                extract(tar_path, tmp / "raw")
                Path(tar_path).unlink()
                done = tmp / "raw" / scene
                if not args.no_undistort:
                    done = tmp / "undistorted" / scene
                    convert_scene(
                        tmp / "raw" / scene, done, args.workers, args.jpeg_quality
                    )
                done.rename(final)
        if split == "test" and not args.no_undistort:
            pairs_dir = args.out.parent / f"{args.out.name}_test_pairs"
            convert_test_pairs(scene, final, pairs_dir, args.revision)


if __name__ == "__main__":
    main()
