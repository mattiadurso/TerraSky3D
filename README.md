<div align="center">
  <h1>TerraSky3D: Multi-View Reconstructions of European Landmarks in 4K</h1>

  <p>
    <a href="https://mattiadurso.github.io/">Mattia D'Urso</a><sup>1</sup> · 
    <a href="https://scholar.google.com/citations?user=U6yM89YAAAAJ&hl=zh-CN">Yuxi Hu</a><sup>1</sup> · 
    <a href="https://scholar.google.com/citations?user=6uZVF04AAAAJ&hl=en">Christian Sormann</a><sup>2</sup> · 
    <a href="https://scholar.google.com/citations?user=DA3nSvgAAAAJ&hl=en">Mattia Rossi</a><sup>2</sup> · 
    <a href="https://scholar.google.com/citations?user=M0boL5kAAAAJ&hl=en">Friedrich Fraundorfer</a><sup>1</sup>
  </p>

  <p>
    <sup>1</sup>Graz University of Technology · <sup>2</sup>Sony
  </p>

  <h3>
    <a href="https://3dmv.org/2026/">3DMV</a> at CVPR Workshop 2026
  </h3>

<p align="center">
  <a href="https://github.com/mattiadurso/TerraSky3D">
    <img src="https://img.shields.io/badge/GitHub-Code-blue?logo=github" alt="GitHub">
  </a>
  &nbsp;
  <a href="https://huggingface.co/datasets/mattia-durso/TerraSky3D">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Data-yellow" alt="Hugging Face">
  </a>
  &nbsp;
  <a href="https://arxiv.org/abs/2603.28287">
    <img src="https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv" alt="Paper">
  </a>
</p>

  <img src="assets/villalta.png" alt="TerraSky3D Teaser" width="80%">
  <br>
  <p><em>Left: Sparse 3D reconstruction of the Villalta Castle, Italy. Right: Representative images collected from aerial and ground perspectives, shown with their corresponding geometrically and semantically filtered depth maps.</em></p>

  <!-- GitHub strips style attributes, so the GIFs are inline: comments remove the source whitespace and
       &#8196;&#8202; (three-per-em + hair space, ~6px in Mona Sans) matches the ~6px line gap between rows -->
  <div>
    <img src="assets/udine_castello_susans_3dgs.gif" alt="Castello di Susans" width="24%">&#8196;&#8202;<!--
 --><img src="assets/gorizia_military_shrine_3dgs.gif" alt="Gorizia Military Shrine" width="24%">&#8196;&#8202;<!--
 --><img src="assets/udine_fagagna_church_3dgs.gif" alt="Fagagna Church" width="24%">&#8196;&#8202;<!--
 --><img src="assets/pordenone_marsure_3dgs.gif" alt="Marsure" width="24%"><br><!--
 --><img src="assets/sauris_upper_church_3dgs.gif" alt="Sauris Upper Church" width="24%">&#8196;&#8202;<!--
 --><img src="assets/pordenone_barcis_3dgs.gif" alt="Barcis" width="24%">&#8196;&#8202;<!--
 --><img src="assets/udine_devils_bridge_3dgs.gif" alt="Devil's Bridge" width="24%">
  </div>
  <p><em>Examples of 3DGS reconstructions of aerial and ground scenes from TerraSky3D.</em></p>
</div>


## Abstract

Despite the growing need for data of more and more sophisticated 3D reconstruction pipelines, we can still observe a scarcity of suitable public datasets. Existing 3D datasets are either low resolution, limited to a small amount of scenes, based on images of varying quality because retrieved from the internet, or limited to specific capturing scenarios.

Motivated by this lack of suitable 3D datasets, we captured TerraSky3D, a high-resolution large-scale 3D reconstruction dataset comprising ~50,000 images divided into 161 ground, aerial, and mixed scenes. The dataset focuses on European landmarks and comes with curated calibration data, camera poses, and depth maps. TerraSky3D tries to answer the need for challenging dataset that can be used to train and evaluate 3D reconstruction-related pipelines. 

## 📊 Training/Test Set Statistics (v1.1)

<!-- from nb_test_TS3D.ipynb; v1.1 (2026-10-28): + 11 ground training scenes, train/G_0106 - G_0116 -->

| Metric | Train | / | Test | Description |
| :--- | ---: | :---: | :--- | :--- |
| **Scenes** | 149 | / | 12 | Number of scenes. |
| **Images** | 46,006 | / | 3,018 | Number of high-resolution (4K) images provided in the dataset. |
| **Pairs** | 2,714,398 | / | 43,720 | Total stereo/overlapping image pairs captured. |
| &nbsp;&nbsp;↳ **Ground** | 1,772,483 | / | 32,718 | Pairs captured only from a ground perspective. |
| &nbsp;&nbsp;↳ **Aerial** | 728,502 | / | 6,308 | Pairs captured only from an aerial perspective. |
| &nbsp;&nbsp;↳ **Mixed** | 213,413 | / | 4,694 | Pairs captured from both aerial and ground views. |

## 📁 Download & Format

The dataset can be downloaded from <a href="https://huggingface.co/datasets/mattia-durso/TerraSky3D"> Hugging Face 🤗 </a>.

The Hugging Face repo has one `.tar` per scene: training scenes are in `train/` (named by type: `G_` ground, `A_` aerial, `AG_` mixed aerial and ground), test scenes in `test/<scene>.tar`, and the test-set pairs in `test_pairs/`.

### Download and undistort (recommended)

The photos are **not undistorted**: their cameras are COLMAP `SIMPLE_RADIAL`, with a radial term `k1`. The depth maps and masks lie on the same distorted pixel grid as the photos. Use `download_and_undistort.py` to download the scenes and undistort photos, depth maps, masks and the COLMAP model together, so that everything follows a plain `PINHOLE` camera:

```bash
pip install numpy opencv-python h5py huggingface_hub tqdm

python download_and_undistort.py --list                        # scenes and sizes
python download_and_undistort.py --scenes G_0060 --out data    # some scenes
python download_and_undistort.py --split train --out data      # train, test or all
```

- The undistorted cameras are the ones COLMAP's `image_undistorter` makes by default: same focal length, slightly different image size and principal point.
- For test scenes it also writes the test pairs with the matching `K`, in `<out>_test_pairs/`. Do not use the original `test_pairs/` with undistorted photos.
- `--no-undistort` only downloads and extracts. If you use the original files, apply `k1` when you project or back-project pixels.
- An interrupted run can be started again: finished scenes are skipped.

> **Known limitation:** the depth maps were estimated with APD-MVS without modelling the lens distortion. The script moves each depth value to the right pixel, but does not recompute it. Depth is therefore less accurate near the corners of photos with strong distortion, also after undistortion.

### Viewer and format

Use `data_viewer.ipynb` to generate `train_data.json` and visualize examples of pairs of images from all the dataset or just mixed aerial and ground pairs.

The classes used for semantic masking are: person, bicycle, car, motorcycle, truck, light, sea, snow, water-other, tree-merged, sky-other-merged, mountain-merged

-------

The dataset follows a structured format for seamless integration into SfM and novel view synthesis pipelines:

```text
data/scene/
  ├── colmap/                  # Structure-from-Motion outputs in COLMAP format
  │   └── sparse/
  │       └── 0/               
  │           ├── cameras      # Intrinsic parameters
  │           ├── images       # Extrinsic parameters / poses
  │           └── points3D     # Sparse point cloud
  ├── frames/                  # Extracted video frames
  │   ├── cam_0/
  │   │   └── frame_000000.jpg # Format: cam_i/frame_*.jpg
  │   ├── cam_1/
  │   │   └── frame_000000.jpg
  │   └── ...
  ├── depth/                   # Multi-View Stereo depth outputs
  │   ├── maps/                # Raw depth estimations from APD-MVS
  │   │   ├── cam_0/
  │   │   │   └── frame_000000.h5
  │   │   └── ...
  │   ├── masks_geometric/     # Geometric masks from APD-MVS
  │   │   ├── cam_0/
  │   │   │   └── frame_000000.png
  │   │   └── ...
  │   └── masks_semantic/      # Semantic masks from Mask2Former
  │       ├── cam_0/
  │       │   └── frame_000000.png
  │       └── ...
  └── train_data.json          # Dictionary containing scenes, images, and camera parameters
```


## 🎯 Test Pairs (Relative Pose Benchmark)

`test_pairs/` contains all 43,720 pairs of the official test set (12 scenes), with ground-truth intrinsics and relative pose, ready for a pairwise feature-matching / relative-pose benchmark:

- `test_pairs/scenes/<scene>.txt`: pairs of one scene.
- `test_pairs/pairs_all.txt`: all scenes in one file.
- `test_pairs/pairs_all.json`: same pairs grouped by scene, plus image size and radial distortion per camera.

Each TXT line is `img0 img1 K0(9) K1(9) R(9) t(3)`. Image paths are relative to the extracted test scenes (`<scene>/frames/<cam>/<image>.jpg`), `R, t` map camera 0 to camera 1 (`x1 = R x0 + t`, COLMAP world-to-camera), and `t` is unit-norm. See `test_pairs/README.md` for details.

## 🙏 Acknowledgments

We thank Davide Casano, Luca Danelutti, Federico Fattori, Alessandro Menafra, Florian Thaler, Runze Yuan, and Stefano Zorzi for their invaluable contributions to the data collection process.


## 📝 Citation
If you find this dataset or code useful in your research, please consider citing:

```bibtex
@article{durso202Xterrasky3d,
  title={TerraSky3D: Multi-View Reconstructions of European Landmarks in 4K},
  author={D'Urso, Mattia and Hu, Yuxi and Rossi, Mattia and Sormann, Christian and Fraundorfer, Friedrich},
  booktitle={IEEE Conference on Computer Vision and Pattern Recognition},
  year={2026}
}
```
