# Changelog

All notable changes to TARDIS-em, newest first. Click a version to open it. Versions follow
[Semantic Versioning](https://semver.org/).

📊 measured result · ✨ new · 🔧 changed · 🐛 fixed · 🗑️ removed · ⏳ deprecated · ⚠️ known issue · 📝 docs

<!-- Unreleased changes go in a block like the ones below, with the summary <b>Unreleased</b>,
     above the newest release. At release, rename it to <b>X.Y.Z (YYYY-MM-DD)</b>. -->

<details open>
    <summary><b>0.3.37 (2026-12-06)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * TARDIS-em now requires Python 3.14 or newer. Python 3.10 to 3.13 are no longer supported.
    * Requires `tardis_em_analysis` 0.3.26 or newer.
    * The Docker image uses Python 3.14 and PyTorch from PyPI, built for CUDA 13. GPU hosts need
      NVIDIA driver 580 or newer.
    * Tests for `tardis_em_analysis` functions moved to the `tardis_em_analysis` repository.
    * Amira and CSV export use `open` instead of `codecs.open`, which is deprecated in Python 3.14.
      The written files are unchanged.
  * *🐛 Bugfixes*:
    * Added `matplotlib` to the requirements. `tardis_vis` imports it, but it was missing, so
      `tardis_vis` failed on a clean install.
    * Fixed `SimpleNormalize` for `int8`, `int16` and `int32` images, which failed with an overflow
      error under NumPy 2.
  * *🗑️ Removed*:
    * The empty `fiber_analysis.py` script.
* **💾 Amira I/O:**
  * *🔧 Changed*:
    * The Amira readers (`ImportDataFromAmira`, `load_am` and `load_am_surf`) moved to
      `tardis_em_analysis.amira`. Scripts that import them from `tardis_em.utils.load_data` must
      import them from `tardis_em_analysis.amira`.
  * *🐛 Bugfixes*:
    * Fixed loading of 8-bit Amira images (`byte` and `sbyte`), broken since 0.3.20. Every image was
      shifted by one voxel along x: the first voxel was lost and the last voxel held the newline
      that ends the file. Images written by TARDIS-em itself were affected too. `load_am` now reads
      the data from the `@1` line, which may end with spaces, as in files written by `to_am`.
      Results on 8-bit Amira images can move by one pixel compared with 0.3.20 to 0.3.36.
    * 2D Amira images load as 2D again (broken since 0.3.20), so prediction uses the 2D path for
      them.
    * `export_amira` now accepts a tuple of arrays, as its documentation says.
* **🧠 CNN:**
  * *✨ New*:
    * Checkpoints from `tardis_cnn_train` store the pixel size given with `-px`. Prediction rescales
      images to it by default, so a custom model runs at the pixel size it was trained at.
    * When the CNN finds nothing in a file, a warning at the end of the run names the file and
      explains how to check the probability map and the pixel sizes. Before, the file was skipped
      with only a note in `prediction_log.txt`.
  * *🔧 Changed*:
    * `-norm_px` in all prediction scripts: a given value is used, and 0 keeps the image pixel size.
      Without it, images are rescaled to the pixel size stored in the checkpoint, otherwise to the
      default for the structure (15 Å for actin and membranes, 25 Å for microtubules, no rescaling
      for `tardis_predict`).
    * `tardis_cnn_train` stops with a clear message when `-cs` builds a 2D network for 3D patches or
      the reverse, or when the train or test set is empty.
  * *🐛 Bugfixes*:
    * Fixed building CNN training datasets, which always failed with
      `TypeError: 'int' object is not callable` since 0.3.11.
    * `tardis_actin` ignored `-norm_px` values other than 0 and always rescaled images to 15 Å.
    * `-norm_px 0` now turns rescaling off in `tardis_predict` too; before, it was used as a pixel
      size of 0.
    * The test set built by `tardis_cnn_train` could be empty for small datasets (fewer than 5
      images, or 10 or fewer patches per image), and training then failed with `IndexError`. At
      least one patch now goes to the test set, a folder with a single patch no longer fails, and
      patches of image 1 no longer mix with those of images 10 to 19.
    * Training failed with `ZeroDivisionError` when an epoch had fewer than 4 batches.
    * Borders of 3D training masks cleared the second row instead of the first.
* **🕸️ DIST:**
  * *🔧 Changed*:
    * `gelu` no longer uses `torch.jit.script`, which PyTorch does not support on Python 3.14 and
      newer. It now calls `torch.nn.functional.gelu`, the same function; results differ only by
      float32 rounding.

</details>

<details>
    <summary><b>0.3.36 (2026-10-15)</b></summary>

📊 DIST inference at 900 points: peak memory about 7.5 GB → 0.8 GB, with identical predictions.

* **🕸️ DIST:**
  * *🔧 Changed*:
    * Lower memory use for DIST inference. Without gradients, edge features are updated in place,
      one block of rows at a time. Training is unchanged.
  * *🐛 Bugfixes*:
    * Fixed `SelfAttention2D` input layout. It assumed (Rows, Cols, Batch, Dim), but DIST passes
      (Batch, Rows, Cols, Dim), so column attention did not attend across columns. Models with the
      `full`, `full_af`, or `self_attn` structure trained before this fix must be retrained. Shipped
      DIST models use `triang` and are not affected.
    * Fixed the split size in `SelfAttention2D`, so each split of a large attention matrix stays
      within `max_size`.

</details>

<details>
    <summary><b>0.3.10 (2025-01-07)</b></summary>

* **📦 General:**
  * *✨ New*:
    * Filament editor in napari.
  * *🔧 Changed*:
    * Updates and bug fixes for the napari plugin.
  * *🐛 Bugfixes*:
    * Model versioning.
* **🧠 CNN:**
  * *🔧 Changed*:
    * Updated all models.
* **🔬 napari plugin:**
  * *✨ New*:
    * Instance label editor.

</details>

<details>
    <summary><b>0.2.8 (2024-07-22)</b></summary>

* **📦 General:**
  * *✨ New*:
    * General predictor for filament and object structures.
    * Model versioning: from 0.2.8, both new and old model versions can be used.
    * Prediction metadata in all saved files, including the prediction log file.
    * Docker builder.
  * *🔧 Changed*:
    * Updates and bug fixes for the napari plugin.
  * *🐛 Bugfixes*:
    * NumPy 2.0.0 support.
    * Fixes from 0.2.6.
* **🧠 CNN:**
  * *✨ New*:
    * Adaptive threshold as an optional CNN threshold.
    * Model for actin.
  * *🔧 Changed*:
    * New scaling types for up- and down-scaling images before and after prediction.
* **🔬 napari plugin:**
  * *✨ New*:
    * Training workflow in the napari plugin.
    * General predictor for trained CNN models, including filament and object instance
      segmentation.
    * Prediction workflow for every structure supported by TARDIS-em 0.2.8.

</details>

<details>
    <summary><b>0.2.7 (2024-05-28)</b></summary>

* **📦 General:**
  * *🐛 Bugfixes*:
    * Predicting multiple files in a batch.

</details>

<details>
    <summary><b>0.2.6 (2024-05-24)</b></summary>

* **📦 General:**
  * *✨ New*:
    * Actin prediction.
    * Point clouds can be predicted directly from the command line.
  * *🐛 Bugfixes*:
    * Predicting multiple files in a batch.

</details>

<details>
    <summary><b>0.2.4 (2024-05-10)</b></summary>

*Intended as the release submitted with Nature Methods 2024.*

* **📦 General:**
  * *✨ New*:
    * Visualization for semantic masks.
  * *🐛 Bugfixes*:
    * A few fixes from 0.2.2.
    * Conda upload.
  * *📝 Docs*:
    * Documentation.

</details>

<details>
    <summary><b>0.2.1 (2024-05-09)</b></summary>

*Intended as the release submitted with Nature Methods 2024.*

* **📦 General:**
  * *✨ New*:
    * PyPI and conda installation.
    * Scripting with TARDIS-em.
  * *🔧 Changed*:
    * Better prediction for microtubules and membranes (fewer false positives).
    * Updated membrane and microtubule module predictions.
  * *📝 Docs*:
    * Updated usage tutorials.
* **🧠 SpindleTorch:**
  * *🔧 Changed*:
    * Updated the FNet_attn model.
* **🕸️ DIST:**
  * *🔧 Changed*:
    * Retrained the DIST model on simulated datasets.
    * Two models: one for filaments and general 2D structures, one for 3D objects such as
      membranes, mitochondria and LiDAR data.

</details>

<details>
    <summary><b>0.1.5 (2023-12)</b></summary>

* **📦 General:**
  * *🔧 Changed*:
    * Better prediction handling.
    * Updated membrane and microtubule module predictions.
  * *📝 Docs*:
    * Usage tutorials.
* **🧠 SpindleTorch:**
  * *✨ New*:
    * BCE_MSE loss function, to reduce false-positive predictions and smooth out labels.
  * *🔧 Changed*:
    * Better model generalizability. Scaling optimization removed, so prediction is stable whatever
      the pixel size.
    * New CNN module structure.

</details>

<details>
    <summary><b>0.1.2 (2023-08-10)</b></summary>

* **📦 General:**
  * *🐛 Bugfixes*:
    * Installation on ARM64 (aarch64) machines.

</details>

<details>
    <summary><b>0.1.1 (2023-08-10)</b></summary>

* **📦 General:**
  * *🐛 Bugfixes*:
    * General bug fixes.
  * *📝 Docs*:
    * Documentation update.

</details>

<details>
    <summary><b>0.1.0 (2023-08-10)</b></summary>

* **📦 General:**
  * *✨ New*:
    * Full support for over-the-air (OTA) updates of the entire package.
    * Filament filtering that removes false-positive rapid 150-degree connections.
    * Each instance receives a segmentation confidence score, by which predictions can be filtered.
  * *🔧 Changed*:
    * Microtubule output is sorted by length.
  * *🐛 Bugfixes*:
    * AWS access denied error on some networks.
    * Bugs in the final filament filtering algorithms.
    * A few other bugs.
  * *📝 Docs*:
    * Documentation update.
* **🧠 SpindleTorch:**
  * *🔧 Changed*:
    * Updated the FNet CNN model for 3D membranes.
    * Better handling of the pixel size, prompts and normalization.
* **🕸️ DIST:**
  * *✨ New*:
    * A confidence value for each filament instance, based on filament length and shape.
  * *🔧 Changed*:
    * Updated the DIST model for 2D and 3D membranes.
    * Better filament filtering.
  * *🐛 Bugfixes*:
    * A few issues in the membrane segmentation pipeline.

</details>

<details>
    <summary><b>0.1.0-RC3 (2023-08-25)</b></summary>

* **📦 General:**
  * *✨ New*:
    * Full support for 2D data.
    * New output format `.ply`.
    * New general `tardis` call.
    * Helper functions `csv_am` and `am_csv`.
    * Instance prediction from semantic binary masks.
  * *🔧 Changed*:
    * Code formatted with Black.
    * Introduced the TARDIS logo and rebranded to Tardis-PyTorch.
    * Optional checkpoint for all TARDIS calls.
    * Better training of CNN and DIST by users.
    * Amira output can be a raw point cloud.
  * *🐛 Bugfixes*:
    * MRC read-out during training forcibly rotated `.mrc` files.
    * Saving `.mrc` files.
  * *🗑️ Removed*:
    * The Open3D library (conflict on CentOS 7).
* **🧠 SpindleTorch:**
  * *🔧 Changed*:
    * Retrained the FNet_32 model for membranes and microtubules.
    * Trained FNet_32 for 2D membrane segmentation.
    * 2D CNN network set-up.
* **🕸️ DIST:**
  * *✨ New*:
    * Simulated data for training on filament-like structures.
    * Experimental SparseDist model, for more memory-efficient instance segmentation.
    * Distance embedding with a range value.
  * *🔧 Changed*:
    * Retrained the model on simulated and real data.
    * Fine-tuned settings for prediction and post-processing.
    * Better visualization outputs.
    * Optimized the mCov metric.
    * Rebuilt the graph prediction function to be more robust.
    * Reverse-engineered Open3D voxel down-sampling and added random down-sampling.

</details>

<details>
    <summary><b>0.1.0-RC2-HotFix2 (2023-03-28)</b></summary>

* **📦 General:**
  * *✨ New*:
    * Rotation for CNN prediction.
  * *🐛 Bugfixes*:
    * Saving `int8` semantic output as `.mrc`.

</details>

<details>
    <summary><b>0.1.0-RC2-HotFix1 (2023-03-23)</b></summary>

* **📦 General:**
  * *🐛 Bugfixes*:
    * Loading corrupted `.mrc` files.
    * Loading and saving `.mrc` and `.rec` files (reading the header size).
    * Loading new Amira spatial graphs with coordinates in nm, not Å.
    * Small fixes in the general prediction loops.
    * Missing membrane instance prediction output.

</details>

<details>
    <summary><b>0.1.0-RC2 (2023-03-22)</b></summary>

* **📦 General:**
  * *✨ New*:
    * Support for PyTorch 2.0.
    * Benchmark entry.
    * ClBCE and ClDice loss functions.
    * Binary Amira image file export.
    * Full membrane support (training and prediction of cryo-membranes).
    * Custom learning-rate scheduler ISR (inverse square root).
  * *🔧 Changed*:
    * Loss function tests and general clean-up.
    * Formatting and missing TardisErrors.
    * 20× faster TARDIS logo on Linux and macOS.
  * *🐛 Bugfixes*:
    * Small bugs in metric calculation.
  * *📝 Docs*:
    * All documentation converted to Markdown.
* **🧠 SpindleTorch:**
  * *✨ New*:
    * clDice and clBCE loss functions, tested.
  * *🔧 Changed*:
    * Support for the membrane training dataset.
    * Normalization changed globally from 0–1 scaling to image standardization (−1 to 1) with mean
      and standard deviation.
* **🕸️ DIST:**
  * *✨ New*:
    * Node embedding with random Fourier features.
    * The mCov metric is calculated during training, and checkpoints are saved based on it.
  * *🔧 Changed*:
    * Point cloud visualization works with or without animation.

</details>

<details>
    <summary><b>0.1.0-RC1 (2023-02-08)</b></summary>

* **📦 General:**
  * *✨ New*:
    * TardisError for all error handling.
    * Amira export builds multi-label files.
    * Data competition with Amira mesh output.
    * A license footnote.
  * *🔧 Changed*:
    * General code optimized for speed.
    * Optimized post-processing of spatial graphs.
  * *🐛 Bugfixes*:
    * Post-processing of spatial graphs.
    * Amira export format.
    * AWS weight import when AWS does not allow read access.
* **🏗️ Code restructure:**
  * *🔧 Changed*:
    * Automated tests for all Python versions.
* **🧠 SpindleTorch:**
  * *🔧 Changed*:
    * Rebuilt interpolation for images and masks.
    * Simpler building of training and test datasets.
    * Redid mask building from coordinates.
    * `Build_Point_Cloud`.
    * New model trained with optimized image normalization.
  * *🐛 Bugfixes*:
    * Image normalization in a few very specific cases.
* **🕸️ DIST:**
  * *✨ New*:
    * DataLoader for Stanford data.
    * Spline filtering includes geometric filtering and a spline margin.
  * *🔧 Changed*:
    * DIST distance embedding for ground-truth data is computed differently.
    * Point cloud normalization: microtubules are normalized by pixel size, everything else by the
      Open3D down-sampling value, with optional random down-sampling.
    * F1 evaluation metric and BCE loss without the diagonal axis.
  * *🐛 Bugfixes*:
    * Point cloud segmenter fed with coordinate indices as float instead of int.

</details>

<details>
    <summary><b>0.1.0-beta2 (2022-09-14)</b></summary>

* **🏗️ Code restructure:**
  * *🔧 Changed*:
    * Tests for the whole of TARDIS-em.
    * Pushed to the RC branch.
  * *📝 Docs*:
    * Finished documentation with Sphinx.
* **🧠 SpindleTorch:**
  * *✨ New*:
    * Cryo-membrane model support and a prediction module for cryo-membranes.
    * Pure probability prediction output in float32.
  * *🔧 Changed*:
    * More support for 2D images when building test and train datasets.
  * *🐛 Bugfixes*:
    * Building the train dataset, with a small restructure (more in the documentation).
  * *🗑️ Removed*:
    * The scaling module (extensive tests showed no benefit).
* **🕸️ DIST:**
  * *🔧 Changed*:
    * Last clean-up before the ICLR 2023 release.
* **📦 General:**
  * *✨ New*:
    * MRC and CSV file outputs.
  * *🔧 Changed*:
    * Support for Python 3.11 (waiting for PyTorch and Open3D).
    * `requirements.txt` includes PyTorch with support for different operating systems.

</details>

<details>
    <summary><b>0.1.0-pre_beta2 (2022-09-14)</b></summary>

* **🏗️ Code restructure:**
  * *🔧 Changed*:
    * Clean-up and reorganized code.
    * SLCPY merged into SpindleTorch and DIST.
    * Rebuilt the main classes to be more general, and simplified the overall structure.
    * Separate development requirements.
    * Cleaned up AWS S3 loading and removed old models from the S3 bucket.
  * *📝 Docs*:
    * Full documentation with Sphinx.
* **🖼️ SLCPY:**
  * *🗑️ Removed*:
    * Removed; SpindleTorch and DIST took over its code.
* **🧠 SpindleTorch:**
  * *🔧 Changed*:
    * Retrained FNet_16, FNet_32, UNet_16 and UNet_32.
* **🕸️ DIST:**
  * *✨ New*:
    * DIST for semantic segmentation.
    * Node feature embedding with images or RGB values.
  * *🔧 Changed*:
    * Retrained the model on ScanNet v2, then on ScanNet v2 with RGB.
* **📦 General:**
  * *✨ New*:
    * MRC export.
    * `tardis_dev`, with separate stable and development branches.
  * *🔧 Changed*:
    * Overall stability improvements.
    * The TARDIS logo is integrated with all TARDIS modules.
    * Tests for the whole of TARDIS-em.
  * *🐛 Bugfixes*:
    * Image data loading and merging for `int8` and `uint8`.
    * Amira binary import. It assumed that Amira stores all binary data as `uint8`, but Amira files
      can be `uint8` or `int8`, and mask data can be binary or ASCII.
    * Image normalization, so training and prediction get correctly normalized input.
    * Minor bugs from pre-beta2, plus new additions for beta2.

</details>

<details>
    <summary><b>0.1.0-beta1 (2022-09-14)</b></summary>

* **🕸️ DIST:**
  * *✨ New*:
    * Classification model based on DIST.
    * Spline smoothing in graph prediction.
    * Support for the `.ply` file format and meshes.
  * *🔧 Changed*:
    * Simpler patching of big point clouds, with fewer patches.
    * The model structure is stored in the model weight file.
    * Faster data loader during training.
    * Retrained models with different DIST structures for the paper, to find the best approach.
    * Point cloud segmentation from graph probabilities moved from greedy to 1-step-back
      segmentation, with faster building and reading of the adjacency matrix.
  * *🐛 Bugfixes*:
    * `initial_scale` in model `nn.Module`s.
    * Graph builder for ScanNet and PartNet.
    * Masking of the adjacency matrix for points that are already connected.
* **🧠 SpindleTorch:**
  * *✨ New*:
    * New FNet model, trained.
    * Ground-up rebuild of the SpindleTorch model, with a new Big UNet that combines UNet and
      UNet3Plus. Retrained UNet and UNet3Plus were rejected because Big UNet is better.
  * *🔧 Changed*:
    * Quickly retrained the model on a hand-curated dataset.
    * Standardized pixel size input: all data are rescaled to a pixel size of 2.32.
    * Up-sampling uses `align_corners=False` (was `True`).
    * New training data from @Stefanie_Redemann and @Gunar.
    * Faster prediction with the new Big UNet model.
* **🖼️ SLCPY:**
  * *✨ New*:
    * The MRC2014 file format extends the readable formats.
  * *🔧 Changed*:
    * Faster and better post-processing.
    * Image data are processed at a standardized pixel size of 25 Å.
    * Better import of binary Amira files: the pixel size calculation now accounts for Amira's
      behaviour when a tomogram is trimmed.
  * *🐛 Bugfixes*:
    * Interpolation for up-sampled datasets.
    * Floating-point precision in Amira output (3 → 15 digits).
    * Reading `.rec` and `.mrc` files, which can be `int8` (values −128 to 127) or `uint8` (values
      0 to 255).
* **📦 General:**
  * *✨ New*:
    * New log progress window.
  * *🔧 Changed*:
    * Cleaner log output.
    * Loss functions moved to a common directory.
    * Clean-up, with Flake8 and pytest fixes.
    * Global tuning of segmentation quality.

</details>

<details>
    <summary><b>0.1.0-alpha6 (2022-07-12)</b></summary>

* Checked the image embedding pipeline (normalization to enhance features).
  * New normalization `RescaleNormalize`, which spreads the histogram from the 2nd to the 98th
    percentile of the intensity distribution.
* Retrained models for microtubules and membranes (generalization).
* Redid point cloud normalization.
* Faster training through an optimized DataLoader.
* TODO: retrain the microtubule model with real image data.
* Closed issues #7 and #9.
* `dist_embedding` can be removed as an input.
* SpindleTorch rebuilt to work on 2D and 3D datasets.
* Simpler DIST training progress bar (prints removed).
* Visualizer module for point clouds.
* Hotfix for coordinate output to fit the Amira coordinate transformation.
* Spelling and documentation fixes.
* Bumped versions of DIST and SLCPY.
* Cleaned code and documentation.

</details>

<details>
    <summary><b>0.1.0-alpha5 (2022-04-25)</b></summary>

* Renamed GraphFormer to DIST (Dimensionless Instance Segmentation Transformer).
* DIST updates:
  * Metric evaluation set-up.
  * Changes in point cloud handling, with normalization based on K-NN distance.
  * Set-up for easy dissection of the model.
  * DIST version 0.1.5.
  * Evaluation pipeline.

</details>

<details>
    <summary><b>0.1.0a2-alpha4 (2022-04-25)</b></summary>

* Better handling of graph prediction.
* Fixed issues #4 to #6.
* Small bug fixes for GraphFormer during training.
* Point cloud normalization before training and prediction.

</details>

<details>
    <summary><b>0.1.0-alpha1 (2022-04-13)</b></summary>

* Renamed tardis to TARDIS-em.
* Tests for all modules.
* Integrated SLCPY, SpindleTorch and GraphFormer.
* General workflow for microtubule prediction:
  * SLCPY:
    * Loading of `.tif`, `.am`, `.mrc` and `.rec` data in 2D and 3D.
    * All SLCPY modules included.
    * Amira point cloud output moved from GraphFormer.
    * Workflows for data pre- and post-processing.
  * SpindleTorch:
    * All SpindleTorch modules included.
    * Standard workflows for training and prediction of 2D and 3D images.
  * GraphFormer:
    * All GraphFormer modules included.

</details>

<details>
    <summary><b>0.0.1 (2022-03-24)</b></summary>

* Initial commit.

</details>
