# CLI reference

MATS installs a single `mats` command with four subcommands:

```
mats run             Batch-measure a folder of images (the default).
mats app             Launch the Streamlit GUI.
mats fetch-weights   Download the model checkpoints.
mats doctor          Report weights, devices and QR decoders.
mats --version       Print the installed MATS version.
```

`mats -i IN -o OUT ...` with no subcommand is treated as `mats run -i IN -o OUT ...`.

## `mats run`

Measures every image in a folder and writes a CSV.

```bash
mats run -i ./images -o ./out -r results.csv --sheet-dimensions 12x12in
```

| Flag | Description | Default |
|---|---|---|
| `-i, --input_dir, --input-dir` | Directory of images to analyze. | prompted if omitted (interactive) |
| `-o, --output_dir, --output-dir` | Directory for masks / target boxes. | prompted if omitted (interactive) |
| `-r, --results_path, --results-path` | Measurement CSV path. | `./leaf_morpho_results.csv` |
| `--sheet-dimensions` | Finished Template Creator sheet size as `<w>x<h><unit>`, e.g. `12x12in` or `30x30cm`; MATS derives calibration using Creator margins. | read from QR |
| `-t, --template_dimensions, --template-dimensions` | Legacy/custom marker-centre calibration area. Retained for existing scripts and non-Creator sheets. | unused |
| `--output-mode` | `masks` (segment leaves) or `target-boxes` (only save corrected boxes). | `masks` |
| `--mask-method` | `birefnet` (accurate, GPU), `threshold` (fast), or `both` (measure every image with each method; see below). | `threshold` |
| `--threshold-level` | For `threshold` and threshold pre-cleanup exports: `auto` (Otsu), `low` (100), `medium` (125), `high` (150), or a custom integer cutoff `1`–`255` (e.g. `--threshold-level 140`). Grayscale pixels at or below the cutoff count as leaf. | `auto` |
| `--csv-schema` | `full` (area/width/length + per-axis pixels-per-selected-unit) or `compact`. | `full` |
| `--results-unit` | CSV measurement unit: `mm`, `cm`, or `in`. | `cm` |
| `--measure-pre-cleanup` | Measure from the raw binary segmentation before gap closing and hole filling, after clearing the edge margin and dropping stray pieces (see below). | off (cleaned mask) |
| `--clean-margin` | With `--measure-pre-cleanup`: width of the band cleared along every target-box edge, as a percent of the box's shorter side, `0`–`10`. `0` clears nothing. | `1` |
| `--stray-gap` | With `--measure-pre-cleanup`: drop pieces whose nearest pixel is farther from the leaf than this fraction of the leaf's bounding-box diagonal, `0`–`10`. `0` keeps only the leaf. | `0.25` |
| `--clean-size` | With `--measure-pre-cleanup`: after the margin and stray pieces are cleared, remove white specks and fill enclosed holes whose inscribed radius is below this many pixels, `0`–`50`. The app's **Clean size**. | `0` (off) |
| `--object-mode` | `single` measures one specimen per image, the largest object. `multi` counts and measures every separate object, such as seeds (see [Counting seeds](#counting-seeds)). | `single` |
| `--acquisition` | `template` scales a photo by the template's markers. `scan` measures a flatbed scan with no template, scaled by its DPI. | `template` |
| `--scan-dpi` | With `--acquisition scan`: scanner resolution in dots per inch. It overrides the DPI each file records. | from each file |
| `--split-touching` | With `--object-mode multi`: `watershed` splits touching objects (experimental; flagged); `none` counts each connected piece once. | `watershed` |
| `--split-strength` | With watershed: `standard`, `strong`, or `aggressive`. Stronger settings split shallower joins in dense clusters, with more risk of splitting one seed into several. Ignored with `--split-touching none`. | `standard` |
| `--min-object-fraction` | With `--object-mode multi`: pieces smaller than this fraction of a typical object's area are debris, `0`–`1`. | `0.25` |
| `-w, --workers` | Parallel workers. Only the CPU `threshold` path over pre-made target boxes parallelizes; model-backed runs use one worker. | auto |
| `--save-axes` | Also write per-image length/width overlay images for QC. | off |
| `--export` | Repeatable: `pre-cleanup`, `overlay`, `cutout`, `axes`. Overlays, cutouts, and axes use the selected measurement mask. | none |
| `--pre-cleanup-methods` | With `--export pre-cleanup`: `selected` (every `--mask-method` method), `threshold`, `birefnet`, or `both`. Requesting BiRefNet runs it for every image and requires its local checkpoint. | `selected` |
| `--no-target-boxes` | Do not save newly rectified target boxes. Existing target-box inputs are never copied. | off |
| `--no-masks` | Do not save cleaned masks. This does not change the measurement source. | off |
| `--no-failure-log` | Do not write `leaf_morpho_failures.csv`. | off |
| `--dataset-format` | Also create a training dataset ZIP: `png` image/mask pairs, `yolo-seg`, `yolo-detect`, or `coco` segmentation. | off |
| `--dataset-split TRAIN VAL TEST` | Train/validation/test percentages; must total 100. | `70 20 10` |
| `--dataset-seed` | Seed for reproducible split assignments. | `42` |
| `--dataset-method` | Labeling method when `--mask-method both` is selected. | first selected method |
| `--dataset-mask-source` | `measured` or `raw` pre-cleanup mask. | `measured` |
| `--dataset-groups CSV` | UTF-8 CSV with `sample_id,group_id`; keep photos of a group in one split. | no grouping |

For example, create a YOLO segmentation dataset alongside the measurement CSV:

```bash
mats run -i ./images -o ./out -r results.csv --sheet-dimensions 12x12in \
  --dataset-format yolo-seg --dataset-split 70 20 10 --dataset-seed 42
```

The ZIP is written to `-o` as `mats_training_<method>_<format>.zip` (with a
numeric suffix if that filename already exists). It includes a `manifest.json`
with actual split counts, excluded pairs, and conversion notes. Target-box
images and measured masks are paired even if `--no-target-boxes` or `--no-masks`
was used; temporary previews are removed after the ZIP is built. Labels are
generated by MATS and should be reviewed before training. YOLO polygons cannot
preserve mask holes; COCO run-length masks can. A group CSV may shift the exact
split percentages because a group always stays together.

Pre-cleanup masks are binary segmentations before gap closing, hole filling,
and removal of smaller objects. BiRefNet masks are already thresholded, not
probability maps. `--pre-cleanup-methods both` writes
`{sample_id}_mask_precleanup_threshold.png` and
`{sample_id}_mask_precleanup_birefnet.png`. Only a `--mask-method` method
determines area, width, and length in the CSV. With `--output-mode target-boxes`,
segmentation exports are ignored. The results CSV is always written.

`--measure-pre-cleanup` uses the selected method's raw binary mask for measurements.
First it clears a band `--clean-margin` percent of the box's shorter side wide along
every edge of the target box. The template's printed box outline runs through the
marker centres, so after perspective correction it lies on that edge; clearing it
first means the outline can never outweigh, and replace, a small leaf. The
measurement is then anchored on the leaf, the largest remaining object. Any other
piece that touches the cleared band (the rest of a printed line, marker remnants,
shadows at the sheet edge) is dropped, and so is any piece farther from the leaf
than `--stray-gap` times the leaf's bounding-box diagonal. A thin piece in the band
is never taken as the leaf. Area counts every remaining foreground pixel,
including specks near the leaf, while width and length span the remaining
foreground extent. Holes remain excluded from area. Lay leaves inside the printed
box: any part of a leaf within the margin is cleared too. Raise `--stray-gap` when
a leaf's parts lie apart, such as separated leaflets; lower it to drop specks
closer to the leaf.

`--clean-size` then cleans what is left by size. Each remaining piece and each
enclosed hole is sized by its inscribed radius, the distance from its deepest
pixel to its edge. White specks with a radius below the clean size are removed,
and holes with a radius below it are filled; the leaf is always kept, and nothing
is flash-filled, so a hole at least that large stays excluded from area. It is the
**Clean size** slider in the app, and gives exactly the mask that slider previews.
For example, measure raw masks at the medium threshold, removing specks and
filling holes under 3 px:

```bash
mats run -i ./images -o ./out -r results.csv --sheet-dimensions 12x12in \
  --measure-pre-cleanup --threshold-level medium --clean-size 3
```

Without this flag, measurements use the cleaned mask as before. This setting is
independent of `--export pre-cleanup`, which writes the raw mask exactly as
segmented, stray pieces included. Each results CSV has a `.meta.json` companion
recording the MATS version, source filenames, calibration input and successful
per-image calibration, segmentation method, unit, and schema. It records the
effective Otsu mode/cutoff where used, plus clean margin, stray gap, and clean
size for pre-cleanup runs.

`--mask-method both` detects markers once per image and then measures it with
Otsu and with BiRefNet. Each method gets its own results CSV and failure log,
named from `-r` with a method suffix — `leaf_morpho_results_threshold.csv` and
`leaf_morpho_results_birefnet.csv` — in the same schema as a single-method run.
Each method's cleaned masks, overlays, cutouts, and axes also end in
`_threshold` or `_birefnet` (for example `{sample_id}_mask_birefnet.png`);
target boxes are shared. A run with one method keeps the unsuffixed names.

### Counting seeds

`--object-mode multi` counts and measures every separate object in an image
instead of the largest one. For a flatbed scan, add `--acquisition scan`: the
whole image is measured with no markers or QR code, and the scale comes from
`--scan-dpi` or, failing that, the resolution recorded in each file.
Placeholder values such as 72 or 96 dpi are not trusted. Without a DPI, objects
are still counted and measured in pixels, the physical columns are `NA`, and
the failure log notes the missing scale.

```bash
mats run -i ./scans -o ./out -r seeds.csv \
  --acquisition scan --object-mode multi --scan-dpi 600 --results-unit mm
```

The steps for each image:

1. **Segment.** The image is thresholded (Otsu by default; BiRefNet is allowed
   but not tuned for seeds), with none of the leaf cleanup.
2. **Trim thin protrusions.** Stalks, hairs and one-pixel bridges are removed
   by an opening sized to the seeds.
3. **Reject debris.** Pieces below `--min-object-fraction` of a typical
   object's area are counted as rejected.
4. **Split touching seeds.** With `--split-touching watershed`, a piece is
   split only when it has several distance-transform peaks. When single-peak
   objects are available as a reference, its area must also exceed the preset
   minimum relative to their median area (see below).
5. **Fill holes.** A hole is filled only when a single seed surrounds it. A gap
   enclosed by several seeds never counts as seed area.

For dense clusters, add `--split-strength strong`, then try
`--split-strength aggressive` if the numbered overlay still shows merged seeds.
The presets lower the required peak prominence and the minimum cluster area:

| Strength | Peak prominence / typical inscribed radius | Minimum cluster area / median single-peak area |
|---|---|---|
| `standard` | 0.10 | 1.4 |
| `strong` | 0.05 | 1.2 |
| `aggressive` | 0.02 | 1.1 |

The area guard applies only when single-peak objects provide a reference.
The minimum peak height remains half the typical inscribed radius for all
presets. Stronger splitting may overcount irregular seeds; inspect the orange
split outlines. It cannot recover fully hidden seeds or separate a cluster with
no distinct distance peaks. These presets are experimental and have not been
validated across species. Split-object areas describe the partitioned visible
mask, not reconstructed areas of overlapping seeds.

On a template photo, the band along the target-box edge is cleared first,
exactly as for leaves.

The run writes three kinds of output. The results CSV (`-r`) has one row per
image:

| Column | Meaning |
|---|---|
| `count` | Objects counted. `NA`, never 0, when the image failed. |
| `count_measured` | Whole objects used for the means. |
| `count_blobs` | Connected pieces before splitting. |
| `count_split_objects` | Objects split from a touching group. |
| `count_possible_clusters` | Unsplit objects meeting the selected strength's minimum cluster area, likely overlapping seeds counted once. |
| `count_area_estimate` | Cross-check: each piece counted as its area ÷ a single seed's area. |
| `count_rejected` | Debris pieces. |
| `count_edge_clipped` | Objects touching the image edge, or the cleared band. |
| `mean_area_{u}2`, `mean_length_{u}`, `mean_width_{u}` | Means over whole objects: not split, not edge-clipped, not a possible cluster. |
| `px_per_{u}_width`, `px_per_{u}_height` | The scale on each axis. |
| `calibration_source` | `template`, `dpi-override`, `dpi-metadata`, or `none`. |
| `status` | `ok`, or the reason the scale or image failed. |

`<results>_objects.csv` has one row per object:

| Column | Meaning |
|---|---|
| `object_id`, `blob_id` | Object number in its image, matching the overlay; the connected piece it came from. |
| `split`, `edge_clipped`, `possible_cluster` | QC flags. |
| `centroid_x_px`, `centroid_y_px` | Position in the image. |
| `area_{u}2` | Pixel count divided by both axis scales. |
| `length_{u}`, `width_{u}` | Long and short sides of the minimum-area rotated rectangle. The outline is scaled per axis first, so anisotropic pixels never skew them. |
| `perimeter_{u}` | Length of the traced outline. |
| `circularity` | `4π · area / perimeter²`; a pixelated disk scores about 0.93. |
| `roundness`, `aspect_ratio` | ImageJ's Round and AR: `4 · area / (π · major²)` and `major / minor`. They use the ellipse with the object's second moments, scaled to its area. |
| `area_px`, `length_px`, `width_px` | Pixel sizes, written even without a scale. |

Each image also gets `{sample_id}_objects_overlay.jpg`, with numbered outlines:

- green: whole object;
- orange: split from a touching group;
- magenta: possible cluster;
- red: at the edge;
- grey box: rejected debris.

`{sample_id}_mask.png` holds the counted objects. With `--mask-method both`,
each method writes its own pair of CSVs (`seeds_threshold.csv`,
`seeds_threshold_objects.csv`, …), and the counts are never combined. The
`.meta.json` companion also records `acquisition`, `scan_dpi`, `object_mode`,
`split_touching`, `split_strength`, and `min_area_frac`, plus the per-image DPI and its source.

Seed counting cannot be combined with `--measure-pre-cleanup`, `--save-axes` /
`--export axes`, `--dataset-format`, or `--output-mode target-boxes`. A scan
takes no `--sheet-dimensions` or `--template-dimensions`. MATS stops with an
error rather than ignoring a contradictory flag.

Limits:

- Spread seeds so they do not overlap. Lightly touching seeds are split, but
  piles and heavy overlap are counted short, and the count cannot recover
  seeds hidden under others.
- Check each overlay against the count. A large gap between `count` and
  `count_area_estimate`, or any `count_possible_clusters`, marks an image to
  inspect or rescan.
- Average seed weight needs a separately weighed batch: its mass divided by its
  count.

### Interactive vs non-interactive

If `--input_dir` / `--output_dir` are omitted **and** a terminal is attached,
`mats run` prompts for them. Under a job scheduler or any non-TTY context it
fails fast with a clear message instead of hanging on a prompt — always pass
`-i` and `-o` in scripts.

### Workers

Model-backed inference (RF-DETR, BiRefNet) shares one in-process model, so those
runs execute on a single worker regardless of `-w`. Parallelism helps only when
you re-segment already-extracted `*_target_box` images with `--mask-method
threshold`.

## `mats fetch-weights`

```bash
mats fetch-weights                 # RF-DETR only (default)
mats fetch-weights --all           # both checkpoints
mats fetch-weights --only birefnet --source lfs # explicitly fetch just BiRefNet
mats fetch-weights --force         # re-download even if present
```

Git LFS downloads write to the Git checkout's `weights/` directory.
`MATS_WEIGHTS_DIR` is for pre-staged local or shared checkpoints; a configured
Hugging Face source may use it as its download destination. See
[weights.md](weights.md).

## `mats doctor`

Prints the resolved checkpoint paths and whether they exist, the Torch version
and available devices, and which QR-decoding backends are available (OpenCV by
default; `pyzbar`/`qreader` when the optional `qr` extra is installed). Run it
first whenever something is off.

## `mats app`

Launches the Streamlit GUI. Extra arguments are forwarded verbatim to
`streamlit run`, e.g.:

```bash
mats app --server.port 8502 --server.headless true
```
