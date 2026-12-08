# RegionLab — internal annotation workbench

Status: initial RegionLab implementation is available. README.md describes the
implemented tools and current limitations. This document retains the broader
roadmap, including features that are not yet implemented.

## Purpose and scope

Build a standalone internal app for preparing images, annotating objects or
regions, reviewing labels, and exporting reproducible train/validation/test
datasets. Working name: **RegionLab**. Subtitle: **Image annotation and dataset
preparation**. This is a proposed internal name, not a checked public package
or trademark name.

Start from this copied repository, selectively reuse useful code, and give the
new application its own package, launcher, documentation, and tests. The finished
app must run without MATS, calibration sheets, fiducial detection, measurement
CSVs, or mandatory model checkpoints.

Planning assumptions: local use, one active editor per project, RGB still images,
and masks/regions as the initial priority. Multiple classes and multiple objects
per image belong in the initial data model. Independently drawn boxes also allow
labeling locations that do not have a meaningful foreground boundary. Keypoints,
video, model training, and concurrent team editing are deferred.

## Proposed workflow

**Project → Import → Prepare → Annotate → Review → Split and export**

1. Create or reopen a project. Define classes with stable IDs, names, colors,
   and brief labeling instructions. Choose instance or semantic segmentation
   semantics and define how overlaps and ignored pixels will be handled.
2. Upload multiple images or import a selected local folder into the project.
   Preserve original files, record checksums and source names, normalize EXIF
   orientation in working images, and flag unreadable or unsupported files.
   Begin with JPEG, PNG, and single-page RGB TIFF; report unsupported TIFF
   variants explicitly instead of silently converting scientific data.
3. Prepare each image: zoom/pan for viewing; crop, rotate, straighten, flip,
   and optional four-point perspective correction for dataset preparation.
   Viewing changes never alter exported pixels. Preparation changes create a
   versioned working image and record its transform from the original.
4. Annotate one or more objects/regions, assign classes, and edit boundaries.
   Save draft work automatically after completed operations; provide explicit
   Save and next, undo/redo, and revert-to-saved controls.
5. Review at full resolution. Mark images approved, needs work, excluded, or
   explicitly reviewed as having no objects. An unlabeled image is not a negative.
6. Assign groups, preview split composition, freeze assignments, and export an
   immutable dataset version. Default exports include approved images only,
   including intentional negative examples.

## Main workspace

- Left: searchable thumbnail queue with class/status/group filters and progress.
- Center: large image canvas with pan, zoom, mask opacity, boundary overlay,
  original/working-image comparison, and mask-only inspection.
- Right: tool settings, class selector, object list, visibility/lock controls,
  and review status.
- Bottom: previous, save, save and next, undo, redo, and visible saved/unsaved state.

Keep import, project settings, review, and export as separate screens. Opening
a project lands on an Overview that shows each step's progress and the next
step; the sidebar lists the steps in workflow order. Review is a dedicated
check-and-approve screen rather than controls inside the annotation workspace.

## Annotation tools

First release:

- Rectangle and polygon tools, vertex editing, brush/eraser, and connected-region
  selection. Boxes can stand alone; mask-based boxes are derived from masks.
- Live Otsu/manual thresholding, color-range selection, and explicit inversion.
- GrabCut initialized by a box, with foreground/background strokes to refine
  the result. This interaction is supported by
  [OpenCV's GrabCut implementation](https://docs.opencv.org/4.x/d8/d83/tutorial_py_grabcut.html).
- Optional small-component removal, hole filling, and boundary smoothing with
  a preview before applying. Preserve multiple regions and holes by default.
- Add/subtract/intersect selections, merge selected instances, and separate
  disconnected pieces only on explicit request. A single object may contain
  several disconnected visible regions.
- Undo/redo across drawing and assisted operations; assistance never silently
  replaces accepted labels.

Implemented so far: live threshold region picking (click a highlighted region;
existing objects are excluded), Flash fill of enclosed holes (MATS meaning; off by
default, by toggle, click, or for all objects), automatic labeling of every or
the largest threshold region, box-initialized GrabCut ("Smart box"), and an
optional local SAM 3 click tool (include/exclude points refine a preview that is
saved only on request; weights are supplied by the user).

Later: further plug-in model assistance, potentially including the existing
BiRefNet implementation. Evaluate these on
representative internal images before choosing a model. No automatic downloads;
manual annotation and classical computer vision remain fully usable without ML.

## Persistence and coordinate correctness

Use a project directory containing originals, versioned working images, mask
assets, a SQLite project database, and exported releases. Session state holds
temporary UI state only; reopening the app restores all committed work.

Store stable IDs for projects, source images, working-image revisions, classes,
objects, annotation revisions, and releases. Record source hashes, dimensions,
EXIF handling, transform matrices, group IDs, annotation provenance, tool/model
settings, review status, and timestamps. A mask belongs to an object and a precise
working-image revision; connected components do not define object identity.

Keep exact per-instance raster masks as lossless assets and editable vector
geometry where applicable. Do not depend on polygon conversion to preserve a
mask. Define pixel coordinates, box edge conventions, and rasterization once.
Map screen coordinates through zoom/pan into full-resolution working pixels.
Never save the resized preview as the authoritative annotation.

Preparing an image after labeling creates a new revision: transform every label
with the same geometry, use nearest-neighbor interpolation for label masks,
clip to the valid image extent, and require renewed review. Cropping cannot
recover discarded content; preserve the original image and previous revision.
Brightness/contrast used only for viewing does not change the training image.

Write immutable assets before transactionally committing references in SQLite.
An interrupted save must leave the previous complete revision usable. Use project
locking to prevent two local editing sessions overwriting each other. Provide a
portable project backup containing the database and all referenced assets.

## Dataset construction and exports

- Reuse the current 70/20/10 default as an editable starting point and retain a
  reproducible seed. Save actual assignments; adding images must not reshuffle
  previously frozen train/validation/test membership.
- Group repeated images from the same specimen, source image, acquisition session,
  or experiment before splitting. Crops and derivatives inherit their source's
  group. Exact duplicates cannot cross splits; offer near-duplicate review later.
- Group separation outranks exact percentages. Show actual counts and per-class
  coverage; warn about impossible stratification or empty splits for small sets.
- Freeze test membership for a release. Any future augmentation happens after
  splitting, on training data only.
- Export images with their normal backgrounds and separate labels by default.
  Transparent/background-replaced cutouts are an optional derived asset, with
  the choice recorded in the release manifest.
- First formats: per-instance PNG masks plus JSON metadata, class-index semantic
  PNG masks with an explicit overlap/ignore policy, COCO instance segmentation,
  YOLO detection, and YOLO segmentation. Box-only labels cannot silently become
  segmentation masks.
- Preserve holes and disconnected regions in the internal format and COCO RLE.
  Require an explicit conversion choice when an export format cannot represent
  the annotation faithfully; record all losses or exclusions. Never silently
  turn disconnected parts of one object into different ground-truth objects.
- Every release includes class mappings, source/annotation revision IDs,
  checksums, group and split assignments, tool/model provenance, export settings,
  exclusions, and conversion notes. Export from a fixed snapshot of the project.

## Reuse from this copy

| Existing component | Treatment |
|---|---|
| `src/mats/app/threshold_preview.py` | Reuse live-preview and canvas interaction ideas; generalize beyond leaf masks and run artifacts. |
| `src/mats/dataset_export.py` | Reuse split-count, grouping, encoding, and archive patterns with tests; replace the single-class/single-mask assumptions and allow reviewed negatives. |
| `src/mats/app/output_adjustment.py` | Reuse validation and safe-write concepts; replace measurement CSV updates with annotation revisions. |
| `src/mats/app/specimen_table.py` | Reuse queue/filter/selection concepts where useful. |
| `src/mats/mask_cleanup.py` | Inspect individual operations only; its largest-leaf and edge/stray removal policies are unsuitable defaults for general annotation. |
| MATS core, scaling, marker/QR detection, template creator | Exclude from the new runtime. |
| Existing models and checkpoints | Optional future adapters, outside the basic installation. |

The current exporter is explicitly a `leaf` dataset exporter. It rejects empty
masks, produces one combined detection box per image, and rebuilds splits at
export. These behaviors must change before reuse in RegionLab.

## Technical approach

Retain Python and Streamlit for the local project shell, with a dedicated
JavaScript/TypeScript canvas component. Streamlit's
[custom components v2](https://docs.streamlit.io/develop/concepts/custom-components/components-v2)
supports bidirectional frontend/backend communication. Keep pointer movement,
pan/zoom, and in-progress strokes in the frontend; send completed operations to
Python for persistence and computer vision work. Prototype interaction and
coordinate accuracy before committing to the full UI. A packaged component must
start from the official Streamlit v2 component template.

Separate modules under a new package, provisionally `regionlab`: project storage,
image transforms, annotation operations, CV assistance, review, splitting,
exporters, and app UI. Basic runtime: Streamlit, OpenCV, NumPy, Pillow, and
standard-library SQLite. ML dependencies belong in optional extras and load
lazily. Pin supported versions after the prototype establishes compatibility.

Convert this copy in stages. Keep a recoverable baseline, preserve relevant
attribution/licenses, replace package metadata and the CLI with `regionlab app`,
and rewrite repository guidance around annotation correctness. Prevent publishing
changes back to the MATS remote accidentally. Remove obsolete files and bundled
checkpoint requirements from the new distribution after replacement functionality
is verified; do not delete originals or user datasets during migration.

## Implementation sequence and completion gates

| Phase | Deliverable | Completion gate |
|---|---|---|
| 1. Independent foundation | New identity, launcher, project schema, image import, class definitions, persistent queue | A project reopens after restart; no MATS imports, model weights, or measurement run are required. |
| 2. Canvas and preparation | Pan/zoom, crop/rotate/straighten/flip, transforms, rectangles/polygons/brush, undo/redo | Full-resolution labels align after transforms, zoom changes, save, and reopen. Validate this before expanding UI scope. |
| 3. CV assistance | Threshold/color selection, GrabCut, object selection, explicit cleanup | An operator can isolate several objects, correct boundaries, and retain holes without losing earlier accepted edits. |
| 4. Review and dataset releases | Review states, negatives, grouping, frozen splits, export adapters, release manifest | Exported labels reopen correctly in target consumers; no group or duplicate crosses splits; saved releases are reproducible. |
| 5. Internal pilot | Use representative real images, fix workflow friction, add shortcuts and recovery documentation | Users complete import → annotation → review → train/val/test export and resume interrupted work successfully. |
| Later | Optional model assistance, richer review/import tools, keypoints if needed | Add based on pilot evidence and actual training requirements. |

Testing should focus on correctness: image/label alignment, EXIF orientation,
transforms and bounds, instance identity, holes, overlaps, negative examples,
interrupted saves, frontend reruns, frozen groups, and export round trips. Keep
core tests offline and torch-free. Add browser interaction checks for drawing,
undo/redo, image switching, and persistence; validate exports with the intended
training readers, not only the app's own serializer.

The first useful milestone is one complete vertical workflow: import an image,
prepare it, draw/refine two labeled regions, save, restart, and export matching
images and labels. Expand tools after that workflow is reliable.
