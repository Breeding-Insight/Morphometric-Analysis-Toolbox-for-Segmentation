# Changelog

## Unreleased — clearer workflow and higher-contrast theme

- The SAM 3 tool refines an outline before saving it. Clicks add include
  points, and Alt-click or right-click adds exclude points; an amber preview
  updates after each one. **Add object** (Enter), **Add to selected**, or **Cut
  from selected** saves it, Backspace removes the last point, and Esc clears
  them. New pixels never take pixels that belong to another object. On images
  larger than 1008 px, the first point sets a dashed window that SAM 3 works
  inside. The README explains installing the optional extras and downloading
  the weights.
- Import images → **Manage images** lists every image in the project; select
  some and choose **Delete** to remove them entirely (rows, saved revisions,
  and the project's copies of the image) after a confirmation. Files you
  imported from are never touched. Images already in a dataset release cannot
  be deleted, so later releases keep their splits; exclude those in Review.
  Rerunning `regionlab segment` drops results for deleted images.
- The Threshold tool can work on **Greenness** as well as brightness, with a live
  preview that matches what is saved. Flash fill takes a hole size limit (% of
  the object), so pinholes fill and larger holes such as insect damage stay; the
  Objects list shows each object's holes. Both carry into settings saved for
  full-resolution runs (`fill_hole_percent`), and objects.csv reports each
  object's hole share and largest hole.
- Import gives images over a per-project limit (16 megapixels by default, set
  under Large images) a shrunken working copy for annotation; the original
  stays full size. State and export manifests record each image's scale and
  original size. Images over Pillow's size guard are reported instead of
  stopping the import.
- `regionlab segment` runs saved settings at full resolution on a project's
  originals (replaying rotations, flips, and crops made in the app) or on a
  folder of images. It writes 16-bit label maps, an objects CSV, previews, and a
  manifest, and resumes where it stopped. Sources and the project database are
  only read. Annotate → Label automatically → Save for full-resolution run saves
  the app's settings for it, in full-resolution pixels.
- `notebooks/leaf_segmentation.ipynb` and `regionlab.segment` find threshold
  settings for large leaf images: try them on previews, confirm them at full
  resolution and across a sample, and save them to JSON. Channels are
  brightness, greenness, saturation, and CIELAB a*. Holes are kept unless a fill
  setting is on. Brightness-only settings keep the same objects as Label
  automatically (tested).

- The start page lists every project in the projects folder, nested folders
  included, with image and approval counts and an Open button. Folders are
  chosen in Finder (or the system picker) instead of typed paths, here and for
  importing a folder; typing appears only when no picker can open. Listing
  reads projects without writing to them.

- Annotate leads with a live **Threshold** bar above the canvas (Otsu, manual,
  and the MATS presets). Point at a highlighted region to preview it; click to
  make it an object. Pixels of existing objects are never picked again.
- **Flash fill** (MATS hole filling), off by default: a toggle for picked
  regions, a click tool for one object or one hole, and Flash fill all objects.
  **Label automatically** adds every threshold region or only the largest.
- Tools are grouped as Computer vision (Threshold, Smart box, Flash fill) and
  Draw and edit (Polygon, Rectangle, Brush, Eraser, Select). GrabCut is now
  Smart box and runs on a crop around the box; Crop moved to Prepare image.
- An Objects list replaces "Drawing adds to". New objects become selected, and
  Brush and Eraser edit the selected object; Shift adds and Alt cuts.
- The canvas outlines every object, previews brush strokes at their real width
  with a size cursor, closes polygons on the first point, double-click, or
  Enter, pans with Space or right-drag, and renders sharply at full width.

- Start page with separate create and open cards. Creating a project inside a
  non-empty folder is refused, so source image folders are never written to.
- Sidebar navigation in workflow order (Overview, then steps 1–5) with a project
  card and progress bar. Overview shows each step's state and a Continue button.
- Review is now a check-and-approve screen with label outlines, an object list,
  and Approve, Approve as empty image, Needs fixes, and Exclude actions. Review
  controls left Annotate, which gains "Mark as no objects".
- Plain status language shown for stored values: Not started, To review, Needs
  fixes, Approved, Excluded. Stored values and exports are unchanged.
- "Next image" instead of "Save and next", and themed canvas buttons.
- Import reports imported, duplicate, and failed files separately. Classes show
  color swatches and suggest an unused color. Export shows readiness first and
  blocks splits that do not total 100%.
- Deep plum sidebar, white workspace, 3.8:1 borders, and status colors. The
  packaged config.toml is the only theme source; the launcher no longer
  overrides it.

## 0.1.0 — RegionLab

- Independent RegionLab package and launcher, derived from a copy of MATS.
- Plum/lilac workspace and teal class overlays.
- Persistent projects, immutable annotation revisions, safe source-image import.
- Multiple classes/objects, polygon/rectangle/brush/eraser masks, thresholding,
  rectangle-initialized GrabCut, crop, 90-degree rotation, and horizontal flip.
- Review states, intentional negatives, grouped frozen splits, dataset releases.
- MATS source and documentation retained as excluded legacy reference material.
