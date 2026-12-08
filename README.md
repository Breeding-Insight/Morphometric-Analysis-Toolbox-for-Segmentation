# RegionLab

**Image annotation and dataset preparation for internal research.**

RegionLab turns images into reviewed object/region annotations and versioned
train/validation/test datasets. Its plum workspace and teal label overlays give
it a distinct identity. It runs locally and requires no model checkpoints.

## Run

Use Python 3.10 or newer in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
regionlab app
```

Windows activation: `.venv\Scripts\Activate.ps1`.
Alternatively, create the environment from `environment.yml` and activate
`regionlab`. The launcher also works as `python -m regionlab`.

The app listens on localhost, port 8501. Use `regionlab app --port 8502` for
another port. The launcher applies the RegionLab theme from any working folder.

### Optional SAM 3

The **SAM 3** tool in Annotate needs PyTorch, Transformers 5 or newer, and a
local copy of Meta's SAM 3 weights. RegionLab never downloads weights itself,
and every other tool works without them.

1. Install the extras: `python -m pip install -e ".[assist]"`.
2. Request access on the [facebook/sam3](https://huggingface.co/facebook/sam3)
   page while signed in to Hugging Face. Meta reviews each request.
3. Once approved, sign in with an access token and download the weights into
   the repository folder, where git ignores `sam3/`:

   ```bash
   hf auth login
   hf download facebook/sam3 --local-dir sam3 --exclude "sam3.pt"
   ```

   `sam3.pt` is a second copy of the weights for Meta's own code; RegionLab
   uses `model.safetensors`. RegionLab finds a `sam3/` folder in the repository
   or the working folder; otherwise choose the folder under **SAM 3 model**.

The model loads on the first click, which takes a little while. The first
click on each image or window also takes a few seconds; later points update
the preview almost at once.

## Workflow

The app opens on a start page. **Your projects** lists every project in your
projects folder (`projects/` beside the launcher, including subfolders) with its
image and approval counts; choose **Open**. **Change folder** and **Open a
project from another folder** use Finder (the system folder picker on Windows and
Linux). **Create a new project** saves into the projects folder. A box for typing
a path appears only when no folder picker can open. The project then opens on
**Overview**, which shows each step's progress and a **Continue** button for the
next one. The sidebar lists the steps in order:

1. **Import images** from uploads or a folder chosen in Finder. Originals are copied into
   the project, exact duplicates are skipped and reported, and EXIF orientation
   is normalized in working images. Start with 8-bit RGB JPEG, PNG, or
   single-page TIFF. An image over 16 megapixels (set under **Large images**)
   gets a shrunken working copy for annotation; its original stays full size
   for full-resolution runs. Uploads take files up to 1 GB each; for many large
   files, **Copy from a folder** uses less memory.
   To remove images, open **Manage images** on the same page, select them in
   the table, and choose **Delete**. This deletes them from the project
   entirely, with their labels and history, after you confirm; the files you
   imported from are not touched. Images already in a dataset release stay;
   exclude them in Review instead, so later releases keep their splits.
2. **Classes** (optional) name the kinds of regions you label and their overlay
   colors. Every project starts with one class, `object`. To remove a class,
   open **Delete a class**, select its name, and confirm with the named delete
   button. This removes the class's objects and sends every affected image back
   to **Review**, including previously excluded images. Images that lose all
   their labels require explicit approval to count as negative examples.
   Each project keeps at least one class, and deleted class IDs stay reserved.
3. **Annotate** starts with the **Threshold** tool. Magenta marks pixels darker
   (or lighter) than the threshold, which updates live as you drag it; **Auto**
   uses Otsu, and the low/medium/high presets match MATS (100, 125, 150).
   Switch the threshold from **Brightness** to **Greenness** to pick green
   leaves apart from paper, black backgrounds, labels, shadows, and glare; 127
   is neutral, and green leaves usually read above 135.
   On a shrunken image, click the overview to open a full-resolution region
   around that point, or use **Zoom region** to drag a box. The box pauses for
   350 ms when its longer edge reaches 1008 original pixels. Release there for
   the default SAM 3 size, or keep holding and drag farther for a larger view. The outline and size
   label turn from amber to teal when either edge exceeds 1008 pixels. The label uses
   full-resolution pixels even on a reduced overview. If the encoded region and
   labels exceed the host’s Streamlit message limit, RegionLab fits a smaller
   box from the same drag corner. SAM 3 processes the entire zoom region at its original pixel spacing. The first click
   selects the location. Use the drawing tools there on as many objects as
   needed, then choose **Return to full image** to move elsewhere. Opening
   the first region saves a full-size working revision with all Prepare steps
   applied. Existing coarse masks keep their IDs and expand by nearest neighbor.
   In the full-resolution region, point at a region to preview it, then click to make it an object. Pixels
   that already belong to an object are never picked again. With an object
   selected (such as right after **Add object** in SAM 3), choose **Add border
   to selected** — or Shift-click directly on the selected object — to merge
   every connected magenta border pixel within **Border reach (pixels)** into
   that object in one step.
   - **Flash fill** fills enclosed holes, as in MATS. It is off by default, so
     real holes are kept. Turn on **Flash fill holes** to fill each region you
     pick, use the Flash fill tool to click an object (or a single hole), or
     choose **Flash fill all objects**. **Holes up to (% of object)** limits it
     to holes no larger than that share of their object, so pinholes fill and
     insect damage stays; 100 fills every hole. The Objects list shows each
     object's holes and its largest one, and a click inside a single hole fills
     that hole whatever its size.
   - **Label automatically** adds threshold regions without clicking: every
     region above a minimum size, or only the largest one, as MATS did.
   - **Color picker** previews the connected region similar in lightness and
     color to a pixel you click. Optionally Shift-click nearby background to
     refine it. Adjust **Color tolerance**, then click **Add region** to save
     the preview as a new object.
   - **SAM 3** outlines the object you click with a local copy of Meta's SAM 3
     model (see [Optional SAM 3](#optional-sam-3)). Each click adds a point
     and updates the amber preview: click more of the object to include it, or
     Alt-click (Option-click) or right-click background to leave it out.
     Nothing is saved until you choose **Add object** (or press Enter) or, with
     an object selected, **Add to selected** or **Cut from selected**. Drag the
     **Snap to edge** bar above the canvas to expand the preview live into
     missed borders, serrations, and fine tips along the local color transition
     (`0` keeps SAM 3's raw outline; **Snap edge** in the Objects panel offers
     the same `Edge snap` slider and **Max reach (pixels)** for already-saved
     objects).
     Backspace removes the last point and Esc clears the points. Pixels that
     already belong to another object stay with it. On an unzoomed large image, the first point sets a dashed
     1008 × 1008 window. In **Zoom region**, include and exclude points can land
     anywhere in the region. SAM 3 pads the region to a square patch grid and
     trims the prediction back to the selected dimensions. Larger grids use
     more accelerator memory.
   - **Smart box** (GrabCut) finds the object inside a dragged box. Turn on
     **Clear dust** to drop small disconnected pixels from each Smart box
     result while keeping the largest piece, or use **Clear dust** in the
     Objects panel to clean the selected object or every object on the image.
     **Dust up to (% of object)** sets the size limit (100 keeps only the
     largest connected piece); it stays off by default so intentional
     disconnected parts are kept. **Polygon** and **Rectangle** draw shapes by
     hand.
   - Threshold, Smart box, Polygon, and Rectangle make a new object, which
     becomes selected. **Brush** and **Eraser** touch up the selected object;
     choose one in the Objects list or click it with **Select**. Hold Shift to
     add to the selected object instead, or Alt (Option) to cut from it.
   - Scroll up, down, or sideways to pan. Shift + scroll pans horizontally.
     Hold Command (macOS) or Ctrl (Windows/Linux) and scroll vertically to zoom.
     Hold Space and drag (or right-drag) to pan in any direction. Polygons finish
     when you click the first point, double-click, or press Enter. **Tool guide**
     lists every tool and key.
   - **Prepare image** rotates, flips, or crops (switch on Crop, then drag the
     area to keep). Labels receive the same transform, and Undo restores
     cropped-away objects during the session.

   Use **Mark as no objects** for an image with nothing to label.
4. **Review** each labeled image with outlines and an object list. Set its
   specimen/source group, then **Approve**, **Needs fixes** (back to Annotate),
   or **Exclude from dataset**. An empty image is approved only through
   **Approve as empty image**, which records it as a negative example.
5. **Export dataset** packages approved images as PNG instance masks, COCO
   segmentation, YOLO detection, or YOLO segmentation. Set split percentages
   (they must total 100%). Repeated images of the same specimen should share a
   group before the first export.

Status names shown in the app map to stored values: Not started (`unstarted`),
To review (`in progress`), Needs fixes (`needs work`), Approved, and Excluded.

Completed edits autosave. In-progress drawings are not saved until completed.
Undo/redo history lasts for the browser session; saved annotation revisions
remain in SQLite. Reopening a project restores the latest saved annotations.
Changing a label returns the image to review. Concurrent edits to the same image
are rejected rather than silently overwriting another session's work.

## Projects and exports

Each project contains `project.sqlite3`, `originals/`, `working/`, and `exports/`.
Keep all four together. To back up a project, close the app and copy the entire
project folder. Source images are never edited in place.

Releases contain the working images with their backgrounds, separate labels,
and `manifest.json` with class mappings, source and image checksums, annotation
revisions, group assignments, split counts, and negative-image flags. PNG exports
store one lossless mask per object; the manifest maps object IDs to classes.
COCO RLE retains holes and disconnected object regions. YOLO segmentation rejects
objects it cannot represent faithfully; use COCO or PNG for those annotations.

Groups stay together, and existing split assignments stay frozen on later
exports. Group sizes can prevent exact percentages; small datasets can have
empty splits. Test membership should be established deliberately before training.

## Large images and full-resolution runs

For images too large to annotate at full size, such as 200–400 MB scans, find
settings on a small copy and run them at full resolution:

1. **Find settings** in either place. Both save the same JSON format, with sizes
   in full-resolution pixels.
   - In the app, on a shrunken working copy: **Annotate → Label automatically →
     Save for full-resolution run** saves the threshold (brightness or
     greenness), region choices, and Flash fill with its hole size limit to the
     project's `settings/` folder.
   - In `notebooks/leaf_segmentation.ipynb`, on reduced previews of any image
     folder. It also compares saturation and CIELAB a* channels, adds blur,
     opening, closing, and a region of interest, and plots hole sizes for
     choosing the hole size limit.
     Install its kernel with `python -m pip install -e ".[notebook]"`, and clear
     its outputs before committing, because they contain images.
2. **Run them at full resolution:**

   ```bash
   regionlab segment path/to/project --settings path/to/settings.json
   regionlab segment path/to/images --settings settings.json --out path/to/results
   ```

   For a project, the run reads each full-size original and replays the
   rotations, flips, and crops made in the app. Results go to
   `<project>/fullres/<settings name>/` unless `--out` says otherwise. Excluded
   images are left out, and images marked as having no objects are skipped.
   For a folder, `--out` must be outside it. Each run writes:
   - `labels/` with a 16-bit label map per image (0 is background, holes
     included; n is object n);
   - `objects.csv` with each object's area, holes, and box in full-resolution
     pixels (`--px-per-cm` adds cm²);
   - `previews/` with reduced overlays for checking;
   - `manifest.json` with the settings, versions, and source checksums.

   Rerunning skips finished images and drops results for images deleted from
   the project. See `regionlab segment --help`.

The full-resolution run creates masks from the settings. It does not carry over
objects drawn or edited by hand in the app, and it writes nothing into the
project database. Dataset exports from the app include the prepared full-resolution images
and matching annotations. Masks drawn on reduced copies are enlarged by nearest
neighbor. Detail drawn at full resolution is preserved pixel for pixel. The
manifest records the import scale, exported dimensions, and Prepare transforms. The segmentation code is
`regionlab.segment` and the run is `regionlab.batch`. With settings the app
offers, both keep the same objects as **Label automatically**.

## Development

```bash
python -m pytest
```

The active app lives in `src/regionlab/`. Core tests are offline and need no
PyTorch. RegionLab originated from a copy of MATS; inherited source, tests, and
manuals are retained under `legacy/` for reference and are excluded from the
RegionLab package. Existing license and attribution are preserved.

This initial release includes manual masks, boxes represented as rectangular
masks, image crop/90-degree rotation/flip, threshold region picking, Flash fill,
and box-initialized GrabCut. Perspective correction, arbitrary straightening,
polygon vertex editing, foreground/background GrabCut refinement, model
assistance, semantic class-mask exports, and a richer thumbnail queue remain on
the [roadmap](docs/regionlab-plan.md).

MATS attribution: A.J. Ackerman, Tyr Wiesner-Hanks, and Edwin Reidel.
