# RegionLab — instructions for coding agents

RegionLab is an internal image annotation and dataset preparation app derived
from a copied MATS repository. Read README.md for the current supported workflow
and docs/regionlab-plan.md for the broader roadmap. Do not claim planned tools
are already implemented.

- Active package: src/regionlab; launcher: regionlab app.
- Legacy MATS source/manuals/tests are reference material under legacy/ and are
  excluded from packaging and default test collection.
- Annotation correctness outranks convenience: image and label transforms must
  match, object IDs must survive edits, and holes/disconnected regions must be
  preserved in the authoritative masks. Flash fill (hole filling) happens only
  on explicit request and stays off by default.
- Originals are immutable. Write working images and labels only in the selected
  project folder. Never modify source image directories.
- Working copies of large images are shrunk on import; state records scale,
  source_width, and source_height. New Prepare image steps must go through
  vision.apply_transform and stay replayable by batch.replay on the full-size
  original.
- Persist completed operations to SQLite; session state is not durable storage.
  Keep optimistic concurrency checks and immutable revisions.
- Explicitly distinguish reviewed negatives from unannotated images.
- Preserve source groups and frozen train/val/test assignments. Never silently
  apply a lossy label conversion or split duplicates across datasets.
- No model checkpoints or automatic model downloads in the basic installation.
- Core tests stay offline and torch-free. Run python -m pytest for changes.
- Use the developing-with-streamlit skill for Streamlit work. Native controls
  and theme configuration are preferred; drawing uses an inline v2 component.
- Use the plum (#7950A3), pale lilac (#F0EAF5), and teal (#0D9488) palette,
  with the deep plum sidebar (#2B1D3F). The theme lives only in
  src/regionlab/app/.streamlit/config.toml; tests enforce its contrast floors.
  Do not set STREAMLIT_THEME_* variables in the launcher.
- Keep option labels of keyed selection widgets fixed across reruns (no live
  counts); changing labels resets the browser's selection.
- Do not commit project databases, user images, releases, or model checkpoints.
- Commit notebooks in notebooks/ without outputs; outputs embed images. Their
  reusable code belongs in src/regionlab, with tests.
- Preserve inherited license and attribution.
