"""Persistent project storage with immutable revisions and optimistic locking."""
from __future__ import annotations
import base64
import hashlib
import io
import json
import math
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path
import cv2
from PIL import Image, ImageOps
import numpy as np

# Originals can be scans of hundreds of megabytes. Pillow refuses images over about 179 megapixels to guard
# against decompression bombs; RegionLab raises that limit on purpose and enforces its own on import.
MAX_SOURCE_PIXELS = 2_000_000_000
Image.MAX_IMAGE_PIXELS = MAX_SOURCE_PIXELS
# Larger images get a shrunken working copy for annotation. The ceiling keeps the canvas's image under
# Streamlit's 200 MB message limit.
DEFAULT_MAX_MEGAPIXELS = 16
MAX_MEGAPIXELS_LIMIT = 48


def working_scale(width, height, max_megapixels):
    """Working-copy pixels per original pixel: 1 when the image fits, else the shrink that makes it fit."""
    limit = max_megapixels * 1_000_000
    return 1.0 if width * height <= limit else math.sqrt(limit / (width * height))


def working_size(width, height, scale):
    """(width, height) of the working copy of a width x height original. Import and full-resolution runs share it."""
    return max(1, round(width * scale)), max(1, round(height * scale))


def png(array):
    out = io.BytesIO()
    Image.fromarray(array).save(out, format="PNG")
    return out.getvalue()


def encode_mask(mask):
    return base64.b64encode(png((np.asarray(mask) > 0).astype('uint8') * 255)).decode()


def decode_mask(value):
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(value))).convert('L')) > 0


def find_projects(folder, depth=3):
    """Project folders in folder (or folder itself), up to depth levels down. Read-only."""
    found = []

    def walk(path, level):
        if (path / 'project.sqlite3').is_file():
            found.append(path)
            return
        if level < depth:
            try:
                children = sorted(c for c in path.iterdir() if c.is_dir() and not c.name.startswith('.'))
            except OSError:
                return
            for child in children:
                walk(child, level + 1)

    folder = Path(folder).expanduser()
    if folder.is_dir():
        walk(folder.resolve(), 0)
    return found


def summary(root):
    """Image and approval counts, read without opening the project for writing."""
    database = (Path(root) / 'project.sqlite3').resolve()
    with closing(sqlite3.connect(f'{database.as_uri()}?mode=ro', uri=True, timeout=5)) as db:
        counts = dict(db.execute("SELECT json_extract(state, '$.status'), count(*) FROM images GROUP BY 1"))
    return {'images': sum(counts.values()), 'approved': counts.get('approved', 0),
            'modified': database.stat().st_mtime}


class Project:
    def __init__(self, directory, create=False):
        self.root = Path(directory).expanduser().resolve()
        if not create and not (self.root / 'project.sqlite3').is_file():
            raise ValueError('No RegionLab project found. Create a project first.')
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ('originals', 'working', 'exports'):
            (self.root / name).mkdir(exist_ok=True)
        with self.connect() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS images (id TEXT PRIMARY KEY, name TEXT, hash TEXT UNIQUE,
                original TEXT, revision INTEGER DEFAULT 0, state TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS revisions (image_id TEXT, revision INTEGER, state TEXT,
                created TEXT DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(image_id, revision));
            ''')
            db.execute('INSERT OR IGNORE INTO settings VALUES (?, ?)', ('classes', json.dumps([
                {'id': 1, 'name': 'object', 'color': '#0D9488'}])))

    def connect(self):
        return sqlite3.connect(self.root / 'project.sqlite3', timeout=10)

    @staticmethod
    def _class_records(db):
        return json.loads(db.execute("SELECT value FROM settings WHERE key='classes'").fetchone()[0])

    def _active_classes(self, db):
        return [c for c in self._class_records(db) if not c.get('deleted')]

    def classes(self):
        with self.connect() as db:
            return self._active_classes(db)

    def add_class(self, name, color):
        name = name.strip()
        if not name:
            raise ValueError('Enter a class name.')
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            classes = self._class_records(db)
            if any(c['name'].casefold() == name.casefold() for c in classes if not c.get('deleted')):
                raise ValueError('That class already exists.')
            classes.append({'id': max(c['id'] for c in classes) + 1, 'name': name, 'color': color})
            db.execute("UPDATE settings SET value=? WHERE key='classes'", (json.dumps(classes),))

    def delete_class(self, class_id, *, expected=None):
        """Retire a class and return the number of images sent back to review.

        If supplied, expected maps the affected image IDs to their previewed revisions.
        """
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            records = self._class_records(db)
            active = {c['id']: c for c in records if not c.get('deleted')}
            if class_id not in active:
                raise ValueError('This class has already been deleted. Choose another class.')
            if len(active) == 1:
                raise ValueError('Keep at least one class in the project.')
            affected = db.execute("""
                SELECT id, revision, state FROM images
                WHERE EXISTS (
                    SELECT 1 FROM json_each(images.state, '$.objects') AS obj
                    WHERE json_extract(obj.value, '$.class_id') = ?
                )
            """, (class_id,)).fetchall()
            if expected is not None and expected != {image_id: revision for image_id, revision, _ in affected}:
                raise ValueError('The affected images changed. Check the updated counts before deleting the class.')
            for image_id, revision, saved_state in affected:
                state = json.loads(saved_state)
                state['objects'] = [obj for obj in state['objects'] if obj['class_id'] != class_id]
                state.update(status='in progress', negative=False)
                self._save_revision(db, image_id, state, revision)
            active[class_id]['deleted'] = True
            db.execute("UPDATE settings SET value=? WHERE key='classes'", (json.dumps(records),))
        return len(affected)

    def max_megapixels(self):
        """Images larger than this get a shrunken working copy on import."""
        with self.connect() as db:
            row = db.execute("SELECT value FROM settings WHERE key='max_megapixels'").fetchone()
        return json.loads(row[0]) if row else DEFAULT_MAX_MEGAPIXELS

    def set_max_megapixels(self, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= MAX_MEGAPIXELS_LIMIT:
            raise ValueError(f'The working-copy limit must be above 0 and at most {MAX_MEGAPIXELS_LIMIT} megapixels.')
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO settings VALUES (?, ?)', ('max_megapixels', json.dumps(value)))

    def import_image(self, name, content):
        """Copy an image into the project. Returns the new image's state, or False for an exact duplicate.

        The original is stored unchanged. The working copy is oriented by EXIF and, when the image is over
        max_megapixels(), shrunk; state records the original's oriented size and the scale (working px per
        original px) so full-resolution runs can map back.
        """
        digest = hashlib.sha256(content).hexdigest()
        with self.connect() as db:
            if db.execute('SELECT id FROM images WHERE hash=?', (digest,)).fetchone():
                return False  # checked before decoding, which takes seconds for large images
        try:
            with Image.open(io.BytesIO(content)) as source:
                if getattr(source, 'n_frames', 1) != 1:
                    raise ValueError('Multi-page images are not supported.')
                if source.mode not in ('RGB', 'RGBA', 'L', 'P'):
                    raise ValueError('Use an 8-bit RGB image; high-bit-depth images need explicit conversion.')
                if source.width * source.height > MAX_SOURCE_PIXELS:
                    raise ValueError(f'{source.width} × {source.height} is over the '
                                     f'{MAX_SOURCE_PIXELS // 1_000_000:,}-megapixel limit.')
                image = np.asarray(ImageOps.exif_transpose(source).convert('RGB'))
        except Image.DecompressionBombError as exc:
            raise ValueError(f'Image is over the {MAX_SOURCE_PIXELS // 1_000_000:,}-megapixel limit.') from exc
        source_height, source_width = image.shape[:2]
        scale = working_scale(source_width, source_height, self.max_megapixels())
        if scale < 1:
            image = cv2.resize(image, working_size(source_width, source_height, scale), interpolation=cv2.INTER_AREA)
        working = png(image)
        image_id = uuid.uuid4().hex
        original = f'originals/{digest}'
        image_path = f'working/{image_id}.png'
        with self.connect() as db:
            if db.execute('SELECT id FROM images WHERE hash=?', (digest,)).fetchone():
                return False
            (self.root / original).write_bytes(content)
            (self.root / image_path).write_bytes(working)
            state = {'image': image_path, 'width': image.shape[1], 'height': image.shape[0],
                     'objects': [], 'status': 'unstarted', 'negative': False,
                     'group': image_id, 'transforms': [],
                     'source_width': source_width, 'source_height': source_height, 'scale': scale}
            db.execute('INSERT INTO images VALUES (?, ?, ?, ?, ?, ?)',
                       (image_id, Path(name).name, digest, original, 0, json.dumps(state)))
            db.execute('INSERT INTO revisions(image_id, revision, state) VALUES (?, ?, ?)',
                       (image_id, 0, json.dumps(state)))
        return state

    def released_ids(self):
        """IDs of images that have been in a dataset release. Their split assignments stay frozen."""
        with self.connect() as db:
            row = db.execute("SELECT value FROM settings WHERE key='image_splits'").fetchone()
        return set(json.loads(row[0])) if row else set()

    def delete_images(self, expected):
        """Remove images from the project entirely. Returns the project files that could not be removed.

        expected maps each image ID to the revision the caller last saw. Nothing is deleted when any image is
        missing, changed in another session, or has been in a dataset release: re-importing a released image
        would give it a new ID and could move it to another split, so exclude those instead. The rows, every
        saved revision, the project's copy of the original, and every working copy are removed. Files outside
        the project, including the folders images were imported from, are never touched.
        """
        if not expected:
            return []
        files = set()
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT value FROM settings WHERE key='image_splits'").fetchone()
            released = set(json.loads(row[0])) if row else set()
            for image_id, revision in expected.items():
                found = db.execute('SELECT name, revision, original FROM images WHERE id=?', (image_id,)).fetchone()
                if found is None or found[1] != revision:
                    raise ValueError('An image changed or was deleted in another session. Reload the page and try '
                                     'again.')
                if image_id in released:
                    raise ValueError(f'{found[0]} was in a dataset release. Exclude it from the dataset instead, '
                                     'so later releases keep the same splits.')
                files.add(found[2])
                files.update(path for (path,) in db.execute(
                    "SELECT DISTINCT json_extract(state, '$.image') FROM revisions WHERE image_id=?", (image_id,)))
            db.executemany('DELETE FROM revisions WHERE image_id=?', [(i,) for i in expected])
            db.executemany('DELETE FROM images WHERE id=?', [(i,) for i in expected])
        # Files go after the rows, so the project never lists an image whose files are missing.
        owned = (self.root / 'originals', self.root / 'working')
        missed = []
        for relative in sorted(f for f in files if f):
            path = (self.root / relative).resolve()
            if path.parent not in owned:
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError:
                missed.append(relative)
        return missed

    def annotation_snapshot(self):
        """Read the image states and their active class definitions at the same revision."""
        with self.connect() as db:
            db.execute('BEGIN')
            return self._images(db), self._active_classes(db)

    def images(self):
        with self.connect() as db:
            return self._images(db)

    @staticmethod
    def _images(db):
        rows = db.execute('SELECT id,name,hash,original,revision,state FROM images ORDER BY rowid').fetchall()
        return [dict(id=r[0], name=r[1], hash=r[2], original=r[3], revision=r[4], state=json.loads(r[5]))
                for r in rows]

    def save(self, image_id, state, expected):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            self.validate(state, classes=self._active_classes(db))
            self._save_revision(db, image_id, state, expected)
        return expected + 1

    @staticmethod
    def _save_revision(db, image_id, state, expected):
        saved_state = json.dumps(state)
        result = db.execute('UPDATE images SET state=?,revision=revision+1 WHERE id=? AND revision=?',
                            (saved_state, image_id, expected))
        if result.rowcount != 1:
            raise ValueError('This image changed in another session. Reload the project before editing.')
        db.execute('INSERT INTO revisions(image_id,revision,state) VALUES (?,?,?)',
                   (image_id, expected + 1, saved_state))

    def validate(self, state, *, classes=None):
        if state['status'] not in ('unstarted', 'in progress', 'needs work', 'approved', 'excluded'):
            raise ValueError('Unknown review status.')
        if state['negative'] and state['objects']:
            raise ValueError('A negative image cannot contain labeled objects.')
        if state['status'] == 'approved' and not state['objects'] and not state['negative']:
            raise ValueError('Mark an empty image as a reviewed negative before approving it.')
        ids = set()
        class_ids = {c['id'] for c in (self.classes() if classes is None else classes)}
        for obj in state['objects']:
            if obj['class_id'] not in class_ids:
                raise ValueError('This edit refers to a deleted or unknown class ID.')
            if obj['id'] in ids:
                raise ValueError('Duplicate object ID.')
            ids.add(obj['id'])
            mask = decode_mask(obj['mask'])
            if mask.shape != (state['height'], state['width']) or not mask.any():
                raise ValueError('Object mask is empty or has incorrect dimensions.')

    def array(self, state):
        return np.asarray(Image.open(self.root / state['image']).convert('RGB')).copy()

    def write_working(self, array):
        relative = f'working/{uuid.uuid4().hex}.png'
        (self.root / relative).write_bytes(png(array))
        return relative
