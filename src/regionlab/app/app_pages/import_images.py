"""Step 1: copy images into the project."""
from pathlib import Path
import streamlit as st
from regionlab import workflow
from regionlab.app import ui
from regionlab.project import MAX_MEGAPIXELS_LIMIT

SUFFIXES = ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp')
SHOWN_NAMES = 8

project, classes, items = ui.context()
ui.header('import')
ui.flash('import')
st.session_state.setdefault('import_round', 0)
st.session_state.setdefault('manage_round', 0)

st.metric('Images in this project', len(items))

source = st.segmented_control('Image source', ['Upload files', 'Copy from a folder'], default='Upload files',
                              key='import_source', required=True)
sources = []
if source == 'Upload files':
    uploads = st.file_uploader('Choose images', type=[s.lstrip('.') for s in SUFFIXES], accept_multiple_files=True,
                               key=f"uploads_{st.session_state['import_round']}",
                               help='JPEG, PNG, single-page TIFF, or BMP, up to 1 GB each. 8-bit RGB images '
                                    'work best. Uploads are held in memory until imported, so for many large '
                                    'files, Copy from a folder is lighter.')
    sources = [(u.name, u.getvalue) for u in uploads or []]
else:
    ui.folder_row('import_folder', 'Choose a folder of images to copy into this project')
    st.caption('Copies JPEG, PNG, TIFF, and BMP files from this folder, not its subfolders. '
               'The folder itself is never changed.')
    if (folder := st.session_state.get('import_folder')):
        source_dir = Path(folder)
        if source_dir.is_dir():
            files = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
            sources = [(p.name, p.read_bytes) for p in files]
            st.caption(f'{len(files)} image files found in this folder.')
        else:
            st.warning('That folder does not exist.', icon=':material/folder_off:')

limit = project.max_megapixels()
limit_key = f'max_megapixels_{project.root}'


def save_limit():
    project.set_max_megapixels(st.session_state[limit_key])


with st.expander('Large images', icon=':material/photo_size_select_large:'):
    st.number_input('Shrink images larger than (megapixels)', 1, MAX_MEGAPIXELS_LIMIT,
                    min(MAX_MEGAPIXELS_LIMIT, max(1, round(limit))), 1, key=limit_key, on_change=save_limit,
                    help='Applies to images imported from now on. Smaller working copies keep annotation fast.')
    st.caption(f'An image over {limit:g} megapixels gets a shrunken working copy for annotation. Its original '
               'stays at full size in the project, and `regionlab segment` works on the original at full '
               'resolution.')

result = st.session_state.pop('import_result', None)
if st.button('Import images', type='secondary' if result else 'primary', icon=':material/add_photo_alternate:',
             disabled=not sources):
    result = {'imported': 0, 'duplicates': 0, 'shrunk': 0, 'failed': []}
    progress = st.progress(0.0, text='Importing…')
    for n, (name, read) in enumerate(sources, 1):
        try:
            if (state := project.import_image(name, read())):
                result['imported'] += 1
                result['shrunk'] += state['scale'] < 1
            else:
                result['duplicates'] += 1
        except (ValueError, OSError) as exc:
            result['failed'].append(f'{name}: {exc}')
        progress.progress(n / len(sources), text=f'Importing {n} of {len(sources)}')
    st.session_state['import_result'] = result
    st.session_state['import_round'] += 1
    st.rerun()

if result:
    if result['imported']:
        st.success(f"Imported {result['imported']} {'image' if result['imported'] == 1 else 'images'}.",
                   icon=':material/check_circle:')
    if result.get('shrunk'):
        st.info(f"Shrank {result['shrunk']} large {'image' if result['shrunk'] == 1 else 'images'} to working copies "
                f'of up to {limit:g} megapixels for annotation. The originals stay full size.',
                icon=':material/photo_size_select_large:')
    if result['duplicates']:
        st.info(f"Skipped {result['duplicates']} {'file' if result['duplicates'] == 1 else 'files'} "
                'already in this project (exact duplicates).', icon=':material/content_copy:')
    if result['failed']:
        st.warning('These files could not be imported:\n\n' +
                   '\n'.join(f'- {ui.escape(line)}' for line in result['failed']), icon=':material/warning:')

st.caption('Imported images are copied into the project. EXIF rotation is applied to the working copy; '
           'the original file is kept unchanged.')

if items:
    with st.container(horizontal=True):
        if st.button('Start annotating', type='primary' if result or not sources else 'secondary',
                     icon=':material/draw:'):
            ui.go('annotate')
        if st.button('Set up classes', icon=':material/label:'):
            ui.go('classes')


def plural(count, word='image'):
    return f"{count} {word}{'' if count == 1 else 's'}"


@st.dialog('Delete images', icon=':material/delete:')
def confirm_delete(chosen, released):
    kept = [i for i in chosen if i['id'] in released]
    doomed = [i for i in chosen if i['id'] not in released]
    if doomed:
        names = [ui.escape(i['name']) for i in doomed]
        more = f'\n- and {len(names) - SHOWN_NAMES} more' if len(names) > SHOWN_NAMES else ''
        st.markdown(f'Delete {plural(len(doomed))} from this project?\n\n' +
                    '\n'.join(f'- {n}' for n in names[:SHOWN_NAMES]) + more)
        labeled = sum(bool(i['state']['objects']) for i in doomed)
        st.markdown('This removes each image, its labels, and its saved revisions from the project, with the '
                    "project's copies of the image. The files and folders you imported from are not touched. "
                    'This cannot be undone.' +
                    (f' **{plural(labeled)} {"has" if labeled == 1 else "have"} labels, which are deleted '
                     'too.**' if labeled else ''))
    if kept:
        st.warning(f'{plural(len(kept))} {"was" if len(kept) == 1 else "were"} in a dataset release and '
                   f'{"stays" if len(kept) == 1 else "stay"}: ' + ', '.join(ui.escape(i['name']) for i in kept) +
                   '. Exclude released images in Review instead, so later releases keep the same train, '
                   'validation, and test splits.', icon=':material/lock:')
    with st.container(horizontal=True):
        if doomed and st.button(f'Delete {plural(len(doomed))}', type='primary', icon=':material/delete:'):
            try:
                missed = project.delete_images({i['id']: i['revision'] for i in doomed})
            except ValueError as exc:
                st.error(str(exc), icon=':material/error:')
                return
            ui.flash('import', f'Deleted {plural(len(doomed))}.')
            if missed:
                st.session_state['import_missed'] = missed
            st.session_state['manage_round'] += 1
            st.rerun()
        if st.button('Cancel' if doomed else 'Close'):
            st.rerun()


if (missed := st.session_state.pop('import_missed', None)):
    st.warning('These project files could not be removed. Delete them by hand after closing the app:\n\n' +
               '\n'.join(f'- {ui.escape(m)}' for m in missed), icon=':material/warning:')

manage = st.expander('Manage images', icon=':material/photo_library:', key='manage_images', on_change='rerun')
if manage.open:
    with manage:
        if not items:
            st.caption('No images yet.')
        else:
            released = project.released_ids()
            table = st.dataframe(
                {'Image': [i['name'] for i in items],
                 'Status': [workflow.status_of(i['state'])['label'] for i in items],
                 'Objects': [len(i['state']['objects']) for i in items],
                 'Working copy': [f"{i['state']['width']} × {i['state']['height']}" for i in items],
                 'Original': [f"{i['state'].get('source_width', i['state']['width'])} × "
                              f"{i['state'].get('source_height', i['state']['height'])}" for i in items],
                 'In a release': [i['id'] in released for i in items]},
                hide_index=True, on_select='rerun', selection_mode='multi-row',
                key=f"manage_table_{st.session_state['manage_round']}",
                column_config={
                    'Objects': st.column_config.NumberColumn(help='Labeled objects'),
                    'In a release': st.column_config.CheckboxColumn(
                        help='Images in a dataset release cannot be deleted. Exclude them in Review instead.')})
            chosen = [items[r] for r in table.selection.rows if r < len(items)]
            with st.container(horizontal=True, vertical_alignment='center'):
                if st.button(f'Delete {plural(len(chosen))}' if chosen else 'Delete', icon=':material/delete:',
                             disabled=not chosen, key='manage_delete'):
                    confirm_delete(chosen, released)
                st.caption('Select images with the boxes at the left of the table; the box in the header selects '
                           'every image. Click a column name to sort.')
