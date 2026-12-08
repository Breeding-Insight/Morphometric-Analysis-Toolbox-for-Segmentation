"""Step 5: package approved images and labels as a versioned dataset release."""
from datetime import datetime
import streamlit as st
from regionlab import workflow
from regionlab.app import ui
from regionlab.export import export_dataset

FORMATS = {
    'PNG masks': 'One lossless mask image per object, plus a manifest that maps objects to classes. '
                 'Keeps holes and disconnected parts.',
    'COCO segmentation': 'COCO JSON per split with RLE masks and boxes. Keeps holes and disconnected parts.',
    'YOLO detection': 'One bounding box per object, in YOLO text files.',
    'YOLO segmentation': 'One polygon outline per object. Objects with holes or several separate parts are '
                         'rejected; use COCO or PNG masks for those.',
}

project, classes, items = ui.context()
summary = workflow.summarize(items)
ui.header('export')

with st.container(horizontal=True):
    st.metric('Approved images', summary['approved'], border=True)
    st.metric('Empty images among them', summary['negatives'], border=True,
              help='Approved images with no objects. They are exported as negative examples.')
    st.metric('Not yet approved', summary['total'] - summary['approved'] - summary['excluded'], border=True,
              help='Not started, to review, or needs fixes. These are left out of the release.')
    st.metric('Excluded', summary['excluded'], border=True)

if not summary['approved']:
    st.info('Approve at least one image in Review before creating a dataset release.', icon=':material/info:')
    if st.button('Go to Review', type='primary', icon=':material/fact_check:'):
        ui.go('review')

with st.container(border=True):
    st.markdown('**New release**')
    format_name = st.segmented_control('Format', list(FORMATS), default='COCO segmentation', key='export_format',
                                       required=True)
    st.caption(FORMATS[format_name])
    st.caption('Exports use full resolution after Prepare image steps. Labels originally drawn on a reduced '
               'copy are enlarged with nearest-neighbor sampling.')
    st.markdown('Split')
    cols = st.columns(3)
    percentages = tuple(int(col.number_input(label, 0, 100, value, key=f'percent_{label}'))
                        for col, label, value in zip(cols, ['Train %', 'Validation %', 'Test %'], [70, 20, 10]))
    total = sum(percentages)
    if total != 100:
        st.error(f'The split adds up to {total}%. Adjust it to total 100%.', icon=':material/error:')
    st.caption('Photos that share a group always land in the same split, so small collections may not match '
               'these percentages exactly. Images released before keep their split in later releases.')
    with st.expander('Advanced', icon=':material/tune:'):
        seed = st.number_input('Split seed', value=42, min_value=0,
                               help='Fixes the random split so the same images reproduce the same release.')
    if st.button('Create dataset release', type='primary', icon=':material/deployed_code:',
                 disabled=not summary['approved'] or total != 100):
        try:
            with st.spinner('Packaging the release…'):
                path, manifest = export_dataset(project, format_name, percentages, int(seed))
            st.success(f'Saved release {path.name}. It is listed below.', icon=':material/check_circle:')
            with st.container(horizontal=True):
                for split, count in manifest['counts'].items():
                    st.metric(f'{split.capitalize()} images', count, border=True)
        except (ValueError, OSError) as exc:
            st.error(str(exc), icon=':material/error:')

st.subheader('Releases', anchor=False)
releases = ui.releases(project)
if not releases:
    st.caption('No releases yet. Each release is saved in the project’s exports folder.')
for path in releases:
    with st.container(border=True, horizontal=True, vertical_alignment='center'):
        stat = path.stat()
        st.markdown(f'**{ui.escape(path.name)}**  \n'
                    f':gray[{datetime.fromtimestamp(stat.st_mtime):%Y-%m-%d %H:%M} · {stat.st_size / 1e6:.1f} MB]')
        st.space('stretch')
        st.download_button('Download', path.read_bytes(), file_name=path.name, mime='application/zip',
                           key=path.name, icon=':material/download:')
