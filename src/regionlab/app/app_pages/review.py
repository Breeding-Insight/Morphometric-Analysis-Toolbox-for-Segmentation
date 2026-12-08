"""Step 4: check each labeled image and approve it, send it back, or exclude it."""
import streamlit as st
from regionlab import segment, workflow
from regionlab.app import ui
from regionlab.project import decode_mask
from regionlab.vision import composite

FILTERS = {'To review': workflow.TO_REVIEW, 'Needs fixes': ('needs work',), 'Approved': ('approved',),
           'Excluded': ('excluded',), 'Not started': ('unstarted',), 'All': None}
DONE = {'approve': 'Approved', 'approve_empty': 'Approved as an empty image', 'needs_fixes': 'Sent back for fixes',
        'exclude': 'Excluded from exports'}

project, classes, items = ui.context()
colors = {c['id']: c['color'] for c in classes}
class_names = {c['id']: c['name'] for c in classes}
ui.header('review')
ui.flash('review')

if not items:
    ui.empty_state('This project has no images yet. Import and label images before reviewing them.', 'import',
                   'Import images')

by_id = {i['id']: i for i in items}
counts = {name: sum(workflow.in_queue(i['state'], s) for i in items) for name, s in FILTERS.items()}
if st.session_state.get('review_filter') not in FILTERS:
    st.session_state['review_filter'] = 'To review' if counts['To review'] else 'All'
handoff = st.session_state.get('review_image')
if handoff in by_id and not workflow.in_queue(by_id[handoff]['state'], FILTERS[st.session_state['review_filter']]):
    st.session_state['review_filter'] = 'All'


def pick_from_table():
    rows = st.session_state['review_table'].selection.rows
    if rows:
        st.session_state['review_image'] = items[rows[0]]['id']
        if not workflow.in_queue(items[rows[0]]['state'], FILTERS[st.session_state['review_filter']]):
            st.session_state['review_filter'] = 'All'


# Option labels stay fixed: changing them between reruns resets the frontend selection.
with st.container(horizontal=True, vertical_alignment='bottom'):
    current_filter = st.segmented_control('Show', list(FILTERS), key='review_filter', required=True)
    with st.container(horizontal=True, gap='small', vertical_alignment='center', width='content'):
        for status in ('in progress', 'needs work', 'approved', 'excluded', 'unstarted'):
            label = workflow.STATUS[status]
            st.badge(f"{label['label']} {sum(i['state']['status'] == status for i in items)}",
                     color=label['color'])
visible = [i['id'] for i in items if workflow.in_queue(i['state'], FILTERS[current_filter])]

if not visible:
    if current_filter == 'To review':
        st.success('Nothing is waiting for review. Images appear here after they get labels in Annotate, '
                   'or after they are marked as having no objects.', icon=':material/task_alt:')
        if st.button('Go to Annotate', type='primary', icon=':material/draw:'):
            ui.go('annotate')
    else:
        st.info('No images have this status.', icon=':material/filter_alt_off:')
else:
    if st.session_state.get('review_image') not in visible:
        st.session_state['review_image'] = visible[0]
    image_id = st.session_state['review_image']
    item = by_id[image_id]
    state = item['state']
    position = visible.index(image_id)

    def go_to(offset):
        st.session_state['review_image'] = visible[position + offset]

    view, panel = st.columns([3, 1.3], gap='medium')
    with view:
        with st.container(horizontal=True, vertical_alignment='center'):
            st.button('Previous', icon=':material/arrow_back:', disabled=position == 0,
                      on_click=go_to, args=(-1,), key='review_previous')
            st.markdown(f'Image {position + 1} of {len(visible)}')
            st.button('Next', icon=':material/arrow_forward:', icon_position='right',
                      disabled=position == len(visible) - 1, on_click=go_to, args=(1,), key='review_next')
            st.space('stretch')
            show_labels = st.toggle('Show labels', True, key='review_labels')
            outlines = st.toggle('Outlines', True, key='review_outlines', disabled=not show_labels,
                                 help='Draw each object boundary, including holes, to check edges.')
        opacity = 0.35
        if show_labels:
            opacity = st.slider('Fill opacity', 0.0, 1.0, 0.35, key='review_opacity', width=260)
        image = project.array(state)
        native_overview = 'import_scale' in state
        if native_overview:
            image = segment.shrink(image)[0]
        shown = (composite(image, state['objects'], colors, opacity, outlines, preview=native_overview)
                 if show_labels else image)
        height = 560
        st.image(shown, width=max(240, min(1100, round(height * state['width'] / state['height']))))

    with panel:
        with st.container(border=True):
            st.markdown(f"**{ui.escape(item['name'])}**")
            ui.status_badge(state)
            st.caption(workflow.status_of(state)['description'])
            if state.get('scale', 1.0) < 1:
                st.caption(f":material/photo_size_select_large: Working copy at {state['scale']:.0%} of the "
                           f"{state['source_width']} × {state['source_height']} original. Pixel counts are for "
                           'the working copy.')
            if state['objects']:
                st.dataframe([{'Color': ui.swatch(colors[o['class_id']]), 'Class': class_names[o['class_id']],
                               'Pixels': int(decode_mask(o['mask']).sum())} for o in state['objects']],
                             hide_index=True,
                             column_config={'Color': st.column_config.ImageColumn('Color', width='small'),
                                            'Pixels': st.column_config.NumberColumn('Pixels', format='localized')})
            elif state['negative']:
                st.info('Marked as having no objects. Approving it adds a negative example to exports.',
                        icon=':material/hide_image:')
            else:
                st.warning('No labels yet. Approve it only if there is truly nothing to label.',
                           icon=':material/hide_image:')

            # A new image is its own group, stored under its image ID; show that as blank.
            group = st.text_input('Specimen or source group', '' if state['group'] == image_id else state['group'],
                                  key=f"group_{image_id}_{item['revision']}", placeholder='This image only',
                                  help='Photos of the same specimen share a group so they stay in the same '
                                       'train, validation, or test split. Leave blank to keep this image on its own.')
            if ui.releases(project):
                st.caption(':material/warning: A dataset release exists. Changing the group of a released image '
                           'can block later exports.')

            def decide(decision):
                try:
                    changed = workflow.review_decision(state, decision, group, image_id)
                    project.save(image_id, changed, item['revision'])
                except ValueError as exc:
                    st.error(str(exc), icon=':material/error:')
                    return
                ui.flash('review', f"{DONE[decision]}: {item['name']}")
                remaining = [v for v in visible if v != image_id]
                st.session_state['review_image'] = (visible[position + 1] if position + 1 < len(visible)
                                                    else (remaining[-1] if remaining else None))
                st.rerun()

            if state['objects']:
                if st.button('Approve', type='primary', icon=':material/check:', width='stretch'):
                    decide('approve')
            elif st.button('Approve as empty image', type='primary', icon=':material/check:', width='stretch'):
                decide('approve_empty')
            if st.button('Needs fixes', icon=':material/build:', width='stretch'):
                decide('needs_fixes')
            if st.button('Exclude from dataset', icon=':material/block:', width='stretch'):
                decide('exclude')
            if st.button('Edit in Annotate', type='tertiary', icon=':material/draw:', width='stretch'):
                st.session_state['next_image'] = image_id
                ui.go('annotate')
        st.caption('Approved images go into dataset exports. Images that need fixes return to Annotate.')

with st.expander('All images', icon=':material/table_rows:'):
    st.caption('Select a row to review that image.')
    st.dataframe([{'Image': i['name'], 'Status': workflow.status_of(i['state'])['label'],
                   'Objects': len(i['state']['objects']), 'No objects': i['state']['negative'],
                   'Group': i['state']['group']} for i in items],
                 hide_index=True, key='review_table', on_select=pick_from_table, selection_mode='single-row',
                 column_config={'No objects': st.column_config.CheckboxColumn(
                     'No objects', help='Marked as having nothing to label.')})
