"""Step 2: name the kinds of regions to label."""
import streamlit as st
from regionlab import workflow
from regionlab.app import ui

project, classes, items = ui.context()
ui.header('classes')

st.dataframe([{'Color': ui.swatch(c['color']), 'Class': c['name'], 'ID': c['id']} for c in classes],
             hide_index=True, width='content',
             column_config={'Color': st.column_config.ImageColumn('Color', width='small'),
                            'Class': st.column_config.TextColumn('Class', width='medium'),
                            'ID': st.column_config.NumberColumn('ID', width='small',
                                help='Stable ID stored with saved labels and dataset releases.')})
st.caption('Class IDs never change, so saved labels and earlier releases stay consistent.')

with st.form('new_class', clear_on_submit=True):
    st.markdown('**Add a class**')
    name = st.text_input('Class name', placeholder='lesion')
    color = st.color_picker('Overlay color', workflow.next_class_color(classes),
                            help='How this class is drawn over images. Pick a color that stands out from your photos.')
    if st.form_submit_button('Add class', type='primary', icon=':material/add:'):
        try:
            project.add_class(name, color)
            ui.flash('classes', f'Added class {name.strip()}.')
            st.rerun()
        except ValueError as exc:
            st.error(str(exc), icon=':material/error:')
def delete_class(class_id, name, expected):
    try:
        sent = project.delete_class(class_id, expected=expected)
    except ValueError as exc:
        st.error(str(exc), icon=':material/error:')
        return
    message = f'Deleted class {name}.'
    if sent:
        message += f' Sent {sent} {"image" if sent == 1 else "images"} back to review.'
    ui.flash('classes', message)


with st.expander('Delete a class'):
    if len(classes) == 1:
        st.caption('Add another class first. Each project needs at least one class.')
    else:
        names = {c['id']: c['name'] for c in classes}
        target = st.selectbox('Class to delete', list(names), index=None, format_func=names.get)
        if target is not None:
            affected = {}
            object_count = 0
            for item in items:
                count = sum(obj['class_id'] == target for obj in item['state']['objects'])
                if count:
                    affected[item['id']] = item['revision']
                    object_count += count
            if affected:
                st.warning(f'Objects to remove: {object_count}. Images to send back to review: {len(affected)}.')
            st.button(f'Delete class “{ui.escape(names[target])}”', key=f'delete_{project.root}_{target}',
                      icon=':material/delete:', on_click=delete_class, args=(target, names[target], affected))
ui.flash('classes')

if items:
    if st.button('Continue to annotate', icon=':material/arrow_forward:'):
        ui.go('annotate')
else:
    if st.button('Import images', icon=':material/add_photo_alternate:'):
        ui.go('import')
