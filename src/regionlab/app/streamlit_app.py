"""RegionLab entry point: loads the project, renders the sidebar, and routes pages."""
import streamlit as st
from regionlab import __version__, workflow
from regionlab.app import ui

st.set_page_config(page_title='RegionLab', page_icon=':material/polyline:', layout='wide')
for key, value in {'history': {}, 'redo': {}, 'processed': None}.items():
    st.session_state.setdefault(key, value)


def close_project():
    for key in ('project_path', '_context'):
        st.session_state.pop(key, None)


project = None
if 'project_path' in st.session_state:
    try:
        project = ui.project()
    except (ValueError, OSError) as exc:
        close_project()
        st.session_state['start_error'] = f'The project could not be reopened. {exc}'

if project is None:
    page = st.navigation([st.Page('app_pages/start.py', title='Open a project', icon=':material/folder_open:')],
                         position='hidden')
else:
    items, classes = project.annotation_snapshot()
    st.session_state['_context'] = {'project': project, 'classes': classes, 'items': items}
    summary = workflow.summarize(items)
    st.logo(ui.ASSETS / 'regionlab_logo.svg', icon_image=ui.ASSETS / 'regionlab_mark.svg', size='large')
    page = st.navigation({
        '': [st.Page('app_pages/overview.py', title='Overview', icon=':material/dashboard:', default=True)],
        'Workflow': [st.Page(s['page'], title=f"{s['number']}. {s['title']}", icon=s['icon'])
                     for s in workflow.STEPS],
    })
    with st.sidebar:
        with st.container(border=True):
            st.markdown(f'**{ui.escape(project.root.name)}**')
            st.caption(ui.escape(ui.short_path(project.root.parent)))
            total = summary['total']
            st.progress(summary['approved'] / total if total else 0.0,
                        text=f"{summary['approved']} of {total} images approved")
            st.button('Switch project', icon=':material/swap_horiz:', on_click=close_project, width='stretch')
        st.caption(f'RegionLab {__version__} · runs locally')

page.run()
