"""Start: open one of your projects, or create a new one, before any workflow step."""
import sqlite3
from datetime import datetime
from pathlib import Path
import streamlit as st
from regionlab import workflow
from regionlab.app import folder_picker, ui
from regionlab.project import Project, find_projects, summary


@st.cache_data(ttl=10, max_entries=8, show_spinner=False)
def listing(folder):
    """(path, summary or None) for each project in folder, most recently edited first."""
    rows = []
    for root in find_projects(folder):
        try:
            rows.append((str(root), summary(root)))
        except (sqlite3.Error, OSError):
            rows.append((str(root), None))
    return sorted(rows, key=lambda row: row[1]['modified'] if row[1] else 0, reverse=True)


def open_project(path):
    st.session_state['project_path'] = str(path)


def open_elsewhere():
    """Callback: pick a project folder in Finder. A folder of projects becomes the listed folder."""
    try:
        selected = folder_picker.choose_folder('Choose a RegionLab project folder', st.session_state['projects_folder'])
    except folder_picker.FolderPickerError as exc:
        st.session_state['projects_folder_error'] = f'{exc}. Type the folder path instead.'
        return
    if not selected:
        return
    folder = Path(selected).expanduser().resolve()
    if (folder / 'project.sqlite3').is_file():
        open_project(folder)
    elif find_projects(folder):
        st.session_state['projects_folder'] = str(folder)
    else:
        st.session_state['start_error'] = (f'No RegionLab project in {ui.short_path(folder)}. Choose the project '
                                           'folder itself, or create a new project.')


st.session_state.setdefault('projects_folder', str(Path.cwd() / 'projects'))
library = Path(st.session_state['projects_folder'])

with st.container(horizontal=True, vertical_alignment='center', gap='small'):
    st.image(ui.ASSETS / 'regionlab_mark.svg', width=44)
    st.title('RegionLab', anchor=False)
st.markdown('Prepare images, label objects and regions, and export reviewed training datasets. '
            'Everything stays on this computer.')

if (error := st.session_state.pop('start_error', None)):
    st.error(error, icon=':material/error:')

st.subheader('How it works', anchor=False)
with st.container(horizontal=True, gap='small'):
    for step in workflow.STEPS:
        with st.container(border=True, width='stretch'):
            st.markdown(f"{step['icon']} **{step['number']}. {step['title']}**")
            st.caption(step['description'].split('. ')[0].rstrip('.') + '.')

st.space('small')
yours, create = st.columns([3, 2], gap='medium')
with yours.container(border=True):
    st.subheader(':material/folder_open: Your projects', anchor=False)
    ui.folder_row('projects_folder', 'Choose the folder that holds your RegionLab projects', button='Change folder')
    found = listing(str(library))
    if not found:
        st.info('No projects in this folder yet. Create one, or open a project stored somewhere else.',
                icon=':material/info:')
    with st.container(height=400 if len(found) > 5 else 'content', gap='small'):
        for root, info in found:
            path = Path(root)
            name = path.relative_to(library.resolve()) if path.is_relative_to(library.resolve()) else path.name
            if info:
                when = datetime.fromtimestamp(info['modified'])
                edited = f'{when:%b} {when.day}, {when:%Y %H:%M}'
                detail = (f"{info['images']} {'image' if info['images'] == 1 else 'images'} · "
                          f"{info['approved']} approved · edited {edited}")
            else:
                detail = 'Could not read this project.'
            with st.container(border=True, horizontal=True, vertical_alignment='center'):
                st.markdown(f'**{ui.escape(name)}**  \n:gray[{ui.escape(detail)}]', width='stretch')
                st.button('Open', key=f'open_{root}', icon=':material/arrow_forward:', disabled=info is None,
                          on_click=open_project, args=(root,))
    st.button('Open a project from another folder', icon=':material/drive_folder_upload:', on_click=open_elsewhere)

with create.container(border=True):
    st.subheader(':material/create_new_folder: Create a new project', anchor=False)
    name = st.text_input('Project name', placeholder='leaf-lesions-2026')
    target = library / name.strip() if name.strip() else None
    st.caption(f'Saved in {ui.escape(ui.short_path(library))}. To save somewhere else, change the folder under '
               'Your projects.')
    if st.button('Create project', type='primary', icon=':material/add:'):
        try:
            if target is None:
                raise ValueError('Enter a project name.')
            if Path(name.strip()).name != name.strip():
                raise ValueError('Use a project name without slashes.')
            if (target / 'project.sqlite3').is_file():
                raise ValueError('That project already exists. Open it from Your projects instead.')
            if target.exists() and any(target.iterdir()):
                raise ValueError('That folder already exists and is not empty. Choose a new project name.')
            open_project(Project(target, create=True).root)
            listing.clear()
            st.rerun()
        except (ValueError, OSError) as exc:
            st.error(str(exc), icon=':material/error:')
    st.caption('Opening a project restores all saved labels and review decisions.')
