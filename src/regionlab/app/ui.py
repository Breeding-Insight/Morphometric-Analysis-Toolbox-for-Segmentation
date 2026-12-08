"""Shared Streamlit helpers for RegionLab pages."""
from base64 import b64encode
from pathlib import Path
import streamlit as st
from regionlab import assist, workflow
from regionlab.app import folder_picker
from regionlab.project import Project

ASSETS = Path(__file__).parent / 'assets'


@st.cache_resource(max_entries=1, show_spinner='Loading SAM 3 model…')
def sam3_predictor(checkpoint):
    """Load SAM 3 weights once per resolved checkpoint path; grid sizes reconfigure in-memory."""
    return assist.Sam3Predictor(checkpoint)


def project():
    return Project(st.session_state['project_path'])


def context():
    """(project, classes, items) loaded once per run by streamlit_app.py."""
    ctx = st.session_state['_context']
    return ctx['project'], ctx['classes'], ctx['items']


def short_path(path):
    """Path with the home folder shown as ~, for compact captions."""
    path, home = Path(path), Path.home()
    return '~/' + str(path.relative_to(home)) if path.is_relative_to(home) else str(path)


def escape(text):
    """Show user-supplied names and paths literally inside Markdown."""
    return ''.join('\\' + c if c in '\\`*_{}[]<>()#+-.!|~$' else c for c in str(text))


def releases(project):
    return sorted((project.root / 'exports').glob('*.zip'), reverse=True)


def go(key):
    st.switch_page(workflow.STEP[key]['page'])


def header(key, describe=True):
    step = workflow.STEP[key]
    st.caption(f"Step {step['number']} of {len(workflow.STEPS)}")
    st.title(step['title'], anchor=False)
    if describe:
        st.markdown(step['description'])


def status_badge(state):
    status = workflow.status_of(state)
    st.badge(status['label'], icon=status['icon'], color=status['color'], help=status['description'])


def empty_state(message, key, label=None):
    """Explain why a page is empty, offer the step that fixes it, and stop."""
    st.info(message, icon=':material/info:')
    if st.button(label or f"Go to {workflow.STEP[key]['title']}", type='primary',
                 icon=':material/arrow_forward:', key=f'empty_go_{key}'):
        go(key)
    st.stop()


def swatch(color):
    """Data-URL color chip for st.column_config.ImageColumn."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20">'
           f'<rect x="1" y="1" width="38" height="18" rx="5" fill="{color}" stroke="#1E1530" stroke-opacity=".35"/></svg>')
    return 'data:image/svg+xml;base64,' + b64encode(svg.encode()).decode()


def flash(key, message=None, icon=':material/check_circle:'):
    """Queue a toast across st.rerun(), or show a queued one when message is None."""
    if message is not None:
        st.session_state[f'flash_{key}'] = message
    elif (queued := st.session_state.pop(f'flash_{key}', None)):
        st.toast(queued, icon=icon)


def choose_folder(key, title):
    """Callback: pick a folder in Finder (or the system picker) and store it in st.session_state[key]."""
    try:
        selected = folder_picker.choose_folder(title, st.session_state.get(key) or Path.home())
    except folder_picker.FolderPickerError as exc:
        st.session_state[f'{key}_error'] = f'{exc}. Type the folder path instead.'
        return
    st.session_state.pop(f'{key}_error', None)
    if selected:
        st.session_state[key] = str(Path(selected).expanduser().resolve())


def _typed_folder(key):
    if (text := st.session_state[f'{key}_typed'].strip()):
        st.session_state[key] = str(Path(text).expanduser())


def folder_row(key, title, button='Choose folder', empty='No folder chosen yet.'):
    """The folder in st.session_state[key] and a button that opens Finder to choose it.

    A text box for typing the path appears only when no folder picker can open, such as on a remote server.
    """
    value = st.session_state.get(key)
    with st.container(horizontal=True, vertical_alignment='center', gap='small'):
        st.markdown(f':material/folder: **{escape(short_path(value))}**' if value else empty)
        st.button(button, icon=':material/folder_open:', key=f'{key}_choose', on_click=choose_folder,
                  args=(key, title))
    if (error := st.session_state.get(f'{key}_error')):
        st.warning(error, icon=':material/folder_off:')
        st.text_input('Folder path', key=f'{key}_typed', on_change=_typed_folder, args=(key,),
                      placeholder='/path/to/folder')
