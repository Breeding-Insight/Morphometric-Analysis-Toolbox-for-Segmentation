"""Overview: where the project stands and what to do next."""
import streamlit as st
from regionlab import workflow
from regionlab.app import ui

project, classes, items = ui.context()
summary = workflow.summarize(items, len(ui.releases(project)), classes)
upcoming = workflow.next_step(summary)

st.caption('Project overview')
st.title(project.root.name, anchor=False)
st.caption(ui.escape(project.root))

total = summary['total']
st.progress(summary['approved'] / total if total else 0.0,
            text=f"{summary['approved']} of {total} images approved for export")

if upcoming:
    step = workflow.STEP[upcoming]
    if st.button(f"Continue: {step['title']}", type='primary', icon=':material/arrow_forward:', key='continue'):
        ui.go(upcoming)
else:
    st.success('Every image is reviewed and a dataset release exists. '
               'Create a new release after you approve more images.', icon=':material/task_alt:')

counts = summary['counts']
badges = {
    'import': [(f'{total} images', 'blue')],
    'classes': [(f"{summary['classes']} {'class' if summary['classes'] == 1 else 'classes'}", 'blue'),
                ('Optional', 'gray')],
    'annotate': [(f"{summary['to_label']} to label", 'orange' if summary['to_label'] else 'gray')],
    'review': [(f"{summary['to_review']} to review", 'violet' if summary['to_review'] else 'gray'),
               (f"{summary['approved']} approved", 'green'),
               *([(f"{counts['excluded']} excluded", 'red')] if counts['excluded'] else [])],
    'export': [(f"{summary['releases']} {'release' if summary['releases'] == 1 else 'releases'}", 'blue')],
}

for step in workflow.STEPS:
    done = workflow.step_done(step['key'], summary)
    with st.container(border=True):
        mark, body, action = st.columns([0.5, 7, 1.6], vertical_alignment='center')
        mark.markdown(':green[:material/check_circle:]' if done else
                      (':violet[:material/arrow_circle_right:]' if step['key'] == upcoming
                       else ':gray[:material/radio_button_unchecked:]'))
        with body:
            st.markdown(f"**{step['number']}. {step['title']}**")
            st.caption(step['description'])
            with st.container(horizontal=True, gap='small'):
                for label, color in badges[step['key']]:
                    st.badge(label, color=color)
        if action.button('Open', key=f"open_{step['key']}", icon=step['icon'], width='stretch'):
            ui.go(step['key'])
