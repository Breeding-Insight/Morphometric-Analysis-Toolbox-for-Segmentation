"""Step 3: label objects with Computer vision, Draw and edit, and Touch up tools; every completed edit saves."""
import copy
from datetime import datetime
import cv2
import numpy as np
import streamlit as st
from regionlab import assist, batch, segment, vision, workflow
from regionlab.app import ui
from regionlab.canvas import data_url, message_budget, payload_bytes, show
from regionlab.project import decode_mask
from regionlab.resolution import fit_display_box, native_annotation

VISION_TOOLS = {
    'Threshold': ':material/contrast:',
    'Color picker': ':material/colorize:',
    'SAM 3': ':material/auto_fix_high:',
    'Smart box': ':material/auto_awesome:',
}
DRAW_TOOLS = {
    'Polygon': ':material/polyline:',
    'Rectangle': ':material/crop_square:',
    'Brush': ':material/brush:',
    'Eraser': ':material/ink_eraser:',
}
TOUCHUP_TOOLS = {
    'Flash fill': ':material/format_color_fill:',
    'Fine color': ':material/colorize:',
    'Clear dust': ':material/cleaning_services:',
    'Snap edge': ':material/auto_fix_normal:',
}
TOUCHUP_PANELS = {'Clear dust', 'Snap edge'}
SELECT_ICON = ':material/arrow_selector_tool:'
ALL_TOOLS = VISION_TOOLS | DRAW_TOOLS | TOUCHUP_TOOLS | {'Select': SELECT_ICON}
GUIDE = {
    'Threshold': 'Base tool. Click a highlighted region to preview it, then add it or jump straight into Draw & edit / Touch up.',
    'Color picker': 'Base tool. Sample a color and preview the connected region before adding it as an object.',
    'SAM 3': 'Base tool. Click an object to preview it with local SAM 3, refine with more clicks, then add it. '
             'Use Zoom region to run SAM 3 on the entire selected area at original pixel spacing.',
    'Smart box': 'Base tool. In a zoom region, click the image or Run on zoom region to segment the whole zoom; '
                 'otherwise drag a box around one object.',
    'Polygon': 'Draw & edit. Outline a region to add to the selected object (or start a new one if none is selected). Alt cuts.',
    'Rectangle': 'Draw & edit. Drag a box to add to the selected object (or start a new one if none is selected). Alt cuts.',
    'Brush': 'Draw & edit. Paint missing pixels onto the selected object (or start a new one if none is selected).',
    'Eraser': 'Draw & edit. Remove extra pixels from the selected object (or from any object if none is selected).',
    'Flash fill': 'Touch up. Click an object to fill its holes up to the size limit, or click inside one hole.',
    'Fine color': 'Touch up. Fine-scale color picker for discolored patches; adds the matched patch to the selected object.',
    'Clear dust': 'Touch up. Remove small disconnected specks up to the size limit, keeping the largest piece of each object.',
    'Snap edge': 'Touch up. Expand an object\'s boundary outward along matching edge colors into faint tips and borders.',
    'Select': 'In Objects panel. Click an object on the image to select it (never zooms), or click empty space to deselect.',
}
QUEUES = {'To label': workflow.TO_LABEL, 'To review': workflow.TO_REVIEW, 'All': None}
MEASURES = {'Brightness': 'gray', 'Greenness': 'excess_green'}  # what the threshold compares


@st.cache_resource(max_entries=2, show_spinner=False)
def picture(_project, root, path):
    image = _project.array({'image': path})
    image.setflags(write=False)
    return image


@st.cache_data(max_entries=4, show_spinner=False)
def image_url(_image, root, path, overview=False):
    return data_url(segment.shrink(_image)[0] if overview else _image)


@st.cache_data(max_entries=8, show_spinner=False)
def otsu_cutoff(_image, root, path, channel):
    return vision.otsu(_image, channel)


@st.cache_data(max_entries=2, show_spinner=False)
def color_preview(_image, _state, scope, box, foreground, background, tolerance):
    excluded = np.zeros(_image.shape[:2], dtype=bool)
    for obj in _state['objects']:
        mask = decode_mask(obj['mask'])
        if box is not None:
            x1, y1, x2, y2 = box
            mask = mask[y1:y2, x1:x2]
        excluded |= mask
    mask = vision.color_region(_image, foreground, float(tolerance), background, excluded)
    return mask, mask_preview(mask)


def mask_preview(mask):
    """Amber picture of mask's bounding box and its (x, y) position, for a canvas preview; None when empty."""
    if mask is None or not mask.any():
        return None
    x, y, w, h = cv2.boundingRect(np.ascontiguousarray(mask, dtype=np.uint8))
    preview = np.zeros((h, w, 4), dtype=np.uint8)
    preview[mask[y:y + h, x:x + w]] = [251, 191, 36, 190]
    return {'x': x, 'y': y, 'url': data_url(preview)}


@st.cache_data(max_entries=8, show_spinner=False)
def labels(_state, root, image_id, revision, colors):
    """Overlay, outlines, pixel counts, hole sizes, and extra part sizes (% of object) for one saved revision."""
    height, width = _state['height'], _state['width']
    preview_scale = min(1., 2048 / max(width, height)) if _state.get('import_scale') else 1.
    size = (max(1, round(width * preview_scale)), max(1, round(height * preview_scale)))
    layer = np.zeros((size[1], size[0], 4), np.uint8)
    paths, areas, holes, parts = [], [], [], []
    for obj in _state['objects']:
        mask = decode_mask(obj['mask'])
        x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
        local = mask[y:y+h, x:x+w]
        areas.append(int(local.sum()))
        holes.append(vision.hole_sizes(local))
        parts.append(vision.dust_sizes(local))
        small = cv2.resize(mask.view(np.uint8), size, interpolation=cv2.INTER_NEAREST) if preview_scale < 1 else mask
        layer[small.astype(bool)] = vision.hex_rgb(dict(colors)[obj['class_id']]) + [255]
        contours = vision.outlines(small)
        if preview_scale < 1:
            contours = [(np.asarray(c) * (width / size[0], height / size[1])).tolist() for c in contours]
        paths.append(contours)
    return data_url(layer), paths, areas, holes, parts


@st.cache_data(max_entries=8, show_spinner=False)
def zoomed_labels(_state, root, image_id, revision, colors, box):
    """Overlay and outlines sliced to a non-destructive zoom region [x1, y1, x2, y2]."""
    return region_labels(_state, colors, box)


def region_labels(state, colors, box):
    x1, y1, x2, y2 = box
    color_map = dict(colors)
    if not state['objects']:
        return data_url(np.zeros((1, 1, 4), np.uint8)), []
    layer = np.zeros((y2 - y1, x2 - x1, 4), dtype='uint8')
    paths = []
    for obj in state['objects']:
        sub = decode_mask(obj['mask'])[y1:y2, x1:x2]
        if sub.any():
            layer[sub] = vision.hex_rgb(color_map[obj['class_id']]) + [255]
        paths.append(vision.outlines(sub))
    return data_url(layer), paths


def percent(value):
    return '<0.01%' if value < 0.01 else f'{value:.0f}%' if value >= 10 else f'{value:.2g}%'


def hole_note(sizes):
    """' · 3 holes, largest 0.8%' for an object's row in the Objects list."""
    if not sizes:
        return ''
    return f" · {len(sizes)} hole{'s' if len(sizes) > 1 else ''}, largest {percent(sizes[0])}"


def part_note(sizes):
    """' · 2 extra parts, largest 1.5%' for an object's row in the Objects list."""
    if not sizes:
        return ''
    if len(sizes) == 1:
        return f" · 1 extra part ({percent(sizes[0])})"
    return f" · {len(sizes)} extra parts, largest {percent(sizes[0])}"


project, classes, items = ui.context()
class_by_id = {c['id']: c for c in classes}
colors = {c['id']: c['color'] for c in classes}
ui.flash('annotate')

if not items:
    ui.empty_state('This project has no images yet. Import images to start labeling.', 'import', 'Import images')

st.session_state.setdefault('active', {})
st.session_state.setdefault('zoom_regions', {})
st.session_state.setdefault('zoom_pick', False)
st.session_state.setdefault('threshold', {'auto': True, 'value': 125})
st.session_state.setdefault('dust_limit', 5.0)
if 'sam3_checkpoint' not in st.session_state:
    st.session_state['sam3_checkpoint'] = assist.default_checkpoint()

# Maintain persistent CV base mode (`cv_mode`) and optional Draw & edit / Touch up / Select overlay (`edit_tool`).
if st.session_state.get('cv_mode') not in VISION_TOOLS:
    legacy_tool = st.session_state.get('tool')
    st.session_state['cv_mode'] = legacy_tool if legacy_tool in VISION_TOOLS else 'Threshold'
    if legacy_tool in DRAW_TOOLS or legacy_tool in TOUCHUP_TOOLS or legacy_tool == 'Select':
        st.session_state['edit_tool'] = legacy_tool
elif st.session_state.get('tool') not in ALL_TOOLS and 'tool' in st.session_state:
    st.session_state['cv_mode'] = 'Threshold'
    st.session_state['edit_tool'] = None

if st.session_state.get('edit_tool') not in (set(DRAW_TOOLS) | set(TOUCHUP_TOOLS) | {'Select'} | TOUCHUP_PANELS):
    st.session_state['edit_tool'] = None

cv_mode = st.session_state['cv_mode']
edit_tool = st.session_state['edit_tool']
tool = edit_tool if (edit_tool and edit_tool not in TOUCHUP_PANELS) else cv_mode
st.session_state['tool'] = tool

if st.session_state.pop('crop_done', False):
    st.session_state['annotate_crop'] = False
crop = st.session_state.get('annotate_crop', False)
if crop:
    st.session_state['zoom_pick'] = False
zoom_pick = st.session_state.get('zoom_pick', False)

by_id = {i['id']: i for i in items}
next_id = st.session_state.pop('next_image', None)
if next_id not in by_id:
    next_id = None
counts = {name: sum(workflow.in_queue(i['state'], q) for i in items) for name, q in QUEUES.items()}
if st.session_state.get('annotate_queue') not in QUEUES:
    st.session_state['annotate_queue'] = 'To label' if counts['To label'] else 'All'
if next_id and not workflow.in_queue(by_id[next_id]['state'], QUEUES[st.session_state['annotate_queue']]):
    st.session_state['annotate_queue'] = 'All'
widget_key = 'image_' + str(project.root)
# The open image stays listed after its first edit moves it out of "To label".
pinned = st.session_state.get(widget_key)

# Queue & image picker live in the sidebar so the main area has no empty left column and the canvas expands wider.
with st.sidebar:
    st.divider()
    # Option labels stay fixed: changing them between reruns resets the frontend selection.
    queue = st.radio('Show', list(QUEUES), key='annotate_queue')
    st.caption(f"{counts['To label']} to label · {counts['To review']} to review · {counts['All']} in total")
    query = st.text_input('Find image', placeholder='File name')
    visible = [i for i in items if query.casefold() in i['name'].casefold() and
               (workflow.in_queue(i['state'], QUEUES[queue]) or i['id'] == pinned)]
    if visible:
        options = [i['id'] for i in visible]
        if next_id in options:
            st.session_state[widget_key] = next_id
        if st.session_state.get(widget_key) not in options:
            st.session_state[widget_key] = options[0]
        lookup = {i['id']: i for i in visible}
        selected = st.selectbox('Image', options, format_func=lambda n: lookup[n]['name'], key=widget_key)
        item = lookup[selected]
        state = item['state']
        index = options.index(selected)
        st.caption(f'Image {index + 1} of {len(options)} in this list · {state["width"]} × {state["height"]} px')
        scale = state.get('scale', 1.0)
        if scale < 1:
            st.caption(f":material/photo_size_select_large: Working copy at {scale:.0%} of the "
                       f"{state['source_width']} × {state['source_height']} original, which stays full size.")

if not visible:
    if queue == 'To label' and not query:
        st.success('Every image has labels or is waiting for review.', icon=':material/task_alt:')
        if st.button('Go to Review', type='primary', icon=':material/fact_check:'):
            ui.go('review')
    else:
        st.info('No images match.', icon=':material/search_off:')
    st.stop()

root = str(project.root)
history_key = root + selected
canvas_key = 'canvas_' + selected
image = picture(project, root, state['image'])
objects = {o['id']: o for o in state['objects']}
active = st.session_state['active'].get(history_key)
if active not in objects:
    active = None
zoom_box = st.session_state['zoom_regions'].get(history_key)
if zoom_box is not None:
    zx1, zy1, zx2, zy2 = zoom_box
    if not (0 <= zx1 < zx2 <= state['width'] and 0 <= zy1 < zy2 <= state['height']):
        st.session_state['zoom_regions'].pop(history_key, None)
        zoom_box = None
zoom_pick = zoom_pick and zoom_box is None
reduced_overview = zoom_box is None and not crop and (scale < 1 or 'import_scale' in state)
color_items = tuple(sorted(colors.items()))
overlay_url, paths, areas, hole_lists, part_lists = labels(state, root, selected, item['revision'], color_items)
if zoom_box is not None:
    zx1, zy1, zx2, zy2 = zoom_box
    zoom_tag = f'{zx1}_{zy1}_{zx2}_{zy2}'
    view_image = image[zy1:zy2, zx1:zx2]
    view_width, view_height = zx2 - zx1, zy2 - zy1
    view_image_url = image_url(view_image, root, f"{state['image']}@{zoom_tag}")
    view_overlay_url, view_paths = zoomed_labels(state, root, selected, item['revision'], color_items, tuple(zoom_box))
    view_id = f'{history_key}@{zoom_tag}'
    view_key = f"{state['image']}@{zoom_tag}"
else:
    view_image = image
    view_width, view_height = state['width'], state['height']
    view_image_url = image_url(image, root, state['image'], overview=bool(state.get('import_scale')))
    view_overlay_url, view_paths = overlay_url, paths
    view_id = history_key
    view_key = state['image']

channel = MEASURES.get(st.session_state.get('threshold_measure'), 'gray')
otsu = otsu_cutoff(view_image, root, view_key, channel)
setting = st.session_state['threshold']
cutoff = otsu if setting['auto'] else setting['value']
side = st.session_state.get('threshold_side', 'Darker')
# Greenness always picks objects greener than the threshold.
darker = channel == 'gray' and side == 'Darker'
flash = st.session_state.get('flash_fill', False)
limit = st.session_state.get('flash_limit', 100.0)
size = st.session_state.get('annotate_brush', 20)

# select() queues the selected object's class; apply it here, before the Class dropdown is instantiated.
if (queued_class := st.session_state.pop('pending_annotate_class', None)) in class_by_id:
    st.session_state['annotate_class'] = queued_class
if st.session_state.get('annotate_class') not in class_by_id:
    st.session_state.pop('annotate_class', None)
class_id = st.session_state.get('annotate_class') or next(iter(class_by_id))

# Effective canvas tool: Crop > Select (never zooms) > Zoom region (auto on reduced overview) > Touch up panels (Select) > edit_tool > cv_mode.
if crop:
    canvas_tool = 'Crop'
elif edit_tool == 'Select':
    canvas_tool = 'Select'
elif zoom_pick or reduced_overview:
    canvas_tool = 'Zoom region'
elif edit_tool in TOUCHUP_PANELS:
    canvas_tool = 'Select'
else:
    canvas_tool = tool

base_scope = [view_id, view_key, item['revision']]
threshold_scope = [*base_scope, channel, darker]


def to_full_mask(mask):
    return mask if zoom_box is None else vision.place_crop(image.shape, mask, zoom_box)


def to_full_point(pt):
    return pt if zoom_box is None else (int(pt[0]) + zoom_box[0], int(pt[1]) + zoom_box[1])


def labeled(target_state=None):
    """Pixels that already belong to an object."""
    source = state if target_state is None else target_state
    union = np.zeros(image.shape[:2], bool)
    for obj in source['objects']:
        union |= decode_mask(obj['mask'])
    return union


def commit(new_state, select=False, message=None, restore_from=None):
    try:
        project.save(selected, new_state, item['revision'])
    except ValueError as exc:
        st.error(str(exc), icon=':material/error:')
        st.stop()
    if restore_from:
        st.session_state['zoom_regions'].pop(history_key, None)
        st.session_state[restore_from][history_key].pop()
        opposite = 'redo' if restore_from == 'history' else 'history'
        st.session_state[opposite].setdefault(history_key, []).append(copy.deepcopy(state))
    else:
        st.session_state['history'].setdefault(history_key, []).append(copy.deepcopy(state))
        st.session_state['redo'][history_key] = []
    if select is not False:
        st.session_state['active'][history_key] = select
    if message:
        ui.flash('annotate', message)
    st.rerun()


if (pending_cls := st.session_state.pop('pending_class_change', None)) is not None:
    target_id, new_class_id = pending_cls
    if target_id in objects and new_class_id in class_by_id and objects[target_id]['class_id'] != new_class_id:
        changed = copy.deepcopy(state)
        next(o for o in changed['objects'] if o['id'] == target_id)['class_id'] = new_class_id
        changed['status'] = 'in progress'
        commit(changed, select=target_id)


def _valid_pending_preview():
    """Return (kind, payload) for an uncommitted preview matching the current view/revision, or (None, None)."""
    th = st.session_state.get('threshold_pick')
    if cv_mode == 'Threshold' and th and th.get('scope') == threshold_scope and th.get('mask') is not None:
        return 'threshold', th
    sam = st.session_state.get('sam_prompt')
    if cv_mode == 'SAM 3' and sam and sam.get('scope') == base_scope and sam.get('mask') is not None:
        return 'sam', sam
    cp = st.session_state.get('color_pick')
    if cv_mode == 'Color picker' and cp and cp.get('scope') == base_scope and cp.get('foreground') is not None:
        tol = st.session_state.get('color_tolerance', 15)
        mask, preview = color_preview(view_image, state, base_scope, zoom_box, cp['foreground'], cp['background'], tol)
        if mask is not None and mask.any():
            return 'color', {**cp, 'mask': mask, 'preview': preview}
    return None, None


def _build_preview_state(kind, payload, action=None):
    """Apply a pending preview to `state` and return (new_state, selected_object_id, state_key_to_pop)."""
    mask = to_full_mask(payload['mask'])
    if kind == 'threshold':
        act = action or payload.get('intent', 'new')
        pop_key = 'threshold_pick'
    elif kind == 'sam':
        act = action or 'new'
        pop_key = 'sam_prompt'
    else:
        act = action or 'new'
        pop_key = 'color_pick'
    if act != 'new' and active is None:
        raise ValueError('Select an object first, in the Objects list or with Select.')
    if act == 'cut':
        if not (mask & decode_mask(objects[active]['mask'])).any():
            raise ValueError('The preview does not overlap the selected object.')
        changed = vision.apply_mask(state, mask, class_id, active, subtract=True, zoom_box=zoom_box)
        return changed, active, pop_key
    mask = mask & ~labeled()
    if not mask.any():
        raise ValueError('Every pixel in the preview already belongs to an object.')
    changed = vision.apply_mask(state, mask, class_id, active if act == 'add' else None, zoom_box=zoom_box)
    target_id = active if act != 'new' else changed['objects'][-1]['id']
    return changed, target_id, pop_key


def save_pending_preview(action=None, *, message=None):
    kind, payload = _valid_pending_preview()
    if kind is None:
        raise ValueError('Preview an object first before adding it.')
    changed, target_id, pop_key = _build_preview_state(kind, payload, action=action)
    st.session_state.pop(pop_key, None)
    commit(changed, select=target_id, message=message)


def materialize_pending_preview():
    """If a CV preview is pending, persist it to SQLite first and return (state, active, revision) for immediate touch-up."""
    kind, payload = _valid_pending_preview()
    if kind is None:
        return state, active, item['revision']
    changed, target_id, pop_key = _build_preview_state(kind, payload)
    project.save(selected, changed, item['revision'])
    st.session_state['history'].setdefault(history_key, []).append(copy.deepcopy(state))
    st.session_state['redo'][history_key] = []
    st.session_state['active'][history_key] = target_id
    st.session_state.pop(pop_key, None)
    return changed, target_id, item['revision'] + 1


# Auto-commit any pending CV preview when switching to Draw & edit, Touch up, or Select so edits add to that mask.
if st.session_state.pop('pending_commit_on_edit', False):
    p_kind, p_payload = _valid_pending_preview()
    if p_kind in ('threshold', 'sam', 'color'):
        try:
            class_name = class_by_id[class_id]['name']
            save_pending_preview(message=f'Added previewed {class_name} — ready to edit.')
        except ValueError as exc:
            ui.flash('annotate', str(exc), icon=':material/info:')

# Validate/keep preview state for the active cv_mode (only clearing when switching away from its CV mode).
if cv_mode != 'Color picker':
    st.session_state.pop('color_pick', None)
if cv_mode != 'Threshold':
    st.session_state.pop('threshold_pick', None)
if cv_mode != 'SAM 3':
    st.session_state.pop('sam_prompt', None)

color_pick = None
if canvas_tool == 'Color picker':
    color_pick = st.session_state.get('color_pick')
    if not color_pick or color_pick['scope'] != base_scope:
        color_pick = {'scope': base_scope, 'foreground': None, 'background': None}
        st.session_state['color_pick'] = color_pick

def _taken_view(is_cut=False):
    if is_cut:
        return None
    taken = labeled()
    return taken if zoom_box is None else taken[zoom_box[1]:zoom_box[3], zoom_box[0]:zoom_box[2]]


def _build_threshold_pick(raw_mask, intent, is_cut=False):
    taken_v = _taken_view(is_cut)
    mask = raw_mask
    if flash:
        mask = vision.fill_holes(raw_mask, limit)
        if taken_v is not None:
            mask = mask & ~taken_v
    return {
        'scope': threshold_scope, 'intent': intent, 'raw_mask': raw_mask, 'is_cut': is_cut,
        'flash': bool(flash), 'limit': float(limit), 'mask': mask, 'preview': mask_preview(mask),
    }


threshold_pick = None
if cv_mode == 'Threshold':
    stored_pick = st.session_state.get('threshold_pick')
    if stored_pick and stored_pick.get('scope') == threshold_scope:
        if (stored_pick.get('raw_mask') is not None and
                (stored_pick.get('flash') != bool(flash) or
                 (flash and stored_pick.get('limit') != float(limit)))):
            stored_pick = _build_threshold_pick(
                stored_pick['raw_mask'], stored_pick['intent'], is_cut=stored_pick.get('is_cut', False))
            st.session_state['threshold_pick'] = stored_pick
        threshold_pick = stored_pick
    elif stored_pick is not None:
        st.session_state.pop('threshold_pick', None)

sam_prompt = None
if cv_mode == 'SAM 3':
    sam_prompt = st.session_state.get('sam_prompt')
    if not sam_prompt or sam_prompt['scope'] != base_scope:
        sam_prompt = assist.new_prompt(base_scope)
        st.session_state['sam_prompt'] = sam_prompt

pending_kind, pending_payload = _valid_pending_preview()
has_pending_preview = pending_kind is not None
if color_pick is not None:
    color_pick = {**color_pick, 'preview': pending_payload['preview'] if pending_kind == 'color' else None}


def choose_cv():
    chosen = st.session_state['tool_cv']
    if chosen:
        st.session_state['cv_mode'] = chosen
    else:
        # Clicking the active CV mode again keeps it and returns from any Draw & edit / Touch up overlay.
        st.session_state['tool_cv'] = st.session_state['cv_mode']
    if st.session_state['cv_mode'] == 'Smart box':
        st.session_state['auto_smart_box'] = True
    st.session_state['edit_tool'] = None
    st.session_state['tool_draw'] = None
    st.session_state['tool_touchup'] = None
    st.session_state['zoom_pick'] = False


def choose_edit(group, other_group):
    chosen = st.session_state[group]
    st.session_state['edit_tool'] = chosen
    st.session_state['pending_commit_on_edit'] = True
    if chosen:
        st.session_state[other_group] = None
        st.session_state['zoom_pick'] = False


def toggle_select():
    if st.session_state.get('edit_tool') == 'Select':
        st.session_state['edit_tool'] = None
    else:
        st.session_state['edit_tool'] = 'Select'
        st.session_state['tool_draw'] = None
        st.session_state['tool_touchup'] = None
        st.session_state['pending_commit_on_edit'] = True


def select(object_id):
    """Select an object; the Class dropdown follows it on the next run (canvas events run after the widget)."""
    st.session_state['active'][history_key] = object_id
    if object_id in objects:
        st.session_state['pending_annotate_class'] = objects[object_id]['class_id']


def change_class():
    chosen_class = st.session_state.get('annotate_class')
    if active is not None and chosen_class in class_by_id and objects[active]['class_id'] != chosen_class:
        st.session_state['pending_class_change'] = (active, chosen_class)


def reset_threshold():
    """A new measure starts at its own Otsu cutoff; a brightness value means nothing for greenness."""
    st.session_state['threshold'] = {'auto': True, 'value': 125}
    st.session_state.pop('threshold_pick', None)


def hole_limit():
    return st.slider('Fill holes up to (% of object)', 0.1, 100.0, 100.0, 0.1, format='%.1f%%', key='flash_limit',
                     persist_state='session', width=280,
                     help="Flash fill fills enclosed holes up to this share of the object's area "
                          "(the hole's area over the object's area including its holes). "
                          'Lower it to fill small pinholes while keeping larger gaps, such as insect damage; '
                          "100% fills every hole. The Objects list shows each object's largest hole.")


def sync_dust_limit(source_key):
    st.session_state['dust_limit'] = float(st.session_state[source_key])


def dust_limit_input(key, width=None):
    st.session_state[key] = float(st.session_state['dust_limit'])
    kwargs = {'width': width} if width is not None else {}
    return st.number_input(
        'Dust up to (% of object)', 0.01, 100.0, step=1.0, format='%g', key=key,
        on_change=sync_dust_limit, args=(key,),
        help='Remove disconnected pieces up to this share of the object, always keeping the largest piece. '
             '100 keeps only the largest connected piece. Lower it to clear small specks while keeping '
             'larger separate parts of the same object.', **kwargs)


def set_cutoff(key):
    value = st.session_state[key].cutoff
    if value == 'auto':
        st.session_state['threshold'] = {'auto': True, 'value': cutoff}
        st.session_state.pop('threshold_pick', None)
    elif value is not None:
        st.session_state['threshold'] = {'auto': False, 'value': int(value)}
        st.session_state.pop('threshold_pick', None)


def set_snap(key):
    value = getattr(st.session_state[key], 'snap', None)
    if value is None or st.session_state.get('cv_mode') != 'SAM 3':
        return
    prompt = st.session_state.get('sam_prompt')
    if prompt and prompt.get('field') is not None and prompt.get('base_mask') is not None:
        level = int(np.clip(value, 0, 100))
        bx, by, cost_u8 = prompt['field']
        snapped = vision.snap_from_field(prompt['base_mask'].shape, (bx, by), cost_u8, level)
        st.session_state['sam_prompt'] = {**prompt, 'snap': level, 'mask': snapped, 'preview': mask_preview(snapped)}


def zoom_to_selected_object(target_id):
    """Zoom to the selected object's recorded annotation zoom_box (or a padded bounding box of its mask)."""
    native_image, native_state = image, state
    if scale < 1:
        native_image, native_state = native_annotation(project, item)
    target_obj = next((o for o in native_state['objects'] if o['id'] == target_id), None)
    if target_obj is None:
        return
    box = vision.object_zoom_box(native_state, target_obj)

    def measure(candidate):
        x1, y1, x2, y2 = candidate
        overlay, zpaths = region_labels(native_state, color_items, candidate)
        zshapes = [{'color': colors[o['class_id']], 'selected': False, 'paths': path}
                   for o, path in zip(native_state['objects'], zpaths)]
        return payload_bytes({'image': data_url(native_image[y1:y2, x1:x2]), 'overlay': overlay, 'shapes': zshapes})

    requested = box
    box = fit_display_box(box, None, message_budget() - 4096, measure)
    if box != requested:
        ui.flash('annotate', 'Zoom region fitted to the server display limit.')
    if scale < 1:
        native_state['image'] = project.write_working(native_image)
        try:
            project.save(selected, native_state, item['revision'])
        except Exception:
            (project.root / native_state['image']).unlink(missing_ok=True)
            raise
        st.session_state['history'].setdefault(history_key, []).append(state)
        st.session_state['redo'][history_key] = []
    st.session_state['zoom_regions'][history_key] = box
    st.session_state['zoom_pick'] = False
    if st.session_state.get('edit_tool') == 'Select':
        st.session_state['edit_tool'] = None
    st.rerun()


def exit_zoom(pick_new=False):
    st.session_state['zoom_regions'].pop(history_key, None)
    st.session_state['zoom_pick'] = pick_new
    if pick_new and st.session_state.get('edit_tool') == 'Select':
        st.session_state['edit_tool'] = None


action_error = None
sam_status = None

if st.session_state.pop('auto_smart_box', False) and cv_mode == 'Smart box' and zoom_box is not None and not crop:
    try:
        mask = vision.box_zoom_object(image, zoom_box)
        if st.session_state.get('smart_box_clear_dust', False):
            mask = vision.remove_dust(mask, st.session_state.get('dust_limit', 5.0))
        new = vision.apply_mask(state, mask, class_id, zoom_box=zoom_box)
        commit(new, select=new['objects'][-1]['id'])
    except (ValueError, cv2.error) as exc:
        action_error = str(exc)


def sam_update(prompt):
    """Store a changed SAM 3 prompt with its mask, live edge-snap cost field, and preview, then redraw."""
    mask = field = cost = None
    if prompt['points']:
        native_side = assist.encoder_side(view_height, view_width) if zoom_box is not None else None
        checkpoint = str(assist.validate_checkpoint(st.session_state.get('sam3_checkpoint', '')))
        holder = sam_status if sam_status is not None else st.container()
        with holder:
            predictor = ui.sam3_predictor(checkpoint)
            if hasattr(predictor, 'set_native_side'):
                predictor.set_native_side(native_side)
            with st.spinner('Running SAM 3…'):
                mask = predictor.predict_prompt(view_image, prompt, cache_key=(root, view_key))
        if mask is not None and mask.any():
            taken = labeled()
            taken_view = (taken if zoom_box is None else
                          taken[zoom_box[1]:zoom_box[3], zoom_box[0]:zoom_box[2]])
            exclude = None if (mask & taken_view).sum() * 2 > mask.sum() else taken_view
            reach = int(st.session_state.get('edge_reach', 20))
            bx, by, cost_u8 = vision.edge_snap_field(view_image, mask, max_reach=reach, exclude=exclude)
            field = (bx, by, cost_u8)
            cost = {'key': f"{view_id}:{item['revision']}:{prompt['points']}:{reach}",
                    'x': bx, 'y': by, 'w': int(cost_u8.shape[1]), 'h': int(cost_u8.shape[0]),
                    'rle': vision.encode_rle_bytes(cost_u8)}
    st.session_state['sam_prompt'] = {**prompt, 'base_mask': mask, 'mask': mask, 'snap': 0,
                                      'field': field, 'cost': cost, 'preview': mask_preview(mask)}
    st.rerun()


def sam_act(action):
    """Run a SAM 3 toolbar or key action: save ('new', 'add', 'cut'), 'undo' the last point, or 'clear'."""
    prompt = st.session_state['sam_prompt']
    if action == 'undo':
        sam_update(assist.remove_point(prompt))
    elif action == 'clear':
        sam_update(assist.new_prompt(prompt['scope']))
    else:
        save_pending_preview(action)


def sam_event(event):
    """A canvas click adds an include or exclude point; Enter, Backspace, and Esc save, undo, or clear."""
    prompt = st.session_state.get('sam_prompt')
    if prompt is None or event.get('scope') != prompt['scope']:
        return
    if 'snap' in event and prompt.get('field') is not None and prompt.get('base_mask') is not None:
        level = int(np.clip(event['snap'], 0, 100))
        bx, by, cost_u8 = prompt['field']
        snapped = vision.snap_from_field(prompt['base_mask'].shape, (bx, by), cost_u8, level)
        prompt = {**prompt, 'snap': level, 'mask': snapped, 'preview': mask_preview(snapped)}
        st.session_state['sam_prompt'] = prompt
    if event.get('action'):
        sam_act(event['action'])
    elif event['points']:
        sam_update(assist.add_point(prompt, view_image, event['points'][0], include=not event.get('exclude'),
                                    max_side=None if zoom_box is not None else assist.MAX_SIDE))


touchup_ready = bool(objects or has_pending_preview)
selected_ready = bool(active is not None or has_pending_preview)

# Top toolbar: vertical stack of Computer vision, Draw and edit, and Touch up on the left,
# with the active tool's contextual controls box to their right.
st.session_state['tool_cv'] = cv_mode
st.session_state['tool_draw'] = edit_tool if edit_tool in DRAW_TOOLS else None
st.session_state['tool_touchup'] = edit_tool if edit_tool in TOUCHUP_TOOLS else None

if crop:
    active_heading = ':material/crop: **Crop mode**'
elif zoom_pick and not reduced_overview:
    active_heading = ':material/zoom_in: **Zoom region**'
elif edit_tool in ('Brush', 'Eraser', 'Flash fill', 'Fine color', 'Clear dust', 'Snap edge'):
    active_heading = f'{ALL_TOOLS[edit_tool]} **{edit_tool}**'
elif reduced_overview and edit_tool != 'Select' and cv_mode != 'Threshold':
    active_heading = ':material/zoom_in: **Zoom region**'
else:
    active_heading = f'{ALL_TOOLS[cv_mode]} **{cv_mode}**'

tool_col, active_col = st.columns([1.05, 1.35], vertical_alignment='top', gap='medium')
with tool_col:
    with st.container(gap='small'):
        st.segmented_control('Computer vision', list(VISION_TOOLS), format_func=lambda t: f'{VISION_TOOLS[t]} {t}',
                             key='tool_cv', on_change=choose_cv)
        st.segmented_control('Draw and edit', list(DRAW_TOOLS), format_func=lambda t: f'{DRAW_TOOLS[t]} {t}',
                             key='tool_draw', on_change=choose_edit, args=('tool_draw', 'tool_touchup'))
        st.segmented_control('Touch up', list(TOUCHUP_TOOLS), format_func=lambda t: f'{TOUCHUP_TOOLS[t]} {t}',
                             key='tool_touchup', on_change=choose_edit, args=('tool_touchup', 'tool_draw'))

with active_col:
    with st.container(border=True, height='stretch'):
        st.markdown(active_heading)
        with st.container(horizontal=True, vertical_alignment='bottom', gap='small'):
            if crop:
                st.caption('Drag over the area to keep.')
                st.button('Cancel crop', on_click=lambda: st.session_state.update(annotate_crop=False))
            elif zoom_pick and not reduced_overview:
                st.caption('Drag over the area to annotate.')
                st.button('Cancel zoom', on_click=lambda: st.session_state.update(zoom_pick=False))
            elif edit_tool in ('Brush', 'Eraser'):
                size = st.slider('Brush size (image pixels)', 1, 150, 20, key='annotate_brush', persist_state='session')
            elif edit_tool == 'Flash fill':
                limit = hole_limit()
                if st.button('Fill selected object', type='primary', icon=':material/format_color_fill:',
                             disabled=not selected_ready,
                             help='Fill enclosed holes up to the size limit in the selected object.'):
                    try:
                        cur_state, cur_active, cur_rev = materialize_pending_preview()
                        filled, target = vision.flash_fill(cur_state, max_percent=limit, object_id=cur_active)
                        project.save(selected, filled, cur_rev)
                        st.session_state['history'].setdefault(history_key, []).append(copy.deepcopy(cur_state))
                        st.session_state['redo'][history_key] = []
                        st.session_state['active'][history_key] = target
                        ui.flash('annotate', 'Filled every enclosed hole in the selected object.' if limit >= 100 else
                                 f'Filled holes up to {limit:g}% in the selected object.')
                        st.rerun()
                    except ValueError as exc:
                        st.info(str(exc), icon=':material/info:')
            elif edit_tool == 'Fine color':
                st.slider('Fine tolerance', 0.5, 30.0, 8.0, 0.5, key='fine_color_tolerance', persist_state='session',
                          help='Fine CIELAB color distance for discolored patches. Each click adds directly to the selected object.')
            elif edit_tool == 'Clear dust':
                panel_dust = dust_limit_input('dust_limit_panel', width=170)
                if selected_ready:
                    if st.button('Clear selected object', type='primary', icon=':material/cleaning_services:'):
                        try:
                            cur_state, cur_active, cur_rev = materialize_pending_preview()
                            cleaned = vision.clear_dust(cur_state, object_id=cur_active, max_percent=panel_dust)
                            project.save(selected, cleaned, cur_rev)
                            st.session_state['history'].setdefault(history_key, []).append(copy.deepcopy(cur_state))
                            st.session_state['redo'][history_key] = []
                            st.session_state['active'][history_key] = cur_active
                            ui.flash('annotate', 'Kept only the largest piece of the selected object.' if panel_dust >= 100 else
                                     f'Cleared dust up to {panel_dust:g}% from the selected object.')
                            st.rerun()
                        except ValueError as exc:
                            st.info(str(exc), icon=':material/info:')
                if st.button('Clear all objects', type='secondary' if selected_ready else 'primary',
                             icon=':material/cleaning_services:', disabled=not touchup_ready):
                    try:
                        cur_state, cur_active, cur_rev = materialize_pending_preview()
                        cleaned = vision.clear_dust(cur_state, max_percent=panel_dust)
                        project.save(selected, cleaned, cur_rev)
                        st.session_state['history'].setdefault(history_key, []).append(copy.deepcopy(cur_state))
                        st.session_state['redo'][history_key] = []
                        ui.flash('annotate', 'Kept only the largest piece of every object.' if panel_dust >= 100 else
                                 f'Cleared dust up to {panel_dust:g}% from every object.')
                        st.rerun()
                    except ValueError as exc:
                        st.info(str(exc), icon=':material/info:')
            elif edit_tool == 'Snap edge':
                snap_level = st.slider('Edge snap', 1, 100, 70, key='edge_snap_level', persist_state='session', width=220,
                                       help='How far along the color transition toward the edge to expand.')
                reach = st.number_input('Max reach (pixels)', 1, 30, 20, 1, key='edge_reach', persist_state='session',
                                        width=150,
                                        help='Maximum distance in working-copy pixels to expand into matching edge '
                                             'pixels. Also sets the max reach of the Snap to edge bar in Threshold and SAM 3.')
                if selected_ready:
                    if st.button('Snap selected object', type='primary', icon=':material/auto_fix_normal:'):
                        try:
                            cur_state, cur_active, cur_rev = materialize_pending_preview()
                            snapped = vision.snap_edge(cur_state, image, object_id=cur_active, radius=reach, level=snap_level)
                            project.save(selected, snapped, cur_rev)
                            st.session_state['history'].setdefault(history_key, []).append(copy.deepcopy(cur_state))
                            st.session_state['redo'][history_key] = []
                            st.session_state['active'][history_key] = cur_active
                            ui.flash('annotate', 'Snapped the selected object’s edge to bordering pixels.')
                            st.rerun()
                        except ValueError as exc:
                            st.info(str(exc), icon=':material/info:')
                if st.button('Snap all objects', type='secondary' if selected_ready else 'primary',
                             icon=':material/auto_fix_normal:', disabled=not touchup_ready):
                    try:
                        cur_state, cur_active, cur_rev = materialize_pending_preview()
                        snapped = vision.snap_edge(cur_state, image, radius=reach, level=snap_level)
                        project.save(selected, snapped, cur_rev)
                        st.session_state['history'].setdefault(history_key, []).append(copy.deepcopy(cur_state))
                        st.session_state['redo'][history_key] = []
                        ui.flash('annotate', 'Snapped every object’s edge to bordering pixels.')
                        st.rerun()
                    except ValueError as exc:
                        st.info(str(exc), icon=':material/info:')
            elif reduced_overview and edit_tool != 'Select' and cv_mode != 'Threshold':
                st.caption(':material/zoom_in: **Zoom region active** on reduced overview — drag a box to open full-resolution pixels.')
            elif cv_mode == 'Threshold':
                if channel == 'gray':
                    side = st.segmented_control('Objects are', ['Darker', 'Lighter'], default='Darker', required=True,
                                                format_func=lambda s: f'{s} objects', key='threshold_side',
                                                persist_state='session', label_visibility='collapsed')
                darker = channel == 'gray' and side == 'Darker'
                flash = st.toggle('Flash fill holes', False, key='flash_fill', persist_state='session',
                                  help='Fill enclosed holes in each region you pick, like MATS, up to the hole size '
                                       'limit. Leave this off to keep real holes, such as insect damage.')
                if flash:
                    limit = hole_limit()
                if active:
                    with st.popover('Add border to selected', icon=':material/border_outer:'):
                        st.caption('Adds magenta threshold pixels connected to the selected object within this distance '
                                   'of its edge. Flash fill applies when on. You can also Shift-click the selected '
                                   'object on the canvas.')
                        border_reach = st.number_input('Border reach (pixels)', 1, 200, 15, 1,
                                                       key='threshold_border_reach', persist_state='session')
                        if st.button('Add border', type='primary', icon=':material/add:', width='stretch'):
                            try:
                                commit(vision.add_threshold_border(
                                    state, image, active, int(cutoff), darker=darker, reach=border_reach,
                                    channel=channel, flash=flash, max_hole_percent=limit, box=zoom_box),
                                    select=active, message='Added thresholded border to the selected object.')
                            except ValueError as exc:
                                st.info(str(exc), icon=':material/info:')
                with st.popover('Label automatically', icon=':material/auto_mode:'):
                    st.caption('Adds threshold regions as objects without clicking, like MATS. Regions that are mostly '
                               'labeled already are skipped. Flash fill applies, with its hole size limit, when it '
                               'is on.')
                    which = st.segmented_control('Regions', ['Every region', 'Largest only'], default='Every region',
                                                 required=True, key='auto_regions', persist_state='session')
                    smallest = st.number_input('Ignore regions smaller than (pixels)', 0, None, 500, 100,
                                               key='auto_min', persist_state='session')
                    edges = st.toggle('Skip regions touching the image edge', True, key='auto_edges',
                                      persist_state='session')
                    if st.button('Add regions', type='primary', icon=':material/add:'):
                        found = vision.regions(view_image, cutoff, darker, smallest, which == 'Largest only', edges,
                                               channel)
                        taken = labeled()
                        added = state
                        for sub_mask in found:
                            mask = to_full_mask(sub_mask)
                            if (mask & taken).sum() * 2 <= mask.sum():
                                mask = (vision.fill_holes(mask, limit) if flash else mask) & ~taken
                                added = vision.apply_mask(added, mask, class_id, zoom_box=zoom_box)
                        count = len(added['objects']) - len(state['objects'])
                        if count:
                            commit(added, select=added['objects'][-1]['id'],
                                   message=f"Added {count} object{'s' if count > 1 else ''}.")
                        st.info('No new regions. Lower the minimum size or move the threshold.', icon=':material/info:')
                    if scale < 1:
                        st.caption('Sizes here are in working-copy pixels. A saved settings file converts them to '
                                   'full-size pixels.')
                    if st.button('Save for full-resolution run', icon=':material/save:'):
                        path = project.root / 'settings' / f'label_automatically_{datetime.now():%Y%m%d-%H%M%S}.json'
                        path.parent.mkdir(exist_ok=True)
                        segment.save_settings(path, {
                            'channel': channel, 'darker': darker,
                            'cutoff': 'otsu' if setting['auto'] else int(cutoff),
                            'min_area': round(smallest / scale ** 2), 'skip_edges': edges,
                            'largest_only': which == 'Largest only', 'fill_holes': flash and limit >= 100,
                            'fill_hole_percent': float(limit) if flash and limit < 100 else 0,
                        }, images=[item['name']], notes='Saved from Annotate > Label automatically.')
                        st.success(f'Saved {ui.escape(path.relative_to(project.root))}. Run it at full resolution:',
                                   icon=':material/save:')
                        st.code(f'regionlab segment "{project.root}" --settings "{path}"', language='bash')
            elif cv_mode == 'Color picker':
                st.slider('Color tolerance', 1, 100, 15, key='color_tolerance', persist_state='session',
                          help='Maximum CIELAB color distance from the sampled pixel. '
                               'Raise it to include a wider range of lightness and color.')
                if color_pick and color_pick.get('foreground') is not None and pending_kind != 'color':
                    st.caption('No region selected. Clear the preview and click an unlabeled pixel in the region.')
            elif cv_mode == 'SAM 3':
                checkpoint = st.session_state.get('sam3_checkpoint', '')
                ready = assist.has_weights(checkpoint)
                with st.popover('SAM 3 model', icon=':material/memory:'):
                    st.caption('Point to a local facebook/sam3 checkpoint folder. RegionLab never downloads weights '
                               'automatically.')
                    ui.folder_row('sam3_checkpoint', 'Choose local SAM 3 checkpoint folder',
                                  empty='No local SAM 3 folder selected.')
                    st.text_input('Checkpoint folder path', key='sam3_checkpoint',
                                  placeholder='/path/to/sam3')
                sam_points = sam_prompt['points']
                if sam_points:
                    pressed = [st.button('Undo point', icon=':material/undo:') and 'undo',
                               st.button('Clear points', icon=':material/close:') and 'clear']
                    included = sum(label for _, _, label in sam_points)
                    note = f'{included} include' + (f', {len(sam_points) - included} exclude' if included < len(sam_points)
                                                    else '') + (' points' if len(sam_points) > 1 else ' point')
                    if sam_prompt.get('preview') is None:
                        note = (f':material/info: {note} · SAM 3 found nothing here. Undo the last point or clear '
                                'the points.')
                    st.caption(note)
                    sam_btn = next((a for a in pressed if a), None)
                    if sam_btn:
                        try:
                            sam_act(sam_btn)
                        except (ValueError, RuntimeError) as exc:
                            action_error = str(exc)
                elif ready:
                    if zoom_box is not None:
                        st.caption(f'Local SAM 3 ready for the entire {view_width} × {view_height} px region.')
                    elif max(view_width, view_height) > vision.MAX_ZOOM_SIDE:
                        st.caption('Local SAM 3 ready. Your first point sets a dashed window of up to 1008 × 1008 pixels.')
                    else:
                        st.caption(f':material/check_circle: Local SAM 3 ready ({view_width} × {view_height} px native).')
                else:
                    st.caption(':material/info: Set your local SAM 3 folder under **SAM 3 model** to enable clicks.')
                sam_status = st.empty()
            elif cv_mode == 'Smart box':
                if zoom_box is not None:
                    if st.button('Run on zoom region', type='primary', icon=':material/auto_awesome:'):
                        try:
                            mask = vision.box_zoom_object(image, zoom_box)
                            if st.session_state.get('smart_box_clear_dust', False):
                                mask = vision.remove_dust(mask, st.session_state.get('dust_limit', 5.0))
                            new = vision.apply_mask(state, mask, class_id, zoom_box=zoom_box)
                            commit(new, select=new['objects'][-1]['id'])
                        except (ValueError, cv2.error) as exc:
                            action_error = str(exc)
                clear_smart_dust = st.toggle(
                    'Clear dust', False, key='smart_box_clear_dust', persist_state='session',
                    help='Remove small disconnected pieces from each Smart box result, keeping the largest piece. '
                         'Leave this off to keep every disconnected part.')
                if clear_smart_dust:
                    dust_limit_input('dust_limit_smart_box', width=170)

# Two-column layout below the full-width toolbars: wide canvas beside the centered Objects panel.
if st.session_state.get('swap_sides', False):
    right, center = st.columns([1.45, 4.9], vertical_alignment='center')
else:
    center, right = st.columns([4.9, 1.45], vertical_alignment='center')

with right:
    with st.container(border=True):
        st.markdown('**Objects**')
        class_id = st.selectbox('Class', list(class_by_id),
                                format_func=lambda n: class_by_id[n]['name'], key='annotate_class',
                                on_change=change_class)
        add_label = f"Add {ui.escape(class_by_id[class_id]['name'])}"
        # Preview commit controls live right under Class for new objects (Issue 10).
        if has_pending_preview:
            intent = pending_payload.get('intent', 'new') if pending_kind == 'threshold' else 'new'
            pressed = [st.button(add_label, type='primary' if intent == 'new' else 'secondary',
                                 icon=':material/add:', width='stretch') and 'new']
            if active is not None:
                with st.container(horizontal=True, gap='small'):
                    pressed.append(st.button('Add to selected',
                                             type='primary' if intent == 'add' else 'secondary',
                                             icon=':material/add_circle:') and 'add')
                    pressed.append(st.button('Cut from selected',
                                             type='primary' if intent == 'cut' else 'secondary',
                                             icon=':material/content_cut:') and 'cut')
            pressed.append(st.button('Clear preview', icon=':material/close:', width='stretch') and 'clear')
            chosen_action = next((a for a in pressed if a), None)
            if chosen_action == 'clear':
                pop_map = {'threshold': 'threshold_pick', 'sam': 'sam_prompt', 'color': 'color_pick'}
                st.session_state.pop(pop_map[pending_kind], None)
                st.rerun()
            elif chosen_action:
                try:
                    save_pending_preview(chosen_action)
                except (ValueError, RuntimeError) as exc:
                    action_error = str(exc)
        else:
            st.button(add_label, icon=':material/add:', disabled=True, width='stretch')

        # Select & Deselect live in the Objects panel (Issue 10 & 11).
        with st.container(horizontal=True, gap='small'):
            st.button('Select', icon=SELECT_ICON,
                      type='primary' if edit_tool == 'Select' else 'secondary',
                      on_click=toggle_select,
                      help='Click an object on the image to select it (without zooming), or click empty space to deselect.')
            st.button('Deselect', icon=':material/deselect:', disabled=active is None,
                      on_click=select, args=(None,))

        if state['objects']:
            with st.container(height=280 if len(objects) > 6 else 'content', gap='small'):
                for n, (obj, area, sizes, parts) in enumerate(zip(state['objects'], areas, hole_lists, part_lists), 1):
                    st.button(f"{n} · {ui.escape(class_by_id[obj['class_id']]['name'])} · {area:,} px"
                              f"{hole_note(sizes)}{part_note(parts)}",
                              key=f"object_{obj['id']}", type='primary' if obj['id'] == active else 'secondary',
                              width='stretch', on_click=select, args=(obj['id'],))
        else:
            st.caption('No objects yet.')

        if active:
            with st.container(horizontal=True, gap='small'):
                if st.button('Zoom to object', icon=':material/center_focus_strong:'):
                    zoom_to_selected_object(active)
                if st.button('Delete', icon=':material/delete:'):
                    changed = copy.deepcopy(state)
                    changed['objects'] = [o for o in changed['objects'] if o['id'] != active]
                    changed['status'] = 'in progress'
                    commit(changed, select=None)
        opacity = st.slider('Label opacity', 0.0, 1.0, 0.45, key='annotate_opacity', persist_state='session')

    with st.container(horizontal=True, gap='small'):
        if st.button('Previous', icon=':material/arrow_back:', disabled=index == 0, width='stretch'):
            st.session_state['next_image'] = options[index - 1]
            st.rerun()
        if st.button('Next image', type='primary', icon=':material/arrow_forward:', icon_position='right',
                     disabled=index == len(options) - 1, width='stretch'):
            st.session_state['next_image'] = options[index + 1]
            st.rerun()

    with st.expander('Prepare image (rotate, flip, crop)', icon=':material/crop_rotate:'):
        st.caption('Changes the image and every label together. Undo restores anything cropped away.')
        for kind, icon in [('Rotate left', ':material/rotate_left:'), ('Rotate right', ':material/rotate_right:'),
                           ('Flip horizontal', ':material/flip:')]:
            if st.button(kind, icon=icon, width='stretch'):
                st.session_state['zoom_regions'].pop(history_key, None)
                st.session_state['zoom_pick'] = False
                commit(vision.transform(project, state, kind))
        st.toggle('Crop by dragging on the image', key='annotate_crop', disabled=zoom_box is not None)

    with st.popover('Tool guide', icon=':material/help:', width='stretch'):
        st.markdown('\n'.join(f'- {ALL_TOOLS[t]} **{t}**: {GUIDE[t]}' for t in ALL_TOOLS))
        st.caption('Computer vision tools create your base object. Polygon, Rectangle, and Brush add to the selected '
                   'object by default (or create a new one when none is selected); hold Alt (Option) to cut. '
                   'Click an active Draw & edit or Touch up tool again to return to your Computer vision mode.')
        st.caption('Keys: Enter saves a preview or finishes a polygon · Backspace removes the last point · Esc cancels · '
                   'scroll or hold Space and drag to pan · Shift + scroll pans horizontally · '
                   'hold Command (macOS) or Ctrl (Windows/Linux) and scroll vertically to zoom.')

with center:
    native_size = (state['width'], state['height'])
    if (zoom_pick or reduced_overview) and scale < 1:
        _, native_size = batch.native_geometry(state['source_width'], state['source_height'], state)

    if action_error:
        st.error(action_error, icon=':material/error:')

    shapes = [{'color': colors[o['class_id']], 'selected': o['id'] == active, 'paths': p}
              for o, p in zip(state['objects'], view_paths)]
    if zoom_box is None and not crop and payload_bytes({'image': view_image_url, 'overlay': view_overlay_url,
                                                        'shapes': shapes}) > message_budget() - 4096:
        # Even on a host with a small message limit, keep the region picker reachable.
        # Only the picker background is reduced; its coordinates remain in source pixels.
        if edit_tool != 'Select':
            canvas_tool = 'Zoom region'
        picker_side = max(1, int(((message_budget() - 4096) / 6) ** 0.5))
        view_image_url = data_url(segment.shrink(image, picker_side)[0])
        view_overlay_url = data_url(np.zeros((1, 1, 4), np.uint8))
        shapes = []
        view_key += '@picker'

    result = show(view_image_url, view_overlay_url, width=view_width, height=view_height,
                  image_id=view_id, image_key=view_key, tool=canvas_tool, size=size,
                  opacity=opacity, color=colors[class_id], shapes=shapes,
                  threshold={'cutoff': cutoff, 'auto': setting['auto'], 'otsu': otsu, 'darker': darker,
                             'channel': channel},
                  revision=item['revision'], key=canvas_key, on_cutoff_change=lambda: set_cutoff(canvas_key),
                  on_snap_change=lambda: set_snap(canvas_key), sam_side=vision.MAX_ZOOM_SIDE, native_size=native_size,
                  color_pick=color_pick,
                  sam=None if canvas_tool != 'SAM 3' or sam_prompt is None else {
                      key: sam_prompt.get(key) for key in ('scope', 'points', 'window', 'preview', 'snap', 'cost')},
                  threshold_pick=None if canvas_tool != 'Threshold' or threshold_pick is None else {
                      key: threshold_pick.get(key) for key in ('scope', 'intent', 'preview')},
                  zoom_active=zoom_box is not None,
                  can_undo=bool(st.session_state['history'].get(history_key)),
                  can_redo=bool(st.session_state['redo'].get(history_key)),
                  zoom_selected=canvas_tool == 'Zoom region',
                  zoom_disabled=bool(crop))

    def place_cv(mask, event):
        """CV base tool placement: creates a new object by default; Shift adds to selected, Alt cuts from it."""
        if event.get('add') or event.get('cut'):
            if active is None:
                raise ValueError('Select an object first. Shift adds to it and Alt cuts from it.')
            commit(vision.apply_mask(state, mask, class_id, active, subtract=bool(event.get('cut')),
                                     zoom_box=zoom_box), select=active)
        new = vision.apply_mask(state, mask, class_id, zoom_box=zoom_box)
        commit(new, select=new['objects'][-1]['id'])

    def place_draw(mask, event):
        """Draw & edit placement (Issue 9): builds on the selected object by default (Alt cuts); new only if none selected."""
        if event.get('cut'):
            if active is None:
                raise ValueError('Select an object first. Alt cuts from it.')
            commit(vision.apply_mask(state, mask, class_id, active, subtract=True, zoom_box=zoom_box), select=active)
        if active is not None:
            commit(vision.apply_mask(state, mask, class_id, active, zoom_box=zoom_box), select=active)
        new = vision.apply_mask(state, mask, class_id, zoom_box=zoom_box)
        commit(new, select=new['objects'][-1]['id'])

    def handle(event):
        kind = event['tool']
        if event.get('revision', item['revision']) != item['revision']:
            raise ValueError('The image changed since this view was drawn. Repeat the edit on the updated image.')
        if kind == 'History':
            if event.get('action') == 'undo' and st.session_state['history'].get(history_key):
                commit(st.session_state['history'][history_key][-1], restore_from='history')
            elif event.get('action') == 'redo' and st.session_state['redo'].get(history_key):
                commit(st.session_state['redo'][history_key][-1], restore_from='redo')
            elif event.get('action') == 'zoom' and not crop:
                if zoom_box is not None:
                    exit_zoom(True)
                elif reduced_overview:
                    st.session_state['edit_tool'] = None
                    st.session_state['zoom_pick'] = False
                else:
                    st.session_state['zoom_pick'] = not st.session_state.get('zoom_pick', False)
                    st.session_state['edit_tool'] = None
                st.rerun()
            elif event.get('action') == 'exit_zoom':
                if zoom_box is not None or zoom_pick:
                    exit_zoom(False)
                    st.rerun()
            elif event.get('action') == 'measure':
                chosen = event.get('measure')
                if chosen in MEASURES and st.session_state.get('threshold_measure') != chosen:
                    st.session_state['threshold_measure'] = chosen
                    reset_threshold()
                    st.rerun()
            return
        if event.get('view_key', view_key) != view_key or kind != canvas_tool:
            return
        if kind in ('Open detail', 'Zoom region'):
            points = np.asarray(event['points'], dtype=float)
            native_image, native_state = image, state
            if scale < 1:
                native_image, native_state = native_annotation(project, item)
                ratio = np.array([native_state['width'] / state['width'], native_state['height'] / state['height']])
                if kind == 'Zoom region' and not event.get('native'):
                    x1, y1, x2, y2 = vision.zoom_box(image, points, max(image.shape[:2]))
                    start = np.rint(np.array([x1, y1]) * ratio)
                    stop = np.rint(np.array([x2, y2]) * ratio) - 1
                    forward = points[-1] >= points[0]
                    points = [np.where(forward, start, stop), np.where(forward, stop, start)]
                elif kind == 'Open detail':
                    points *= ratio
            if kind == 'Open detail':
                box = vision.centered_box(native_image, points[0])
                hit = vision.object_at(native_state, points[0])
                if hit or tool == 'Select':
                    select(hit)
            else:
                side_limit = max(native_image.shape[:2]) if event.get('extended') else vision.MAX_ZOOM_SIDE
                box = vision.zoom_box(native_image, points, side_limit)

            def measure(candidate):
                x1, y1, x2, y2 = candidate
                overlay, zpaths = region_labels(native_state, color_items, candidate)
                zshapes = [{'color': colors[o['class_id']], 'selected': False, 'paths': path}
                           for o, path in zip(native_state['objects'], zpaths)]
                return payload_bytes({'image': data_url(native_image[y1:y2, x1:x2]), 'overlay': overlay,
                                      'shapes': zshapes})

            forward = None if kind == 'Open detail' else np.asarray(points[-1]) >= points[0]
            requested = box
            box = fit_display_box(box, forward, message_budget() - 4096, measure)
            if box != requested:
                ui.flash('annotate', 'Zoom region fitted to the server display limit.')
            if scale < 1:
                native_state['image'] = project.write_working(native_image)
                try:
                    project.save(selected, native_state, item['revision'])
                except Exception:
                    (project.root / native_state['image']).unlink(missing_ok=True)
                    raise
                st.session_state['history'].setdefault(history_key, []).append(state)
                st.session_state['redo'][history_key] = []
            st.session_state['zoom_regions'][history_key] = box
            st.session_state['zoom_pick'] = False
            if cv_mode == 'Smart box' and edit_tool is None:
                st.session_state['auto_smart_box'] = True
            st.rerun()
        if kind == 'SAM 3':
            sam_event(event)
            return
        if kind == 'Threshold' and event.get('action'):
            pick = st.session_state.get('threshold_pick')
            if pick is None or event.get('scope') != pick['scope']:
                return
            if event['action'] == 'clear':
                st.session_state.pop('threshold_pick', None)
                st.rerun()
            else:
                save_pending_preview(event['action'])
            return
        if kind == 'Color picker' and event.get('action'):
            if event['action'] == 'clear':
                st.session_state.pop('color_pick', None)
                st.rerun()
            else:
                save_pending_preview()
            return
        point = vision.clip(view_image, event['points'])[0]
        if kind == 'Select':
            select(vision.object_at(state, to_full_point(point)))
            st.rerun()
        elif kind == 'Color picker':
            if color_pick is None or event.get('scope') != base_scope:
                return
            samples = st.session_state['color_pick']
            if event.get('add'):
                if samples['foreground'] is None:
                    raise ValueError('Click inside the region before sampling the surrounding color.')
                samples['background'] = tuple(map(int, point))
            else:
                samples['foreground'] = tuple(map(int, point))
            st.rerun()
        elif kind == 'Fine color':
            tol = float(st.session_state.get('fine_color_tolerance', 8.0))
            excluded = None if event.get('cut') else _taken_view(False)
            mask = vision.color_region(view_image, point, tol, None, excluded)
            if mask is None or not mask.any():
                raise ValueError('Click an unlabeled pixel in the discolored patch.')
            place_draw(to_full_mask(mask), event)
        elif kind == 'Threshold':
            full_pt = to_full_point(point)
            hit = vision.object_at(state, full_pt)
            if hit and not (event.get('add') or event.get('cut')):
                st.session_state.pop('threshold_pick', None)
                select(hit)
                st.rerun()
            cut_val = int(event.get('cutoff', cutoff))
            if (event.get('add') and active is not None and
                    decode_mask(objects[active]['mask'])[int(full_pt[1]), int(full_pt[0])]):
                st.session_state.pop('threshold_pick', None)
                border_reach = int(st.session_state.get('threshold_border_reach', 15))
                commit(vision.add_threshold_border(
                    state, image, active, cut_val, darker=darker, reach=border_reach, channel=channel,
                    flash=flash, max_hole_percent=limit, box=zoom_box),
                    select=active, message='Added thresholded border to the selected object.')
            if (event.get('add') or event.get('cut')) and active is None:
                raise ValueError('Select an object first. Shift adds to it and Alt cuts from it.')
            is_cut = bool(event.get('cut'))
            taken_view = _taken_view(is_cut)
            raw_mask = vision.region_at(view_image, point, cut_val, darker, taken_view, channel)
            if raw_mask is None:
                raise ValueError('Click a highlighted region, or move the threshold.')
            intent = 'add' if event.get('add') else ('cut' if is_cut else 'new')
            st.session_state['threshold_pick'] = _build_threshold_pick(raw_mask, intent, is_cut=is_cut)
            st.rerun()
        elif kind == 'Smart box':
            if zoom_box is not None and len(event['points']) < 2:
                full_mask = vision.box_zoom_object(image, zoom_box)
            else:
                full_mask = to_full_mask(vision.box_object(view_image, event['points']))
            if st.session_state.get('smart_box_clear_dust', False):
                full_mask = vision.remove_dust(full_mask, st.session_state.get('dust_limit', 5.0))
            place_cv(full_mask, event)
        elif kind == 'Flash fill':
            filled, target = vision.flash_fill(state, to_full_point(point), limit)
            commit(filled, select=target)
        elif kind in ('Polygon', 'Rectangle'):
            place_draw(to_full_mask(vision.selection(view_image, event)), event)
        elif kind == 'Brush':
            place_draw(to_full_mask(vision.selection(view_image, event)), event)
        elif kind == 'Eraser':
            commit(vision.erase(state, to_full_mask(vision.selection(view_image, event)), active))
        elif kind == 'Crop':
            ys, xs = vision.selection(image, event).nonzero()
            st.session_state['crop_done'] = True
            st.session_state['zoom_regions'].pop(history_key, None)
            commit(vision.transform(project, state, 'Crop',
                                    [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]))

    event = result.operation if result is not None else None
    if event and event['id'] != st.session_state['processed']:
        st.session_state['processed'] = event['id']
        try:
            handle(event)
        except (ValueError, OSError, RuntimeError, cv2.error) as exc:
            st.error(str(exc), icon=':material/error:')

    if zoom_box is not None and not crop:
        with st.container(border=True):
            with st.container(horizontal=True, vertical_alignment='center', gap='small'):
                st.markdown(f':material/zoom_in: **Zoom region** ({view_width} × {view_height} px at '
                            f'{zoom_box[0]}, {zoom_box[1]}) · edits save directly to the full image')
                st.space('stretch')
                st.button('New zoom region', icon=':material/crop_free:', on_click=exit_zoom, args=(True,))
                st.button('Return to full image', type='primary', icon=':material/zoom_out_map:',
                          on_click=exit_zoom, args=(False,))

    with st.container(horizontal=True, vertical_alignment='center', gap='small'):
        ui.status_badge(state)
        if state['negative']:
            st.caption(':material/hide_image: Marked as having no objects. Drawing a label clears this.',
                       width='content')
        else:
            st.caption(workflow.status_of(state)['description'], width='content')
        if not state['negative'] and not state['objects'] and state['status'] in workflow.TO_LABEL:
            if st.button('Mark as no objects', icon=':material/hide_image:'):
                commit(workflow.mark_no_objects(state))
        if state['status'] in workflow.TO_REVIEW:
            if st.button('Open in Review', icon=':material/fact_check:'):
                st.session_state['review_image'] = selected
                ui.go('review')
    st.caption(f':material/cloud_done: All changes saved · revision {item["revision"]}. Drawings in progress '
               'save when completed. Undo history lasts for this browser session.')
