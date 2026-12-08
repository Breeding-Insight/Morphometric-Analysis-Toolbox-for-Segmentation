import copy
import io
import json
import zipfile
import numpy as np
import pytest
from PIL import Image
from regionlab.project import Project, decode_mask
from regionlab.vision import apply_mask, transform, selection
from regionlab.export import export_dataset, assign_splits, rle


def make_project(tmp_path):
    project=Project(tmp_path/'project', create=True)
    image=np.zeros((24,32,3),dtype='uint8')
    image[4:16,5:20]=200
    out=io.BytesIO()
    Image.fromarray(image).save(out,format='PNG')
    assert project.import_image('leaf.png',out.getvalue())
    assert not project.import_image('duplicate.png',out.getvalue())
    return project


def test_persistence_and_concurrent_save(tmp_path):
    project=make_project(tmp_path)
    item=project.images()[0]
    mask=np.zeros((24,32),bool)
    mask[4:16,5:20]=True
    changed=apply_mask(item['state'],mask,1)
    project.save(item['id'],changed,0)
    reopened=Project(project.root).images()[0]
    assert np.array_equal(decode_mask(reopened['state']['objects'][0]['mask']),mask)
    with pytest.raises(ValueError,match='another session'):
        project.save(item['id'],changed,0)


def test_transform_alignment_and_crop(tmp_path):
    project=make_project(tmp_path)
    state=project.images()[0]['state']
    mask=(project.array(state)[:,:,0]>0)
    state=apply_mask(state,mask,1)
    for kind in ('Rotate left','Rotate right','Flip horizontal'):
        moved=transform(project,state,kind)
        assert np.array_equal(project.array(moved)[:,:,0]>0,decode_mask(moved['objects'][0]['mask']))
    cropped=transform(project,state,'Crop',[4,3,24,20])
    assert (cropped['width'],cropped['height'])==(20,17)
    assert np.array_equal(project.array(cropped)[:,:,0]>0,decode_mask(cropped['objects'][0]['mask']))


def test_reviewed_negative_and_multi_object_export(tmp_path):
    project=make_project(tmp_path)
    item=project.images()[0]
    mask=np.zeros((24,32),bool)
    mask[2:6,2:6]=True
    state=apply_mask(item['state'],mask,1)
    state=apply_mask(state,np.roll(mask,12,axis=1),1)
    state['status']='approved'
    project.save(item['id'],state,0)
    path,manifest=export_dataset(project,'COCO segmentation',(100,0,0))
    with zipfile.ZipFile(path) as z:
        annotations=json.loads(z.read('annotations/instances_train.json'))
        assert len(annotations['annotations'])==2
        assert manifest['images'][0]['revision']==1
    state['objects']=[]
    with pytest.raises(ValueError,match='negative'):
        project.save(item['id'],state,1)
    state['negative']=True
    project.save(item['id'],state,1)
    path,_=export_dataset(project,'YOLO detection',(100,0,0))
    with zipfile.ZipFile(path) as z:
        assert z.read(f'labels/train/{item["id"]}.txt')==b''


def test_groups_frozen_and_rle_roundtrip():
    images=[{'state':{'group':g}} for g in ('a','a','b','c')]
    assignments,_=assign_splits(images,(70,20,10),42)
    extended=images+[{'state':{'group':'d'}}]
    after,_=assign_splits(extended,(70,20,10),123,assignments)
    assert all(after[g]==s for g,s in assignments.items())
    mask=np.ones((9,8),bool)
    mask[2:5,3:6]=False
    encoded=rle(mask)
    pixels=np.concatenate([np.full(n,index%2) for index,n in enumerate(encoded['counts'])])
    assert np.array_equal(pixels.reshape(mask.shape,order='F'),mask)


def test_yolo_rejects_lossy_objects(tmp_path):
    project=make_project(tmp_path)
    item=project.images()[0]
    mask=np.ones((24,32),bool)
    mask[3:8,3:8]=False
    state=apply_mask(item['state'],mask,1)
    state['status']='approved'
    project.save(item['id'],state,0)
    with pytest.raises(ValueError,match='holes'):
        export_dataset(project,'YOLO segmentation')
    assert not list((project.root/'exports').glob('*.partial'))
    assert not list((project.root/'exports').glob('*.zip'))


def test_polygon_and_erase(tmp_path):
    project=make_project(tmp_path)
    state=project.images()[0]['state']
    mask=selection(project.array(state),{'tool':'Polygon','points':[[2,2],[15,2],[15,15]]})
    state=apply_mask(state,mask,1)
    small=np.zeros(mask.shape,bool)
    small[2:4,2:4]=True
    changed=apply_mask(state,small,1,state['objects'][0]['id'],True)
    assert not decode_mask(changed['objects'][0]['mask'])[2:4,2:4].any()


def test_find_projects_and_summary_are_read_only(tmp_path):
    from regionlab.project import Project, find_projects, summary
    first = Project(tmp_path / 'a', create=True)
    Project(tmp_path / 'group' / 'b', create=True)
    (tmp_path / 'group' / 'notes').mkdir()
    assert find_projects(tmp_path) == [(tmp_path / 'a').resolve(), (tmp_path / 'group' / 'b').resolve()]
    assert find_projects(tmp_path / 'a') == [(tmp_path / 'a').resolve()]
    assert find_projects(tmp_path / 'missing') == []
    database = first.root / 'project.sqlite3'
    before = database.read_bytes(), database.stat().st_mtime_ns
    info = summary(first.root)
    assert info['images'] == 0 and info['approved'] == 0
    assert (database.read_bytes(), database.stat().st_mtime_ns) == before


def png_bytes(array):
    out = io.BytesIO()
    Image.fromarray(array).save(out, format='PNG')
    return out.getvalue()


def test_large_images_get_a_shrunken_working_copy_and_keep_the_original(tmp_path):
    from regionlab.project import working_size
    project = Project(tmp_path / 'project', create=True)
    assert project.max_megapixels() == 16
    project.set_max_megapixels(0.01)  # 10,000 pixels
    big = np.random.default_rng(0).integers(0, 256, (160, 200, 3), dtype=np.uint8)
    content = png_bytes(big)
    state = project.import_image('big.png', content)
    assert state['scale'] < 1 and (state['source_width'], state['source_height']) == (200, 160)
    assert (state['width'], state['height']) == working_size(200, 160, state['scale']) == (112, 89)
    item = project.images()[0]
    assert (project.root / item['original']).read_bytes() == content
    assert project.array(state).shape == (89, 112, 3)
    small = project.import_image('small.png', png_bytes(big[:80, :100].copy()))  # 8,000 pixels fit
    assert small['scale'] == 1 and (small['width'], small['height']) == (100, 80)
    assert Project(project.root).max_megapixels() == 0.01
    for bad in (0, 49, True, '5'):
        with pytest.raises(ValueError, match='megapixels'):
            project.set_max_megapixels(bad)
    # Legacy reduced masks export alongside the full-resolution image.
    mask = np.zeros((89, 112), bool)
    mask[10:30, 10:40] = True
    approved = dict(apply_mask(state, mask, 1), status='approved')
    project.save(item['id'], approved, item['revision'])
    release, manifest = export_dataset(project, 'PNG masks', (100, 0, 0))
    entry = manifest['images'][0]
    assert (entry['import_scale'], entry['source_width'], entry['source_height']) == (state['scale'], 200, 160)
    assert (entry['width'], entry['height'], entry['scale']) == (200, 160, 1)
    with zipfile.ZipFile(release) as archive:
        pixels = np.asarray(Image.open(io.BytesIO(archive.read(f"images/train/{item['id']}.png"))))
        np.testing.assert_array_equal(pixels, big)
        oid = approved['objects'][0]['id']
        saved = Image.open(io.BytesIO(archive.read(f"masks/train/{item['id']}/{oid}.png")))
        np.testing.assert_array_equal(np.asarray(saved) > 0, Image.fromarray(mask).resize((200, 160),
                                      Image.Resampling.NEAREST))
    assert project.images()[0]['state'] == approved


def test_images_over_the_pixel_limit_are_reported_not_crashing(tmp_path, monkeypatch):
    import regionlab.project as module
    project = Project(tmp_path / 'project', create=True)
    content = png_bytes(np.zeros((32, 40, 3), np.uint8))
    monkeypatch.setattr(module, 'MAX_SOURCE_PIXELS', 1000)
    with pytest.raises(ValueError, match='megapixel limit'):
        project.import_image('big.png', content)
    monkeypatch.setattr(module, 'MAX_SOURCE_PIXELS', 2_000_000_000)
    monkeypatch.setattr(Image, 'MAX_IMAGE_PIXELS', 100)  # Pillow refuses at open, over twice its limit
    with pytest.raises(ValueError, match='megapixel limit'):
        project.import_image('big.png', content)
    assert not project.images()


def test_delete_images_removes_rows_revisions_and_project_files_only(tmp_path):
    project=make_project(tmp_path)
    source=tmp_path/'source.png'
    source.write_bytes(png_bytes(np.full((20,30,3),90,np.uint8)))
    assert project.import_image(source.name,source.read_bytes())
    leaf,other=project.images()
    rotated=transform(project,leaf['state'],'Rotate left')  # a second working copy
    project.save(leaf['id'],rotated,leaf['revision'])
    leaf=project.images()[0]
    files=[project.root/leaf['original'],project.root/leaf['state']['image'],
           project.root/project.images()[0]['state']['image']]
    first=project.root/'working'/f"{leaf['id']}.png"
    assert first.exists() and first not in files
    files.append(first)
    with pytest.raises(ValueError,match='another session'):
        project.delete_images({leaf['id']:leaf['revision']-1})
    assert len(project.images())==2
    assert project.delete_images({leaf['id']:leaf['revision']})==[]
    assert [i['id'] for i in project.images()]==[other['id']]
    assert not any(f.exists() for f in files)
    assert (project.root/other['original']).exists() and (project.root/other['state']['image']).exists()
    assert source.exists()
    with project.connect() as db:
        assert db.execute('SELECT count(*) FROM revisions WHERE image_id=?',(leaf['id'],)).fetchone()[0]==0
    with pytest.raises(ValueError,match='another session'):
        project.delete_images({leaf['id']:leaf['revision']})
    image=np.zeros((24,32,3),dtype='uint8')
    image[4:16,5:20]=200
    assert project.import_image('leaf.png',png_bytes(image))  # no longer a duplicate


def test_released_images_cannot_be_deleted(tmp_path):
    project=make_project(tmp_path)
    project.import_image('later.png',png_bytes(np.full((10,10,3),70,np.uint8)))
    item,later=project.images()
    mask=np.zeros((24,32),bool)
    mask[4:16,5:20]=True
    project.save(item['id'],{**apply_mask(item['state'],mask,1),'status':'approved'},item['revision'])
    export_dataset(project,'PNG masks',(100,0,0))
    item=project.images()[0]
    assert project.released_ids()=={item['id']}
    with pytest.raises(ValueError,match='dataset release'):
        project.delete_images({item['id']:item['revision'],later['id']:later['revision']})
    assert len(project.images())==2  # all or nothing
    project.delete_images({later['id']:later['revision']})
    assert [i['id'] for i in project.images()]==[item['id']]


def test_delete_class_preserves_revisions_and_reserves_ids(tmp_path):
    project = make_project(tmp_path)
    with pytest.raises(ValueError, match='at least one'):
        project.delete_class(1)
    project.add_class('leaf', '#abcdef')
    item = project.images()[0]
    state = apply_mask(item['state'], project.array(item['state'])[:, :, 0] > 0, 2)
    state['status'] = 'approved'
    project.save(item['id'], state, 0)
    release, manifest = export_dataset(project, 'PNG masks', (100, 0, 0))
    original_release = release.read_bytes()

    with pytest.raises(ValueError, match='affected images changed'):
        project.delete_class(2, expected={})
    assert project.images()[0]['state'] == state
    assert Project(project.root).delete_class(2, expected={item['id']: 1}) == 1
    updated = Project(project.root).images()[0]
    assert updated['revision'] == 2
    assert updated['state'] == {**state, 'objects': [], 'status': 'in progress', 'negative': False}
    assert release.read_bytes() == original_release
    assert manifest['images'][0]['revision'] == 1
    assert project.released_ids() == {item['id']}
    with pytest.raises(ValueError, match='Approve at least one'):
        export_dataset(project, 'PNG masks')
    with pytest.raises(ValueError, match='already been deleted'):
        project.delete_class(2)
    with pytest.raises(ValueError, match='class ID'):
        project.save(item['id'], state, 2)
    project.add_class('leaf', '#abcdef')
    assert [c['id'] for c in project.classes()] == [1, 3]
    with project.connect() as db:
        historical, = db.execute('SELECT state FROM revisions WHERE image_id=? AND revision=1',
                                 (item['id'],)).fetchone()
    assert json.loads(historical) == state
