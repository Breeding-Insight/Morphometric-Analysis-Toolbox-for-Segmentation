from types import SimpleNamespace
import numpy as np
import pytest
from regionlab import assist


def test_validate_checkpoint_checks_config_and_weights(tmp_path):
    with pytest.raises(ValueError, match='Choose a local SAM 3'):
        assist.validate_checkpoint('')
    with pytest.raises(ValueError, match='not found'):
        assist.validate_checkpoint(tmp_path / 'missing')
    folder = tmp_path / 'sam3'
    folder.mkdir()
    assert not assist.has_weights(folder)
    with pytest.raises(ValueError, match='No config.json'):
        assist.validate_checkpoint(folder)
    (folder / 'config.json').write_text('{}')
    with pytest.raises(ValueError, match='No model weight files'):
        assist.validate_checkpoint(folder)
    (folder / 'model.safetensors').write_bytes(b'weights')
    assert assist.has_weights(folder)
    assert assist.validate_checkpoint(folder) == folder.resolve()


def test_select_device_prefers_mps_then_cuda_then_cpu():
    def fake_torch(mps, cuda):
        return SimpleNamespace(
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
            cuda=SimpleNamespace(is_available=lambda: cuda),
        )
    assert assist.select_device(fake_torch(True, True)) == 'mps'
    assert assist.select_device(fake_torch(False, True)) == 'cuda'
    assert assist.select_device(fake_torch(False, False)) == 'cpu'
    assert assist.select_device(fake_torch(True, True), 'cpu') == 'cpu'


class FakeProcessor:
    def __init__(self):
        self.image_calls = 0

    def __call__(self, images=None, input_points=None, input_labels=None, original_sizes=None, return_tensors='pt'):
        if images is not None:
            self.image_calls += 1
            w, h = images.size
            return {'pixel_values': np.zeros((1, 3, h, w), np.float32), 'original_sizes': [[h, w]]}
        return {'input_points': np.asarray(input_points, np.float32),
                'input_labels': np.asarray(input_labels, np.int64),
                'original_sizes': original_sizes}

    def post_process_masks(self, pred_masks, original_sizes, binarize=True):
        return [pred_masks > 0 if binarize else pred_masks]


class FakeModel:
    """Returns squares around the first point: a small and a larger, higher-IoU candidate, or only the larger."""

    def __init__(self):
        self.encode_calls = 0
        self.last_points = self.last_labels = self.last_multimask = None

    def get_image_embeddings(self, pixel_values):
        self.encode_calls += 1
        return pixel_values.shape[2:]  # (H, W)

    def __call__(self, image_embeddings, input_points, input_labels, multimask_output=True):
        h, w = image_embeddings
        self.last_points = input_points[0, 0].astype(int).tolist()
        self.last_labels = input_labels[0, 0].tolist()
        self.last_multimask = multimask_output
        px, py = self.last_points[0]
        small = np.zeros((h, w), np.float32)
        large = np.zeros((h, w), np.float32)
        small[max(0, py - 1):py + 2, max(0, px - 1):px + 2] = 1.0
        large[max(0, py - 4):py + 5, max(0, px - 4):px + 5] = 1.0
        if not multimask_output:
            return SimpleNamespace(pred_masks=large[None, None], iou_scores=np.array([[0.9]], np.float32))
        return SimpleNamespace(pred_masks=np.stack([small, large])[None], iou_scores=np.array([[0.4, 0.92]], np.float32))


def fake_predictor():
    model, processor = FakeModel(), FakeProcessor()
    return assist.Sam3Predictor('/fake/sam3', _model=model, _processor=processor), model, processor


def test_sam3_predictor_caches_embeddings_and_picks_the_best_candidate():
    predictor, model, processor = fake_predictor()
    image = np.zeros((60, 80, 3), np.uint8)

    mask1 = predictor.predict(image, [(20, 30)], cache_key=('img1', None))
    mask2 = predictor.predict(image, [(50, 15)], cache_key=('img1', None))
    assert model.encode_calls == 1 and processor.image_calls == 1
    assert model.last_multimask is True
    assert mask1.shape == (60, 80) and mask1[26:35, 16:25].all() and mask1.sum() == 81
    assert mask2[11:20, 46:55].all()

    # A different cache key encodes the image again.
    predictor.predict(image, [(20, 30)], cache_key=('img1', (10, 10, 80, 60)))
    assert model.encode_calls == 2


def test_sam3_predictor_sends_include_and_exclude_points_as_one_mask():
    predictor, model, _ = fake_predictor()
    image = np.zeros((60, 80, 3), np.uint8)
    mask = predictor.predict(image, [(20, 30), (90, -5)], [1, 0])
    assert model.last_points == [[20, 30], [79, 0]]  # points are clipped to the image
    assert model.last_labels == [1, 0]
    assert model.last_multimask is False
    assert mask.sum() == 81  # the raw mask: overlap with existing objects is resolved when saving
    with pytest.raises(ValueError, match='Click the object first'):
        predictor.predict(image, [(20, 30)], [0])
    with pytest.raises(ValueError, match='include or exclude label'):
        predictor.predict(image, [(20, 30), (40, 40)], [1])


def test_add_point_sets_a_window_on_large_images_and_checks_points():
    small = np.zeros((60, 80, 3), np.uint8)
    prompt = assist.add_point(assist.new_prompt(['view', 1]), small, (20.7, 30.2))
    assert prompt == {'scope': ['view', 1], 'points': [[20, 30, 1]], 'window': None}
    prompt = assist.add_point(prompt, small, (70, 50), include=False)
    assert prompt['points'] == [[20, 30, 1], [70, 50, 0]] and prompt['window'] is None

    with pytest.raises(ValueError, match='Click the object first'):
        assist.add_point(assist.new_prompt(['view', 1]), small, (5, 5), include=False)

    large = np.zeros((300, 400, 3), np.uint8)
    prompt = assist.add_point(assist.new_prompt(['view', 1]), large, (390, 10), max_side=100)
    assert prompt['window'] == [300, 0, 400, 100]  # centered on the point, then kept inside the image
    prompt = assist.add_point(prompt, large, (310, 90), include=False, max_side=100)
    assert len(prompt['points']) == 2
    with pytest.raises(ValueError, match='inside the dashed SAM 3 window'):
        assist.add_point(prompt, large, (299, 50), max_side=100)

    prompt = assist.remove_point(prompt)
    assert prompt['points'] == [[390, 10, 1]] and prompt['window'] == [300, 0, 400, 100]
    prompt = assist.remove_point(prompt)
    assert prompt['points'] == [] and prompt['window'] is None


def test_predict_prompt_maps_the_window_back_to_the_full_image():
    predictor, model, _ = fake_predictor()
    image = np.zeros((300, 400, 3), np.uint8)
    prompt = assist.add_point(assist.new_prompt(['view', 1]), image, (350, 200), max_side=100)
    assert prompt['window'] == [300, 150, 400, 250]
    mask = predictor.predict_prompt(image, prompt, cache_key=('img',))
    assert model.last_points == [[50, 50]]  # in window coordinates
    assert mask.shape == (300, 400) and mask[196:205, 346:355].all() and mask.sum() == 81
    # Each window has its own image embedding.
    other = assist.add_point(assist.new_prompt(['view', 1]), image, (50, 50), max_side=100)
    predictor.predict_prompt(image, other, cache_key=('img',))
    assert model.encode_calls == 2
    with pytest.raises(ValueError, match='Click the object first'):
        predictor.predict_prompt(image, assist.new_prompt(['view', 1]))


def test_expanded_zoom_encodes_all_pixels_and_keeps_prompts_in_crop_coordinates():
    image = np.zeros((83, 1171, 3), np.uint8)
    image[-1, -1] = [19, 55, 142]
    side = assist.encoder_side(*image.shape[:2])

    class NativeProcessor(FakeProcessor):
        def __call__(self, images=None, **kwargs):
            if images is not None:
                assert kwargs.pop('do_resize') is False
                padded = np.asarray(images)
                assert padded.shape[:2] == (1176, 1176)
                np.testing.assert_array_equal(padded[:83, :1171], image)
            return super().__call__(images=images, **kwargs)

    model = FakeModel()
    predictor = assist.Sam3Predictor('/fake/sam3', native_side=side, _model=model, _processor=NativeProcessor())
    prompt = assist.add_point(assist.new_prompt('zoom'), image, (1168, 78), max_side=None)
    prompt = assist.add_point(prompt, image, (2, 2), include=False, max_side=None)
    assert prompt['window'] is None
    mask = predictor.predict_prompt(image, prompt)
    assert model.last_points == [[1168, 78], [2, 2]] and model.last_labels == [1, 0]
    assert mask.shape == (83, 1171) and mask[78, 1168] and not mask[2, 2]


def test_sam3_predictor_reconfigures_grid_in_memory_without_reloading():
    class FakeRope:
        def __init__(self, config, end_x, end_y, scale=1.0):
            self.end_x, self.end_y, self.scale = end_x, end_y, scale
            self.device = None

        def to(self, device=None):
            self.device = device
            return self

    class ReconfigurableModel(FakeModel):
        def __init__(self):
            super().__init__()
            self.backbone_feature_sizes = [[288, 288], [144, 144], [72, 72]]
            self.prompt_encoder = SimpleNamespace(image_embedding_size=(72, 72), mask_input_size=(288, 288),
                                                  input_image_size=1008)
            backbone_cfg = SimpleNamespace(window_size=24)
            self.global_layer = SimpleNamespace(window_size=0, rotary_emb=FakeRope(backbone_cfg, 72, 72, 24 / 72))
            self.window_layer = SimpleNamespace(window_size=24, rotary_emb=FakeRope(backbone_cfg, 24, 24, 1.0))
            self.vision_encoder = SimpleNamespace(
                backbone=SimpleNamespace(config=backbone_cfg, layers=[self.window_layer, self.global_layer]))
            self.config = SimpleNamespace(
                vision_config=SimpleNamespace(image_size=1008, backbone_feature_sizes=self.backbone_feature_sizes),
                prompt_encoder_config=SimpleNamespace(image_size=1008, patch_size=14),
            )

    class PaddedProcessor(FakeProcessor):
        def __init__(self):
            super().__init__()
            self.target_size = 1008

        def __call__(self, images=None, do_resize=True, **kwargs):
            return super().__call__(images=images, **kwargs)

    model = ReconfigurableModel()
    processor = PaddedProcessor()
    predictor = assist.Sam3Predictor('/fake/sam3', device='cpu', _model=model, _processor=processor)

    # First run at a smaller zoom grid (560 = 40 * 14).
    predictor.set_native_side(560)
    assert model.prompt_encoder.image_embedding_size == (40, 40)
    assert model.prompt_encoder.input_image_size == 560
    assert model.backbone_feature_sizes == [[160, 160], [80, 80], [40, 40]]
    assert (model.global_layer.rotary_emb.end_x, model.global_layer.rotary_emb.end_y) == (40, 40)
    assert model.global_layer.rotary_emb.device == 'cpu'
    assert (model.window_layer.rotary_emb.end_x, model.window_layer.rotary_emb.end_y) == (24, 24)
    assert processor.target_size == 560

    small = np.zeros((120, 200, 3), np.uint8)
    mask_small = predictor.predict(small, [(30, 40)], cache_key=('z1',))
    assert mask_small.shape == (120, 200) and mask_small[40, 30] and model.encode_calls == 1

    # Switch to an expanded zoom grid (1176 = 84 * 14) on the exact same model instance.
    predictor.set_native_side(1176)
    assert model.prompt_encoder.image_embedding_size == (84, 84)
    assert (model.global_layer.rotary_emb.end_x, model.global_layer.rotary_emb.end_y) == (84, 84)
    assert processor.target_size == 1176
    assert predictor._cache is None

    # Switch back to full-image default mode (None -> 1008).
    predictor.set_native_side(None)
    assert model.prompt_encoder.image_embedding_size == (72, 72)
    assert processor.target_size == 1008
    mask_full = predictor.predict(small, [(30, 40)], cache_key=('full',))
    assert mask_full.shape == (120, 200) and mask_full[40, 30]
