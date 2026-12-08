"""Optional local SAM 3 click-to-segment backend: include/exclude point prompts refined before saving.

ML dependencies (torch, transformers) are imported lazily so the core app and tests stay offline and torch-free.
Models are loaded strictly from local files — never downloaded automatically.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
from . import vision

MAX_SIDE = vision.MAX_ZOOM_SIDE
WEIGHT_PATTERNS = ('*.safetensors', '*.bin', '*.pt', '*.pth')


def has_weights(folder):
    """True when folder contains a local Hugging Face SAM 3 checkpoint (config + weight files)."""
    path = Path(folder).expanduser()
    if not path.is_dir() or not (path / 'config.json').is_file():
        return False
    return any(any(path.glob(pattern)) for pattern in WEIGHT_PATTERNS)


def default_checkpoint():
    """Return a detected local sam3 checkpoint folder, or '' if none is present."""
    candidates = [Path.cwd() / 'sam3', Path(__file__).resolve().parents[2] / 'sam3']
    seen = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if has_weights(resolved):
            return str(resolved)
    return ''


def validate_checkpoint(path):
    """Validate a local SAM 3 checkpoint directory and return its resolved Path."""
    if not path or not str(path).strip():
        raise ValueError('Choose a local SAM 3 checkpoint folder first.')
    folder = Path(str(path)).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f'SAM 3 checkpoint folder not found: {folder}')
    if not (folder / 'config.json').is_file():
        raise ValueError(f'No config.json in {folder}. Finish cloning or choose the local facebook/sam3 folder.')
    if not any(any(folder.glob(pattern)) for pattern in WEIGHT_PATTERNS):
        raise ValueError(f'No model weight files found in {folder}. Ensure Git LFS / checkpoint files finished downloading.')
    return folder


def _import_ml():
    """Import torch and transformers SAM 3 classes on demand."""
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('SAM 3 requires PyTorch and Transformers. Install optional dependencies with: '
                           'pip install -e ".[assist]"') from exc
    try:
        from transformers import Sam3TrackerModel, Sam3TrackerProcessor
    except ImportError as exc:
        raise RuntimeError('SAM 3 requires transformers with Sam3TrackerModel support (>=5.0). '
                           'Install optional dependencies with: pip install -e ".[assist]"') from exc
    return torch, Sam3TrackerModel, Sam3TrackerProcessor


def select_device(torch_module, preferred='auto'):
    """Pick the best local accelerator: Apple Silicon MPS, then CUDA, then CPU."""
    if preferred and preferred != 'auto':
        return preferred
    mps = getattr(getattr(torch_module, 'backends', None), 'mps', None)
    if mps is not None and mps.is_available():
        return 'mps'
    if torch_module.cuda.is_available():
        return 'cuda'
    return 'cpu'


def encoder_side(height, width):
    """Smallest square SAM 3 patch grid covering the zoom at original pixel spacing."""
    patch = 14
    return max(2, (max(height, width) + patch - 1) // patch) * patch


def _tracker_config(model_cls, checkpoint, side):
    config = model_cls.config_class.from_pretrained(checkpoint, local_files_only=True)
    # The facebook/sam3 video checkpoint wraps the interactive tracker configuration.
    if getattr(config, 'tracker_config', None) is not None:
        config = model_cls.config_class(**config.tracker_config)
    grid = side // config.prompt_encoder_config.patch_size
    config.vision_config.image_size = side
    config.prompt_encoder_config.image_size = side
    config.vision_config.backbone_feature_sizes = [[grid * f, grid * f] for f in (4, 2, 1)]
    return config


class Sam3Predictor:
    """Local SAM 3 point-prompt predictor with in-memory grid resizing and a 1-entry image embedding cache."""

    def __init__(self, checkpoint, device='auto', *, native_side=None, _model=None, _processor=None, _torch=None):
        self.native_side = native_side
        self.checkpoint = str(validate_checkpoint(checkpoint)) if _model is None else str(checkpoint)
        if _model is not None and _processor is not None:
            self._torch = _torch
            self.device = device if device != 'auto' else 'cpu'
            self.model = _model
            self.processor = _processor
            self.dtype = getattr(_model, 'dtype', None)
            self._default_side = MAX_SIDE
            self._model_side = native_side or MAX_SIDE
        else:
            torch, model_cls, processor_cls = _import_ml()
            self._torch = torch
            self.device = select_device(torch, device)
            self.processor = processor_cls.from_pretrained(self.checkpoint, local_files_only=True)
            options = {}
            if native_side is not None:
                options['config'] = _tracker_config(model_cls, self.checkpoint, native_side)
                self.processor.target_size = native_side
            self.model = model_cls.from_pretrained(self.checkpoint, local_files_only=True, **options)
            self.model.to(self.device)
            self.model.eval()
            self.dtype = next(self.model.parameters()).dtype
            vision_cfg = getattr(getattr(self.model, 'config', None), 'vision_config', None)
            self._default_side = int(getattr(vision_cfg, 'image_size', MAX_SIDE)) if native_side is None else MAX_SIDE
            self._model_side = int(native_side) if native_side is not None else self._default_side
        self._cache = None  # (cache_key, image_embeddings, original_sizes)

    def clear_cache(self):
        self._cache = None

    def set_native_side(self, native_side):
        """Reconfigure the encoder grid in-memory without reloading model weights from disk."""
        target = self._default_side if native_side is None else int(native_side)
        if target != self._model_side:
            self._configure_grid(target)
            self._model_side = target
            self._cache = None
        if self.native_side != native_side:
            self.native_side = native_side
            self._cache = None
        return self

    def _configure_grid(self, side):
        """Update grid-size-dependent buffers (prompt encoder, feature sizes, ViT global RoPE) in place."""
        config = getattr(self.model, 'config', None)
        prompt_encoder = getattr(self.model, 'prompt_encoder', None)
        patch = int(getattr(getattr(config, 'prompt_encoder_config', None), 'patch_size', 14))
        grid = side // patch
        feature_sizes = [[grid * f, grid * f] for f in (4, 2, 1)]
        if hasattr(self.model, 'backbone_feature_sizes'):
            self.model.backbone_feature_sizes = feature_sizes
        if prompt_encoder is not None:
            prompt_encoder.image_embedding_size = (grid, grid)
            prompt_encoder.mask_input_size = (4 * grid, 4 * grid)
            prompt_encoder.input_image_size = side
        if config is not None:
            if getattr(config, 'vision_config', None) is not None:
                config.vision_config.image_size = side
                config.vision_config.backbone_feature_sizes = feature_sizes
            if getattr(config, 'prompt_encoder_config', None) is not None:
                config.prompt_encoder_config.image_size = side
        backbone = getattr(getattr(self.model, 'vision_encoder', None), 'backbone', None)
        if backbone is not None and hasattr(backbone, 'layers'):
            backbone_cfg = getattr(backbone, 'config', None)
            window = getattr(backbone_cfg, 'window_size', None)
            if backbone_cfg is not None and window:
                for layer in backbone.layers:
                    if getattr(layer, 'window_size', 0) == 0 and hasattr(layer, 'rotary_emb'):
                        rope_cls = type(layer.rotary_emb)
                        rope = rope_cls(backbone_cfg, end_x=grid, end_y=grid, scale=window / grid)
                        if hasattr(rope, 'to'):
                            rope = rope.to(device=self.device)
                        layer.rotary_emb = rope
        if hasattr(self.processor, 'target_size'):
            self.processor.target_size = side

    def _encode(self, image, cache_key):
        cached = self._cache
        if cache_key is not None and cached is not None and cached[0] == cache_key:
            return cached[1], cached[2]
        from PIL import Image
        pil = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert('RGB')
        options = {}
        if self.native_side is not None:
            if max(pil.size) > self.native_side:
                raise ValueError('SAM 3 input is larger than the configured encoder grid.')
            # Pad on the right and bottom so image pixels and prompt coordinates stay aligned.
            padded = Image.new('RGB', (self.native_side, self.native_side), (128, 128, 128))
            padded.paste(pil)
            pil = padded
            options['do_resize'] = False
        encoded = self.processor(images=pil, return_tensors='pt', **options)
        pixel_values = encoded['pixel_values']
        if hasattr(pixel_values, 'to'):
            kwargs = {'device': self.device}
            if self.dtype is not None:
                kwargs['dtype'] = self.dtype
            pixel_values = pixel_values.to(**kwargs)
        original_sizes = encoded['original_sizes']
        if self._torch is not None:
            with self._torch.no_grad():
                embeddings = self.model.get_image_embeddings(pixel_values)
        else:
            embeddings = self.model.get_image_embeddings(pixel_values)
        if cache_key is not None:
            self._cache = (cache_key, embeddings, original_sizes)
        return embeddings, original_sizes

    def predict(self, image, points, labels=None, *, cache_key=None, multimask=None):
        """SAM 3's mask for include (1) and exclude (0) points at (x, y) in image. Returns a boolean (H, W) mask.

        The mask is the model's raw answer: it may overlap existing objects or be empty. One point returns the
        best of SAM's candidate masks; several points return a single mask, as SAM recommends.
        """
        points = vision.clip(image, points).tolist()
        labels = [1] * len(points) if labels is None else [int(v) for v in labels]
        if len(labels) != len(points):
            raise ValueError('Each SAM 3 point needs an include or exclude label.')
        if 1 not in labels:
            raise ValueError('Click the object first. Alt-click then marks background to leave out.')
        if multimask is None:
            multimask = len(points) == 1
        embeddings, original_sizes = self._encode(image, cache_key)
        prompts = self.processor(
            input_points=[[[[float(x), float(y)] for x, y in points]]],
            input_labels=[[labels]],
            original_sizes=original_sizes,
            return_tensors='pt',
        )
        input_points = prompts['input_points']
        input_labels = prompts['input_labels']
        if hasattr(input_points, 'to'):
            kwargs = {'device': self.device}
            if self.dtype is not None:
                kwargs['dtype'] = self.dtype
            input_points = input_points.to(**kwargs)
            input_labels = input_labels.to(device=self.device)
        if self._torch is not None:
            with self._torch.no_grad():
                outputs = self.model(
                    image_embeddings=embeddings,
                    input_points=input_points,
                    input_labels=input_labels,
                    multimask_output=multimask,
                )
        else:
            outputs = self.model(
                image_embeddings=embeddings,
                input_points=input_points,
                input_labels=input_labels,
                multimask_output=multimask,
            )
        pred_masks = outputs.pred_masks.cpu() if hasattr(outputs.pred_masks, 'cpu') else outputs.pred_masks
        post = self.processor.post_process_masks(pred_masks, original_sizes, binarize=True)[0]
        scores = outputs.iou_scores
        if hasattr(scores, 'detach'):
            scores = scores.detach().float().cpu().numpy()
        scores = np.asarray(scores).reshape(-1)
        best = int(np.argmax(scores)) if scores.size else 0
        mask = post[0, best]
        if hasattr(mask, 'cpu'):
            mask = mask.cpu().numpy()
        mask = np.asarray(mask, dtype=bool)
        if self.native_side is not None:
            if mask.shape != (self.native_side, self.native_side):
                raise ValueError(f'SAM 3 returned an unexpected padded mask size {mask.shape}.')
            mask = mask[:image.shape[0], :image.shape[1]].copy()
        if mask.shape != image.shape[:2]:
            raise ValueError(f'SAM 3 returned mask shape {mask.shape}, expected {image.shape[:2]}.')
        return mask

    def predict_prompt(self, image, prompt, cache_key=None):
        """Mask over the whole image for a prompt from add_point, computed inside the prompt's window."""
        window = prompt.get('window')
        points = prompt['points']
        if not points:
            raise ValueError('Click the object first.')
        x1, y1 = (window[0], window[1]) if window else (0, 0)
        crop = image if window is None else image[window[1]:window[3], window[0]:window[2]]
        key = None if cache_key is None else (*cache_key, None if window is None else tuple(window))
        mask = self.predict(crop, [(x - x1, y - y1) for x, y, _ in points], [label for _, _, label in points],
                            cache_key=key)
        return mask if window is None else vision.place_crop(image.shape, mask, window)


def new_prompt(scope):
    """An empty SAM 3 prompt: include/exclude points [x, y, label] and the window SAM sees, in image pixels."""
    return {'scope': scope, 'points': [], 'window': None}


def add_point(prompt, image, point, include=True, max_side=MAX_SIDE):
    """A copy of prompt with one more point. The first point must include the object.

    Images up to max_side are segmented whole. On a larger image the first point fixes a max_side window centered
    on it, and later points must fall inside that window. Pass None to use the whole selected zoom region.
    """
    x, y = (int(v) for v in vision.clip(image, [point])[0])
    window = prompt['window']
    if not prompt['points']:
        if not include:
            raise ValueError('Click the object first. Alt-click then marks background to leave out.')
        if max_side is not None and max(image.shape[:2]) > max_side:
            window = vision.centered_box(image, (x, y), max_side)
    elif window is not None and not (window[0] <= x < window[2] and window[1] <= y < window[3]):
        raise ValueError('Keep points inside the dashed SAM 3 window, or add this object and start another. '
                         'Zoom region chooses a different area.')
    return {**prompt, 'points': [*prompt['points'], [x, y, 1 if include else 0]], 'window': window}


def remove_point(prompt):
    """A copy of prompt without its last point; the window resets once no points remain."""
    points = prompt['points'][:-1]
    return {**prompt, 'points': points, 'window': prompt['window'] if points else None}
