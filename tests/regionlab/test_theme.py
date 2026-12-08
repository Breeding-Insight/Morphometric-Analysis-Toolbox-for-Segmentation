import sys
from pathlib import Path
import toml
from regionlab import cli

CONFIG = Path(__file__).parents[2] / 'src/regionlab/app/.streamlit/config.toml'


def contrast(a, b):
    def luminance(color):
        channels = [int(color.lstrip('#')[n:n+2], 16) / 255 for n in (0, 2, 4)]
        r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    high, low = sorted([luminance(a), luminance(b)], reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_theme_meets_contrast_floors():
    theme = toml.load(CONFIG)['theme']
    sidebar = theme['sidebar']
    assert contrast(theme['textColor'], theme['backgroundColor']) >= 4.5
    assert contrast(theme['textColor'], theme['secondaryBackgroundColor']) >= 4.5
    assert contrast('#FFFFFF', theme['primaryColor']) >= 4.5, 'primary buttons use white text'
    assert contrast(theme['borderColor'], theme['backgroundColor']) >= 3.0
    assert contrast(theme['linkColor'], theme['backgroundColor']) >= 4.5
    for name in ('green', 'violet', 'orange', 'red', 'gray'):
        text = theme.get(f'{name}TextColor', theme[f'{name}Color'])
        assert contrast(text, theme['backgroundColor']) >= 4.5, name
    assert contrast(sidebar['textColor'], sidebar['backgroundColor']) >= 4.5
    assert contrast(sidebar['textColor'], sidebar['secondaryBackgroundColor']) >= 4.5
    assert contrast(sidebar['borderColor'], sidebar['backgroundColor']) >= 3.0
    assert contrast(sidebar['primaryColor'], sidebar['backgroundColor']) >= 3.0


def test_launcher_does_not_override_the_packaged_theme(monkeypatch):
    for key in [k for k in list(__import__('os').environ) if k.startswith('STREAMLIT_THEME_')]:
        monkeypatch.delenv(key)
    calls = []
    monkeypatch.setattr(cli.subprocess, 'call', lambda args, env: calls.append(env) or 0)
    monkeypatch.setattr(sys, 'argv', ['regionlab', 'app', '--headless'])
    assert cli.main() == 0
    assert not [k for k in calls[0] if k.startswith('STREAMLIT_THEME_')]


def test_uploads_accept_large_scans():
    # Import shrinks large images; the upload limit must let 400 MB scans reach it.
    assert toml.load(CONFIG)['server']['maxUploadSize'] >= 1024
