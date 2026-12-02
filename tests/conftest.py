"""Test-wide: Google Drive state (token, configuration, upload log) and (1.3) the settings files of the tests go to
temporary folders, never to the real per-user folder (%LOCALAPPDATA%\\PlantarPoseAnalysis\\cloud) or the app
folder's settings.json of whoever runs them."""
import os
import tempfile

os.environ.setdefault("PLANTAR_CLOUD_DIR", tempfile.mkdtemp(prefix="ppa_cloud_tests_"))
# 1.3: settings.json / report_settings.json of the tests go to a temporary folder too - a test that loads or saves
# settings without its own path (test_ui_settings_status) rewrote the app folder's settings.json before
os.environ.setdefault("PLANTAR_SETTINGS_DIR", tempfile.mkdtemp(prefix="ppa_settings_tests_"))
