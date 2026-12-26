"""Platform-independent directory and path helpers."""

from __future__ import annotations

import sys
from pathlib import Path
from platformdirs import user_cache_dir, user_config_dir, user_data_dir, user_log_dir

from .constants import APP_NAME


def get_app_root() -> Path:
    """Return the root directory of the application (supports PyInstaller)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    # src/livedub/paths.py -> project root
    return Path(__file__).resolve().parents[2]


def get_bin_dir() -> Path:
    """Return the bin/ directory where Windows libmpv-2.dll resides."""
    return get_app_root() / "bin"


def get_resources_dir() -> Path:
    """Return the resources/ directory."""
    return get_app_root() / "resources"


class AppPaths:
    """Resolved application directories using platformdirs."""

    def __init__(self, config_override: Path | None = None) -> None:
        self._config_override = config_override

    @property
    def config_dir(self) -> Path:
        if self._config_override is not None:
            self._config_override.parent.mkdir(parents=True, exist_ok=True)
            return self._config_override.parent
        p = Path(user_config_dir(APP_NAME, appauthor=False))
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def config_file(self) -> Path:
        if self._config_override is not None:
            self._config_override.parent.mkdir(parents=True, exist_ok=True)
            return self._config_override
        return self.config_dir / "config.json"

    @property
    def data_dir(self) -> Path:
        p = Path(user_data_dir(APP_NAME, appauthor=False))
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def models_dir(self) -> Path:
        p = self.data_dir / "models"
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def cache_dir(self) -> Path:
        p = Path(user_cache_dir(APP_NAME, appauthor=False))
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def logs_dir(self) -> Path:
        p = Path(user_log_dir(APP_NAME, appauthor=False))
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def resume_file(self) -> Path:
        return self.data_dir / "resume_positions.json"

    @property
    def recent_file(self) -> Path:
        return self.data_dir / "recent_files.json"

    @staticmethod
    def default_screenshot_dir() -> Path:
        pics = Path.home() / "Pictures" / "KovencePlayer"
        return pics


def migrate_legacy_appdata(paths: AppPaths) -> None:
    """One-time migration from legacy 'LiveDub Player' directories to 'Kovence Player'."""
    import logging
    import shutil
    import sys

    if paths._config_override is not None:
        return

    log = logging.getLogger(__name__)
    legacy_cfg = Path(user_config_dir("LiveDub Player", appauthor=False)) / "config.json"
    if legacy_cfg.exists() and not paths.config_file.exists():
        try:
            paths.config_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(legacy_cfg, paths.config_file)
        except Exception as exc:
            log.debug("Legacy config migration skipped: %s", exc)

    legacy_models = Path(user_data_dir("LiveDub Player", appauthor=False)) / "models"
    if legacy_models.exists() and not any(paths.models_dir.iterdir()):
        try:
            for child in legacy_models.iterdir():
                dst = paths.models_dir / child.name
                if dst.exists():
                    continue
                if sys.platform.startswith("win"):
                    if child.is_dir():
                        shutil.copytree(child, dst, dirs_exist_ok=True)
                    else:
                        shutil.copy2(child, dst)
                else:
                    try:
                        dst.symlink_to(child)
                    except OSError:
                        if child.is_dir():
                            shutil.copytree(child, dst, dirs_exist_ok=True)
                        else:
                            shutil.copy2(child, dst)
        except Exception as exc:
            log.debug("Legacy model migration skipped: %s", exc)
