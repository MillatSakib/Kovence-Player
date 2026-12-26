"""Networking helpers: proxy-aware sessions, SSL certifi, and connectivity tests."""

from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import requests

_CA_LOCK = threading.Lock()
_CA_SENTINEL = object()
_CA_CACHED: str | bool | object = _CA_SENTINEL


def get_ca_bundle() -> str | bool:
    """Return custom env CA bundle or certifi bundle when present (fixes Windows SSL)."""
    global _CA_CACHED
    for env_key in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE"):
        env_val = (os.environ.get(env_key) or "").strip()
        if env_val and os.path.isfile(env_val):
            return env_val
    if _CA_CACHED is not _CA_SENTINEL:
        return _CA_CACHED  # type: ignore[return-value]
    with _CA_LOCK:
        if _CA_CACHED is not _CA_SENTINEL:
            return _CA_CACHED  # type: ignore[return-value]
        try:
            import certifi

            ca_path = certifi.where()
            _CA_CACHED = ca_path if (ca_path and os.path.isfile(ca_path)) else True
        except Exception:
            _CA_CACHED = True
        return _CA_CACHED  # type: ignore[return-value]


def create_session(timeout: int = 15) -> requests.Session:
    """Create a requests.Session honoring HTTP(S)_PROXY environment variables."""
    import requests
    from requests.adapters import HTTPAdapter

    class _TimeoutHTTPAdapter(HTTPAdapter):
        def __init__(self, default_timeout: int, *args, **kwargs):
            self._default_timeout = default_timeout
            super().__init__(*args, **kwargs)

        def send(self, request, **kwargs):
            if kwargs.get("timeout") is None:
                kwargs["timeout"] = self._default_timeout
            return super().send(request, **kwargs)

    session = requests.Session()
    session.trust_env = True  # honors HTTP_PROXY, HTTPS_PROXY, NO_PROXY
    adapter = _TimeoutHTTPAdapter(timeout, pool_connections=16, pool_maxsize=16)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    ca = get_ca_bundle()
    session.verify = ca
    session.headers.update({"User-Agent": "LiveDubPlayer/1.0"})
    return session


def check_internet(url: str = "https://huggingface.co", timeout: float = 4.0) -> tuple[bool, str]:
    """Quick connectivity check for Diagnostics."""
    try:
        with create_session() as sess:
            with sess.head(url, timeout=timeout, allow_redirects=True) as resp:
                return True, f"HTTP {resp.status_code}"
    except Exception as exc:
        return False, str(exc)


def apply_ssl_env_for_windows() -> None:
    """Ensure SSL_CERT_FILE is set if certifi is present (helps aiohttp/edge-tts on Windows)."""
    if not os.environ.get("SSL_CERT_FILE"):
        ca = get_ca_bundle()
        if isinstance(ca, str):
            os.environ["SSL_CERT_FILE"] = ca
