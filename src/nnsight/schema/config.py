from __future__ import annotations

import os
import sys
from importlib.resources import files
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, PrivateAttr


class ApiConfig(BaseModel):
    """Settings for talking to the NDIF service (``CONFIG.API``)."""

    #: Base URL of the NDIF API. Overridden by the ``NDIF_HOST`` env var.
    HOST: str = "https://api.ndif.us"
    #: NDIF API key for remote requests. Set via ``NDIF_API_KEY`` (or a Colab
    #: secret of that name), or persisted with [`Config.set_default_api_key`][nnsight.schema.config.Config.set_default_api_key].
    APIKEY: Optional[str] = None
    #: Whether to zstd-compress the request payload; also tells the server to
    #: compress the result blob it returns.
    COMPRESS: bool = True


class AppConfig(BaseModel):
    """Client-side behavior settings (``CONFIG.APP``)."""

    #: Whether to keep nnsight's own frames in a trace's traceback (they are
    #: stripped otherwise, so the traceback points at the block), and to run
    #: remote jobs verbosely (payload/result sizes, per-status lines). Read when
    #: an exception is raised, so setting it mid-run takes effect. Also enabled by
    #: the ``NNSIGHT_DEBUG`` env var and by ``-v``/``--verbose`` on the command
    #: line.
    DEBUG: bool = False
    #: Whether to show the live status display while a remote job runs.
    REMOTE_LOGGING: bool = True
    #: Whether to mount ``.save()`` on every object so ``value.save()`` works in a
    #: trace. When ``False`` (or if the C extension didn't build), use
    #: ``nnsight.save(value)`` instead. Mounting adds ``.save`` to all objects
    #: process-wide, so anything checking ``hasattr(x, "save")`` will see it.
    PYMOUNT: bool = True
    #: Whether to neutralize glibc ``backtrace()`` at import so a torch C++ error
    #: raised inside an interleaving greenlet propagates as a normal Python
    #: exception instead of segfaulting the process (see
    #: [`nnsight._c.backtrace`][nnsight._c.backtrace]). Only glibc/x86-64 Linux is affected. Turn off
    #: with ``NNSIGHT_DISABLE_CPP_BACKTRACE=0``.
    DISABLE_CPP_BACKTRACE: bool = True


def _read_yaml(path: Any) -> dict:
    # Works for both importlib.resources Traversables and pathlib Paths.
    try:
        text = path.read_text()
    except (FileNotFoundError, OSError):
        return {}
    return yaml.safe_load(text) or {}


def _user_config_path() -> Path:
    override = os.environ.get("NNSIGHT_CONFIG")
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CONFIG_HOME", "~/.config")
    return Path(base).expanduser() / "nnsight" / "config.yaml"


def _colab_userdata(key: str) -> Optional[str]:
    """Best-effort read of a Colab notebook secret; None outside Colab.

    Swallows every error (not-in-Colab, secret missing, access not granted) so a
    non-Colab environment falls through silently.
    """
    try:
        from google.colab import userdata
    except ImportError:
        return None
    try:
        return userdata.get(key) or None
    except Exception:
        return None


def _merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


class Config(BaseModel):
    """The nnsight config, exposed as the module-level singleton [`CONFIG`][nnsight.schema.config.CONFIG].

    Loaded once at import with the precedence shipped defaults < user config file
    < environment. The user file lives at ``$XDG_CONFIG_HOME/nnsight/config.yaml``
    (or ``NNSIGHT_CONFIG`` if set); `save` writes the current values back to
    it. Environment overrides: ``NDIF_HOST``, ``NDIF_API_KEY``, ``NNSIGHT_DEBUG``.
    """

    API: ApiConfig = ApiConfig()
    APP: AppConfig = AppConfig()

    # What the environment and command line overrode at load, as
    # ``{(section, field): (value from the files, override)}``. `save` writes the
    # file value back for these, so a one-off ``NDIF_HOST`` or ``-v`` doesn't
    # become the user file's setting for every later session.
    _overrides: dict = PrivateAttr(default_factory=dict)

    @classmethod
    def load(cls) -> Config:
        # shipped defaults < user file < environment
        data = _read_yaml(files("nnsight") / "config.yaml")

        user_path = _user_config_path()
        if user_path is not None and user_path.exists():
            _merge(data, _read_yaml(user_path))

        config = cls(**data)
        config._from_env()
        config._from_cli()
        return config

    def _from_env(self) -> None:
        # NDIF_API_KEY wins; otherwise fall back to a Colab secret of the same
        # name (leaving any key from the config files in place if neither is set).
        api_key = os.environ.get("NDIF_API_KEY")
        if api_key:
            self._override("API", "APIKEY", api_key)
        elif self.API.APIKEY is None:
            secret = _colab_userdata("NDIF_API_KEY")
            if secret:
                self._override("API", "APIKEY", secret)

        host = os.environ.get("NDIF_HOST")
        if host:
            self._override("API", "HOST", host)

        if os.environ.get("NNSIGHT_DEBUG"):
            self._override("APP", "DEBUG", True)

        # Default-on guard; set NNSIGHT_DISABLE_CPP_BACKTRACE to a falsy value to
        # keep torch's C++ backtrace capture (and the greenlet segfault risk).
        cpp_backtrace = os.environ.get("NNSIGHT_DISABLE_CPP_BACKTRACE")
        if cpp_backtrace is not None:
            disable = cpp_backtrace.strip().lower() not in (
                "0",
                "false",
                "no",
                "off",
                "",
            )
            self._override("APP", "DISABLE_CPP_BACKTRACE", disable)

    def _from_cli(self) -> None:
        # `-v`/`--verbose` on the launching command turns on debug mode (verbose
        # remote logging and full, unfiltered tracebacks).
        if "-v" in sys.argv or "--verbose" in sys.argv:
            self._override("APP", "DEBUG", True)

    def _override(self, section: str, field: str, value: Any) -> None:
        """Set ``section.field`` for this process only, remembering the file value."""
        model = getattr(self, section)
        before = self._overrides.get((section, field), (getattr(model, field),))[0]
        self._overrides[(section, field)] = (before, value)
        setattr(model, field, value)

    def save(self) -> None:
        """Persist the current config to the user config file (created if needed).

        A value the environment or command line set at load (``NDIF_HOST``,
        ``NDIF_API_KEY``, ``NNSIGHT_DEBUG``, ``-v``, ...) is written as the value
        it overrode, unless it has been changed since: those apply to the
        process that saw them, and the file sits below them in precedence.
        """
        data = self.model_dump()
        for (section, field), (before, override) in self._overrides.items():
            if data[section][field] == override:
                data[section][field] = before
        path = _user_config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(data))

    def set_default_api_key(self, api_key: str) -> None:
        """Set the NDIF API key and persist it to the user config file."""
        self.API.APIKEY = api_key
        # Saved even when it equals an NDIF_API_KEY the environment set.
        self._overrides.pop(("API", "APIKEY"), None)
        self.save()


CONFIG = Config.load()
