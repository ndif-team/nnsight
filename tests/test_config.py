"""Config loading precedence, Colab userdata fallback, and set_default_api_key."""

import sys
import types

import pytest
import yaml

from nnsight.schema.config import Config


@pytest.fixture(autouse=True)
def isolate_user_config(monkeypatch, tmp_path):
    """Point NNSIGHT_CONFIG at a path that doesn't exist.

    Without this, `Config.load()` reads the developer's real
    ~/.config/nnsight/config.yaml, and any key it sets there (an APIKEY, say)
    silently decides these assertions. Tests that want a user file on disk set
    NNSIGHT_CONFIG themselves, which overrides this.
    """
    monkeypatch.setenv("NNSIGHT_CONFIG", str(tmp_path / "absent" / "config.yaml"))


class TestEnvOverrides:
    def test_env_api_key_and_host(self, monkeypatch):
        monkeypatch.setenv("NDIF_API_KEY", "env-key")
        monkeypatch.setenv("NDIF_HOST", "http://env-host")
        config = Config.load()
        assert config.API.APIKEY == "env-key"
        assert config.API.HOST == "http://env-host"

    def test_env_debug(self, monkeypatch):
        monkeypatch.setenv("NNSIGHT_DEBUG", "1")
        assert Config.load().APP.DEBUG is True

    def test_user_file_layers_over_defaults(self, monkeypatch, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump({"API": {"HOST": "http://file-host"}}))
        monkeypatch.setenv("NNSIGHT_CONFIG", str(path))
        monkeypatch.delenv("NDIF_HOST", raising=False)
        assert Config.load().API.HOST == "http://file-host"

    def test_env_wins_over_user_file(self, monkeypatch, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump({"API": {"HOST": "http://file-host"}}))
        monkeypatch.setenv("NNSIGHT_CONFIG", str(path))
        monkeypatch.setenv("NDIF_HOST", "http://env-host")
        assert Config.load().API.HOST == "http://env-host"


class TestColabUserdata:
    def _install_fake_colab(self, monkeypatch, secrets):
        userdata = types.ModuleType("google.colab.userdata")
        userdata.get = lambda key: secrets[key]  # raises KeyError if missing
        colab = types.ModuleType("google.colab")
        colab.userdata = userdata
        google = types.ModuleType("google")
        google.colab = colab
        monkeypatch.setitem(sys.modules, "google", google)
        monkeypatch.setitem(sys.modules, "google.colab", colab)
        monkeypatch.setitem(sys.modules, "google.colab.userdata", userdata)

    def test_userdata_fallback_when_no_env(self, monkeypatch):
        monkeypatch.delenv("NDIF_API_KEY", raising=False)
        self._install_fake_colab(monkeypatch, {"NDIF_API_KEY": "colab-key"})
        assert Config.load().API.APIKEY == "colab-key"

    def test_env_wins_over_userdata(self, monkeypatch):
        monkeypatch.setenv("NDIF_API_KEY", "env-key")
        self._install_fake_colab(monkeypatch, {"NDIF_API_KEY": "colab-key"})
        assert Config.load().API.APIKEY == "env-key"

    def test_missing_secret_swallowed(self, monkeypatch):
        monkeypatch.delenv("NDIF_API_KEY", raising=False)
        self._install_fake_colab(monkeypatch, {})  # userdata.get -> KeyError
        assert Config.load().API.APIKEY is None


class TestSetDefaultApiKey:
    def test_persists_to_user_file(self, monkeypatch, tmp_path):
        path = tmp_path / "nested" / "config.yaml"
        monkeypatch.setenv("NNSIGHT_CONFIG", str(path))
        monkeypatch.delenv("NDIF_API_KEY", raising=False)

        config = Config.load()
        config.set_default_api_key("saved-key")
        assert config.API.APIKEY == "saved-key"
        assert path.exists()

        # A fresh load picks the key back up from the persisted file.
        assert Config.load().API.APIKEY == "saved-key"

    def test_env_overrides_are_not_persisted(self, monkeypatch, tmp_path):
        # NDIF_HOST, NNSIGHT_DEBUG and `-v` apply to the process that sees them.
        # Saving the key must not pin them in the user file, which would keep
        # overriding the shipped defaults after the variable is unset.
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump({"API": {"HOST": "http://file-host"}}))
        monkeypatch.setenv("NNSIGHT_CONFIG", str(path))
        monkeypatch.delenv("NDIF_API_KEY", raising=False)
        monkeypatch.setenv("NDIF_HOST", "http://env-host")
        monkeypatch.setenv("NNSIGHT_DEBUG", "1")
        monkeypatch.setattr(sys, "argv", ["script.py", "-v"])

        config = Config.load()
        assert config.API.HOST == "http://env-host"
        config.set_default_api_key("saved-key")

        saved = yaml.safe_load(path.read_text())
        assert saved["API"]["APIKEY"] == "saved-key"
        assert saved["API"]["HOST"] == "http://file-host"
        assert saved["APP"]["DEBUG"] is False

        monkeypatch.delenv("NDIF_HOST")
        monkeypatch.delenv("NNSIGHT_DEBUG")
        monkeypatch.setattr(sys, "argv", ["script.py"])
        fresh = Config.load()
        assert fresh.API.HOST == "http://file-host"
        assert fresh.APP.DEBUG is False

    def test_key_equal_to_env_key_is_persisted(self, monkeypatch, tmp_path):
        path = tmp_path / "config.yaml"
        monkeypatch.setenv("NNSIGHT_CONFIG", str(path))
        monkeypatch.setenv("NDIF_API_KEY", "same-key")

        Config.load().set_default_api_key("same-key")

        assert yaml.safe_load(path.read_text())["API"]["APIKEY"] == "same-key"

    def test_in_process_change_to_overridden_value_is_persisted(
        self, monkeypatch, tmp_path
    ):
        path = tmp_path / "config.yaml"
        monkeypatch.setenv("NNSIGHT_CONFIG", str(path))
        monkeypatch.setenv("NDIF_HOST", "http://env-host")

        config = Config.load()
        config.API.HOST = "http://chosen-host"
        config.save()

        assert yaml.safe_load(path.read_text())["API"]["HOST"] == "http://chosen-host"
