import importlib.util
import stat

from superagent.audit import ROOT


def test_key_setup_does_not_echo_secret_and_sets_private_permissions(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("key_setup", ROOT / "configure_key.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "__file__", str(tmp_path / "configure_key.py"))
    monkeypatch.setattr(module.getpass, "getpass", lambda _: "fake-test-secret")
    module.main()
    key_file = tmp_path / ".secrets/school_api_key"
    assert key_file.read_text().strip() == "fake-test-secret"
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    assert stat.S_IMODE(key_file.parent.stat().st_mode) == 0o700
    assert "fake-test-secret" not in capsys.readouterr().out
