"""`session.git_commit` đọc `.git` trực tiếp, không fork `git` (tránh SIGSEGV con trên macOS sau khi tiến trình đã dùng mạng)."""
import pytest

from app.dss import session

SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(session, "ROOT", tmp_path)
    session.git_commit.cache_clear()
    yield tmp_path / ".git"
    session.git_commit.cache_clear()


def test_loose_ref(repo):
    (repo / "refs/heads").mkdir(parents=True)
    (repo / "HEAD").write_text("ref: refs/heads/main\n")
    (repo / "refs/heads/main").write_text(SHA + "\n")
    assert session.git_commit() == SHA


def test_packed_ref(repo):
    repo.mkdir()
    (repo / "HEAD").write_text("ref: refs/heads/main\n")
    (repo / "packed-refs").write_text(f"# pack-refs with: peeled\n{'f' * 40} refs/heads/other\n{SHA} refs/heads/main\n")
    assert session.git_commit() == SHA


def test_detached_head(repo):
    repo.mkdir()
    (repo / "HEAD").write_text(SHA + "\n")
    assert session.git_commit() == SHA


def test_no_repo_returns_none(repo):
    assert session.git_commit() is None


def test_release_without_git_reads_stamp_file(repo):
    """Bản gửi (scripts/package_release.py) không có .git, chỉ có file GIT_COMMIT."""
    (repo.parent / "GIT_COMMIT").write_text(SHA + "-dirty\n")
    assert session.git_commit() == SHA + "-dirty"


def test_git_dir_wins_over_stamp_file(repo):
    repo.mkdir()
    (repo / "HEAD").write_text(SHA + "\n")
    (repo.parent / "GIT_COMMIT").write_text("f" * 40 + "\n")
    assert session.git_commit() == SHA


def test_does_not_spawn_process(repo, monkeypatch):
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("không được gọi subprocess"))
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("không được gọi subprocess"))
    repo.mkdir()
    (repo / "HEAD").write_text(SHA + "\n")
    assert session.git_commit() == SHA
