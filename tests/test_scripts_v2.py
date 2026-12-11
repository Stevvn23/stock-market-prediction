"""
Tests for scripts/restore_data_v2.sh and scripts/publish_data_v2.sh, run against a local bare repository that plays the
role of GitHub. They check what the daily workflow relies on: the data branch is created on first use, history of the
forecasts and scores can never lose a row, the v1 files on the same branch are never touched, raw prices are never
published, and a rerun without changes publishes nothing.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None,
                                reason="bash and git are needed")

FORECASTS = "data/predictions/forecasts_v2.csv"
LOGS = "data/predictions/pipeline_logs_v2.csv"
SCORES = "data/predictions/live_scores_v2.csv"
SUMMARY = "data/predictions/live_summary_v2.csv"
RANGES = "data/predictions/live_range_summary_v2.csv"
V1_FILE = "data/predictions/stock_predictions.csv"
RAW = "data/raw/stock_prices_v2.csv"

FORECAST_HEADER = "ticker,forecast_date,horizon_days,target_date,model,model_version,predicted_logvol\n"
SCORE_HEADER = "ticker,forecast_date,horizon_days,model,error\n"


def git(cwd, *args, check=True):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t", "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=check, capture_output=True, text=True)


def script(cwd, name, **env):
    full = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t", **env}
    return subprocess.run(["bash", str(ROOT / "scripts" / name)], cwd=cwd, env=full, capture_output=True, text=True)


def write(base: Path, rel: str, text: str) -> None:
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def forecast_text(*rows) -> str:
    return FORECAST_HEADER + "".join(f"{t},{d},{h},{td},{m},v,{x}\n" for t, d, h, td, m, x in rows)


def score_text(*rows) -> str:
    return SCORE_HEADER + "".join(f"{t},{d},{h},{m},{e}\n" for t, d, h, m, e in rows)


@pytest.fixture
def repo(tmp_path):
    bare = tmp_path / "origin.git"
    git(tmp_path, "init", "--bare", "-b", "main", str(bare))
    work = tmp_path / "work"
    git(tmp_path, "clone", str(bare), str(work))
    write(work, "README.md", "code\n")
    git(work, "add", "-A")
    git(work, "commit", "-m", "init")
    git(work, "push", "origin", "HEAD:main")
    return work, bare


def data_branch_file(bare: Path, rel: str):
    r = git(bare, "show", f"data:{rel}", check=False)
    return r.stdout if r.returncode == 0 else None


F1 = forecast_text(("AAA", "2026-12-10", 10, "2026-12-28", "ridge_pool_v2", -4.1),
                   ("AAA", "2026-12-10", 21, "2027-01-12", "ridge_pool_v2", -4.0))
F2 = F1 + forecast_text(("AAA", "2026-12-11", 10, "2026-12-29", "ridge_pool_v2", -4.2)).split("\n", 1)[1]


def test_first_publish_creates_the_branch_with_the_v2_files_only(repo):
    work, bare = repo
    write(work, FORECASTS, F1)
    write(work, LOGS, "run_utc,status\n2026-12-10,ok\n")
    write(work, SCORES, SCORE_HEADER)
    write(work, SUMMARY, "a,b\n")
    write(work, RANGES, "a,b\n")
    write(work, RAW, "secret prices\n")
    r = script(work, "publish_data_v2.sh")
    assert r.returncode == 0, r.stderr
    assert data_branch_file(bare, FORECASTS) == F1
    assert data_branch_file(bare, RAW) is None            # raw vendor prices never go on the branch


def test_a_rerun_without_changes_pushes_nothing(repo):
    work, bare = repo
    write(work, FORECASTS, F1)
    assert script(work, "publish_data_v2.sh").returncode == 0
    head = git(bare, "rev-parse", "data").stdout
    r = script(work, "publish_data_v2.sh")
    assert r.returncode == 0 and "no changes" in r.stdout
    assert git(bare, "rev-parse", "data").stdout == head


def test_new_rows_are_appended_and_published(repo):
    work, bare = repo
    write(work, FORECASTS, F1)
    script(work, "publish_data_v2.sh")
    write(work, FORECASTS, F2)
    assert script(work, "publish_data_v2.sh").returncode == 0
    assert data_branch_file(bare, FORECASTS) == F2


def test_publishing_refuses_to_drop_a_published_forecast(repo):
    work, bare = repo
    write(work, FORECASTS, F2)
    script(work, "publish_data_v2.sh")
    write(work, FORECASTS, F1)                              # one forecast row is missing
    r = script(work, "publish_data_v2.sh")
    assert r.returncode == 1 and "REFUSING" in r.stderr
    assert data_branch_file(bare, FORECASTS) == F2


def test_publishing_refuses_to_drop_a_published_score(repo):
    work, bare = repo
    s2 = score_text(("AAA", "2026-11-01", 10, "har", 0.1), ("AAA", "2026-11-02", 10, "har", 0.2))
    write(work, SCORES, s2)
    script(work, "publish_data_v2.sh")
    write(work, SCORES, score_text(("AAA", "2026-11-01", 10, "har", 0.1)))
    r = script(work, "publish_data_v2.sh")
    assert r.returncode == 1 and "REFUSING" in r.stderr
    assert data_branch_file(bare, SCORES) == s2


def test_publishing_refuses_to_drop_a_log_line(repo):
    work, bare = repo
    write(work, LOGS, "run_utc,status\n2026-12-10,ok\n2026-12-11,ok\n")
    script(work, "publish_data_v2.sh")
    write(work, LOGS, "run_utc,status\n2026-12-11,ok\n")
    r = script(work, "publish_data_v2.sh")
    assert r.returncode == 1 and "REFUSING" in r.stderr


def test_a_changed_row_is_a_warning_not_a_block(repo):
    work, bare = repo
    write(work, FORECASTS, F1)
    script(work, "publish_data_v2.sh")
    write(work, FORECASTS, F1.replace("-4.1", "-4.1000001"))
    r = script(work, "publish_data_v2.sh")
    assert r.returncode == 0 and "WARNING" in r.stdout


def test_v1_files_on_the_branch_are_left_alone(repo):
    work, bare = repo
    # the v1 job publishes first
    write(work, V1_FILE, "ticker,forecast_date\nAAPL,2026-12-10\n")
    write(work, "data/predictions/pipeline_logs.csv", "run\nv1\n")
    v1 = work.parent / "v1work"
    git(work.parent, "clone", str(bare), str(v1))
    git(v1, "checkout", "--orphan", "data")
    git(v1, "rm", "-rf", ".", check=False)
    write(v1, V1_FILE, "ticker,forecast_date\nAAPL,2026-12-10\n")
    write(v1, "data/predictions/pipeline_logs.csv", "run\nv1\n")
    git(v1, "add", "-A")
    git(v1, "commit", "-m", "v1 data")
    git(v1, "push", "origin", "data")

    write(work, FORECASTS, F1)
    r = script(work, "publish_data_v2.sh")
    assert r.returncode == 0, r.stderr
    assert data_branch_file(bare, V1_FILE) == "ticker,forecast_date\nAAPL,2026-12-10\n"
    assert data_branch_file(bare, "data/predictions/pipeline_logs.csv") == "run\nv1\n"
    assert data_branch_file(bare, FORECASTS) == F1


def test_publish_with_no_output_files_does_nothing(repo):
    work, bare = repo
    r = script(work, "publish_data_v2.sh")
    assert r.returncode == 0 and "nothing to publish" in r.stdout
    assert git(bare, "branch", "--list", "data").stdout.strip() == ""


def test_restore_starts_empty_when_there_is_no_data_branch(repo):
    work, bare = repo
    r = script(work, "restore_data_v2.sh")
    assert r.returncode == 0 and "does not exist yet" in r.stdout
    assert not (work / FORECASTS).exists()


def test_restore_brings_back_the_v2_history_and_nothing_else(repo):
    work, bare = repo
    write(work, FORECASTS, F2)
    write(work, LOGS, "run_utc,status\n2026-12-10,ok\n")
    write(work, SCORES, score_text(("AAA", "2026-11-01", 10, "har", 0.1)))
    write(work, SUMMARY, "a,b\n")
    script(work, "publish_data_v2.sh")

    fresh = work.parent / "fresh"
    git(work.parent, "clone", str(bare), str(fresh))
    r = script(fresh, "restore_data_v2.sh")
    assert r.returncode == 0, r.stderr
    assert (fresh / FORECASTS).read_text() == F2
    assert (fresh / SCORES).exists() and (fresh / LOGS).exists()
    assert not (fresh / SUMMARY).exists()                  # derived files are rebuilt, not restored


def test_restore_then_publish_round_trip_changes_nothing(repo):
    work, bare = repo
    write(work, FORECASTS, F2)
    write(work, SCORES, score_text(("AAA", "2026-11-01", 10, "har", 0.1)))
    script(work, "publish_data_v2.sh")
    head = git(bare, "rev-parse", "data").stdout

    fresh = work.parent / "fresh2"
    git(work.parent, "clone", str(bare), str(fresh))
    script(fresh, "restore_data_v2.sh")
    assert script(fresh, "publish_data_v2.sh").returncode == 0
    assert git(bare, "rev-parse", "data").stdout == head


def test_the_forecast_key_includes_horizon_and_model(repo):
    work, bare = repo
    full = forecast_text(("AAA", "2026-12-10", 10, "2026-12-28", "ridge_pool_v2", -4.1),
                         ("AAA", "2026-12-10", 21, "2027-01-12", "ridge_pool_v2", -4.0),
                         ("AAA", "2026-12-10", 10, "2026-12-28", "har", -4.3))
    write(work, FORECASTS, full)
    script(work, "publish_data_v2.sh")
    # same stock and date, but the 21-day row is gone
    write(work, FORECASTS, forecast_text(("AAA", "2026-12-10", 10, "2026-12-28", "ridge_pool_v2", -4.1),
                                         ("AAA", "2026-12-10", 10, "2026-12-28", "har", -4.3)))
    assert script(work, "publish_data_v2.sh").returncode == 1
    # same stock, date and horizon, but the har row is gone
    write(work, FORECASTS, forecast_text(("AAA", "2026-12-10", 10, "2026-12-28", "ridge_pool_v2", -4.1),
                                         ("AAA", "2026-12-10", 21, "2027-01-12", "ridge_pool_v2", -4.0)))
    assert script(work, "publish_data_v2.sh").returncode == 1
    assert data_branch_file(bare, FORECASTS) == full


def test_the_score_key_includes_the_model(repo):
    work, bare = repo
    full = score_text(("AAA", "2026-11-01", 10, "har", 0.1), ("AAA", "2026-11-01", 10, "ridge_pool_v2", 0.1))
    write(work, SCORES, full)
    script(work, "publish_data_v2.sh")
    write(work, SCORES, score_text(("AAA", "2026-11-01", 10, "har", 0.1)))
    assert script(work, "publish_data_v2.sh").returncode == 1
    assert data_branch_file(bare, SCORES) == full


def test_raw_prices_that_were_published_by_mistake_are_removed(repo):
    work, bare = repo
    other = work.parent / "mistake"
    git(work.parent, "clone", str(bare), str(other))
    git(other, "checkout", "--orphan", "data")
    git(other, "rm", "-rf", ".", check=False)
    write(other, RAW, "vendor prices\n")
    write(other, FORECASTS, F1)
    git(other, "add", "-A")
    git(other, "commit", "-m", "oops")
    git(other, "push", "origin", "data")
    assert data_branch_file(bare, RAW) is not None

    write(work, FORECASTS, F1)
    write(work, LOGS, "run_utc,status\n2026-12-10,ok\n")
    assert script(work, "publish_data_v2.sh").returncode == 0
    assert data_branch_file(bare, RAW) is None
