"""
Static checks of .github/workflows/daily_forecast_v2.yml (plain text, no YAML library needed).

These guard the rules that must hold before and after the schedule is switched on: v2 never shares the v1 concurrency group,
never calls a v1 script, is a dry run by default when started by hand, and publishes only when it is not a dry run.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V2 = (ROOT / ".github" / "workflows" / "daily_forecast_v2.yml").read_text(encoding="utf-8")
V2_CODE = "\n".join(line for line in V2.splitlines() if not line.lstrip().startswith("#"))


def test_the_schedule_is_off_until_it_is_switched_on_by_hand():
    assert not re.search(r"^\s*schedule:", V2_CODE, flags=re.M)
    assert "workflow_dispatch:" in V2_CODE
    # the schedule is kept as commented lines, so switching it on is removing the "#"
    assert re.search(r'^\s*#\s*- cron: "50 23 \* \* 1-5"', V2, flags=re.M)


def test_manual_runs_are_dry_runs_by_default():
    block = V2_CODE.split("dry_run:", 1)[1].split("allow_backfill:", 1)[0]
    assert "default: true" in block


def test_publishing_only_happens_when_it_is_not_a_dry_run():
    step = V2_CODE.split("- name: Publish CSVs to the data branch", 1)[1]
    assert "!inputs.dry_run" in step.split("run:", 1)[0]
    assert "bash scripts/publish_data_v2.sh" in step


def test_v2_has_its_own_concurrency_group_and_never_cancels_a_running_job():
    assert "group: daily-forecast-v2" in V2_CODE
    assert "group: daily-forecast\n" not in V2_CODE
    assert "cancel-in-progress: false" in V2_CODE


def test_v2_calls_only_v2_scripts():
    for name in ("fetch_data.py", "build_features.py", "predict.py", "score_live.py", "restore_data.sh", "publish_data.sh"):
        assert name not in V2_CODE, f"the v2 workflow must not call the v1 script {name}"
    for name in ("restore_data_v2.sh", "fetch_data_v2.py", "predict_v2.py", "score_v2.py", "publish_data_v2.sh"):
        assert name in V2_CODE


def test_the_steps_run_in_the_right_order():
    order = ["restore_data_v2.sh", "fetch_data_v2.py", "predict_v2.py", "score_v2.py", "publish_data_v2.sh"]
    positions = [V2_CODE.index(name) for name in order]
    assert positions == sorted(positions)


def test_the_daily_download_is_short_but_long_enough_for_the_models():
    assert "--period 3y" in V2_CODE
    assert "--min-rows 600" in V2_CODE


def test_the_v1_workflow_was_not_changed_to_depend_on_v2():
    v1 = (ROOT / ".github" / "workflows" / "daily_forecast.yml")
    if v1.exists():
        text = v1.read_text(encoding="utf-8")
        assert "_v2" not in text
