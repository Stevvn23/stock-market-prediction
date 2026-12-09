"""The ticker list has one source of truth (config/universe.json); every script must read the same list."""

import json
from pathlib import Path

import baseline_vol
import fetch_data
import predict

UNIVERSE = Path(__file__).resolve().parents[1] / "config" / "universe.json"


def test_universe_file_is_valid():
    tickers = json.loads(UNIVERSE.read_text(encoding="utf-8"))["tickers"]
    assert tickers, "the universe is empty"
    assert len(tickers) == len(set(tickers)), "duplicate tickers"
    assert all(t == t.upper() and t.strip() == t for t in tickers), "tickers must be upper case without spaces"


def test_every_script_reads_the_same_ticker_list():
    expected = json.loads(UNIVERSE.read_text(encoding="utf-8"))["tickers"]
    assert fetch_data.TICKERS == expected
    assert baseline_vol.TICKERS == expected
    assert predict.TICKERS == expected
