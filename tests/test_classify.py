"""Tests for actionable input file errors in src/classify.py."""

import builtins
import gzip
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import classify


def _synthetic_row() -> str:
    # Synthetic 41-column NSL-KDD-schema row matching RAW_FEATURE_COLUMNS.
    values = ["0", "tcp", "http", "SF", "181", "5450"] + ["0"] * 35
    return ",".join(values) + "\n"


def test_missing_file_fails_before_loading_models(tmp_path, monkeypatch, capsys):
    missing = tmp_path / "missing.csv"
    monkeypatch.setattr(sys, "argv", ["classify.py", "--input", str(missing)])
    load_mock = mock.Mock(side_effect=AssertionError("models must not load"))
    monkeypatch.setattr(classify, "load_artifacts", load_mock)

    with pytest.raises(SystemExit) as exc:
        classify.main()

    assert exc.value.code == 1
    assert not load_mock.called
    err = capsys.readouterr().err
    assert "not found" in err.lower()
    assert str(missing) in err


def test_empty_file_fails_before_loading_models(tmp_path, monkeypatch, capsys):
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["classify.py", "--input", str(empty)])
    load_mock = mock.Mock(side_effect=AssertionError("models must not load"))
    monkeypatch.setattr(classify, "load_artifacts", load_mock)

    with pytest.raises(SystemExit) as exc:
        classify.main()

    assert exc.value.code == 1
    assert not load_mock.called
    err = capsys.readouterr().err
    assert "empty" in err.lower()


def test_whitespace_only_file_fails_before_loading_models(tmp_path, monkeypatch, capsys):
    blank = tmp_path / "blank.csv"
    blank.write_text("   \n\t\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["classify.py", "--input", str(blank)])
    load_mock = mock.Mock(side_effect=AssertionError("models must not load"))
    monkeypatch.setattr(classify, "load_artifacts", load_mock)

    with pytest.raises(SystemExit) as exc:
        classify.main()

    assert exc.value.code == 1
    assert not load_mock.called
    assert "empty" in capsys.readouterr().err.lower()


def test_header_only_csv_fails_before_loading_models(tmp_path, monkeypatch, capsys):
    header_only = tmp_path / "header_only.csv"
    header_only.write_text(",".join(classify.RAW_FEATURE_COLUMNS) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        sys, "argv", ["classify.py", "--input", str(header_only), "--has-header"]
    )
    load_mock = mock.Mock(side_effect=AssertionError("models must not load"))
    monkeypatch.setattr(classify, "load_artifacts", load_mock)

    with pytest.raises(SystemExit) as exc:
        classify.main()

    assert exc.value.code == 1
    assert not load_mock.called
    assert "no flow records" in capsys.readouterr().err.lower()


def test_directory_path_fails_before_loading_models(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["classify.py", "--input", str(tmp_path)])
    load_mock = mock.Mock(side_effect=AssertionError("models must not load"))
    monkeypatch.setattr(classify, "load_artifacts", load_mock)

    with pytest.raises(SystemExit) as exc:
        classify.main()

    assert exc.value.code == 1
    assert not load_mock.called
    assert "directory" in capsys.readouterr().err.lower()


def test_permission_error_fails_before_loading_models(tmp_path, monkeypatch, capsys):
    restricted = tmp_path / "restricted.csv"
    restricted.write_text(_synthetic_row(), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["classify.py", "--input", str(restricted)])
    load_mock = mock.Mock(side_effect=AssertionError("models must not load"))
    monkeypatch.setattr(classify, "load_artifacts", load_mock)
    monkeypatch.setattr(
        builtins,
        "open",
        mock.Mock(side_effect=PermissionError(13, "Permission denied", str(restricted))),
    )

    with pytest.raises(SystemExit) as exc:
        classify.main()

    assert exc.value.code == 1
    assert not load_mock.called
    err = capsys.readouterr().err
    assert "permission" in err.lower() or "not readable" in err.lower()


def test_internal_exception_is_not_swallowed(tmp_path, monkeypatch):
    valid = tmp_path / "valid.csv"
    valid.write_text(_synthetic_row(), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["classify.py", "--input", str(valid)])
    monkeypatch.setattr(
        classify,
        "load_artifacts",
        mock.Mock(side_effect=RuntimeError("corrupt model artifact")),
    )

    with pytest.raises(RuntimeError, match="corrupt model artifact"):
        classify.main()


def test_valid_synthetic_input_scores_successfully(tmp_path, monkeypatch, capsys):
    valid = tmp_path / "valid.csv"
    valid.write_text(_synthetic_row(), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["classify.py", "--input", str(valid)])

    scaler = mock.Mock()
    scaler.transform.return_value = np.zeros((1, 2))
    rf_bin = mock.Mock()
    rf_bin.predict.return_value = np.array([0])
    rf_bin.predict_proba.return_value = np.array([[0.95, 0.05]])
    rf_cat = mock.Mock()
    rf_cat.predict.return_value = np.array(["normal"])
    label_encoder = mock.Mock()

    monkeypatch.setattr(
        classify,
        "load_artifacts",
        mock.Mock(return_value=(scaler, ["src_bytes", "dst_bytes"], rf_bin, rf_cat, label_encoder)),
    )

    classify.main()
    out = capsys.readouterr().out
    assert "benign" in out
    assert "0/1 flow(s) flagged as attacks." in out


def test_gzipped_csv_input_remains_supported(tmp_path):
    gz_path = tmp_path / "flows.csv.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write(_synthetic_row())

    df = classify.load_input_csv(str(gz_path), has_header=False)
    assert len(df) == 1
    assert list(df.columns) == classify.RAW_FEATURE_COLUMNS


def test_prepare_features_aligns_unseen_categories_to_training_columns():
    rows = pd.DataFrame(
        {
            "protocol_type": ["tcp", "udp"],
            "service": ["unseen", "http"],
            "flag": ["SF", "SF"],
            "src_bytes": [42, 7],
        },
        index=[9, 2],
    )
    feature_names = ["service_http", "src_bytes", "flag_SF", "service_ftp", "protocol_type_tcp"]
    scaler = mock.Mock()

    result = classify.prepare_features(rows, feature_names, scaler)

    scaler.transform.assert_called_once()
    np.testing.assert_array_equal(
        scaler.transform.call_args.args[0],
        [[0, 42, 1, 0, 1], [1, 7, 1, 0, 0]],
    )
    assert result is scaler.transform.return_value


def test_attack_probability_heading_and_aligned_rows(tmp_path, monkeypatch, capsys):
    valid = tmp_path / "flows.csv"
    valid.write_text(_synthetic_row() * 2, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["classify.py", "--input", str(valid)])

    scaler = mock.Mock()
    scaler.transform.return_value = np.zeros((2, 2))
    rf_bin = mock.Mock()
    rf_bin.predict.return_value = np.array([0, 1])
    rf_bin.predict_proba.return_value = np.array([[0.95, 0.05], [0.04, 0.96]])
    rf_cat = mock.Mock()
    rf_cat.predict.return_value = np.array(["normal", "probe"])
    monkeypatch.setattr(
        classify,
        "load_artifacts",
        mock.Mock(
            return_value=(scaler, ["src_bytes", "dst_bytes"], rf_bin, rf_cat, mock.Mock())
        ),
    )

    classify.main()
    header, separator, benign, flagged, _, summary = capsys.readouterr().out.splitlines()

    probability_start = header.index("Attack probability")
    category_start = header.index("Category")
    bytes_start = header.index("Src/Dst Bytes")
    assert separator == "-" * len(header)
    assert benign[probability_start:category_start].strip() == "5.0%"
    assert flagged[probability_start:category_start].strip() == "96.0%"
    assert benign[category_start:bytes_start].strip() == "normal"
    assert flagged[category_start:bytes_start].strip() == "probe"
    assert benign[bytes_start:] == flagged[bytes_start:] == "181/5450"
    assert "benign" in benign and "ATTACK" in flagged
    assert summary == "1/2 flow(s) flagged as attacks."


def _named_csv(tmp_path, names) -> str:
    # The value of each column is its position in the expected order, so a mix-up shows.
    values = [
        str(classify.COLUMN_NAMES.index(name)) if name in classify.COLUMN_NAMES else "0"
        for name in names
    ]
    path = tmp_path / "named.csv"
    path.write_text(",".join(names) + "\n" + ",".join(values) + "\n", encoding="utf-8")
    return str(path)


def test_reordered_header_is_put_in_the_expected_order(tmp_path):
    path = _named_csv(tmp_path, list(reversed(classify.RAW_FEATURE_COLUMNS)))

    df = classify.load_input_csv(path, has_header=True)

    assert list(df.columns) == classify.RAW_FEATURE_COLUMNS
    assert df.iloc[0].tolist() == list(range(41))


def test_label_and_difficulty_columns_are_left_out(tmp_path):
    path = _named_csv(tmp_path, classify.COLUMN_NAMES)

    df = classify.load_input_csv(path, has_header=True)

    assert list(df.columns) == classify.RAW_FEATURE_COLUMNS


def test_misspelled_header_name_is_reported(tmp_path):
    names = list(classify.RAW_FEATURE_COLUMNS)
    names[4] = "scr_bytes"

    with pytest.raises(classify.InputFileError) as exc:
        classify.load_input_csv(_named_csv(tmp_path, names), has_header=True)

    assert "missing: src_bytes; unknown names at column 5)" in str(exc.value)
    assert "scr_bytes" not in str(exc.value)


def test_repeated_header_name_is_reported(tmp_path):
    names = [*classify.RAW_FEATURE_COLUMNS, "flag"]

    with pytest.raises(classify.InputFileError) as exc:
        classify.load_input_csv(_named_csv(tmp_path, names), has_header=True)

    assert "(repeated: flag)" in str(exc.value)


def test_data_is_not_printed_when_the_header_is_missing(tmp_path, monkeypatch, capsys):
    path = tmp_path / "no_header.csv"
    path.write_text(_synthetic_row() * 2, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["classify.py", "--input", str(path), "--has-header"])
    load_mock = mock.Mock(side_effect=AssertionError("models must not load"))
    monkeypatch.setattr(classify, "load_artifacts", load_mock)

    with pytest.raises(SystemExit) as exc:
        classify.main()

    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "Leave out --has-header" in err
    assert "5450" not in err and "tcp" not in err


@pytest.mark.parametrize("has_header", [False, True])
@pytest.mark.parametrize("width", [40, 41, 42])
@pytest.mark.parametrize("after_valid_row", [False, True])
def test_raw_row_width(tmp_path, has_header, width, after_valid_row):
    path = tmp_path / "flows.csv"
    header = ",".join(classify.RAW_FEATURE_COLUMNS) + "\n" if has_header else ""
    prefix = _synthetic_row() if after_valid_row else ""
    row = ",".join(["private-value"] + ["0"] * (width - 1))
    path.write_text(header + prefix + row + "\n", encoding="utf-8")

    if width == 41:
        df = classify.load_input_csv(str(path), has_header)
        assert df.shape == (1 + int(after_valid_row), 41)
        assert df.iloc[-1, 0] == "private-value"
        return

    with pytest.raises(classify.InputFileError) as exc:
        classify.load_input_csv(str(path), has_header)
    number = 1 + int(has_header) + int(after_valid_row)
    assert str(exc.value) == f"CSV row {number}: expected 41 fields, got {width}."


def test_quoted_fields_and_blank_lines(tmp_path):
    path = tmp_path / "flows.csv"
    row = _synthetic_row().replace("http", '"http,other"')
    path.write_text("\n  \n" + row, encoding="utf-8")
    df = classify.load_input_csv(str(path), has_header=False)
    assert df.shape == (1, 41)
    assert df.iloc[0, 2] == "http,other"


def test_quoted_space_is_a_short_record(tmp_path):
    path = tmp_path / "flows.csv"
    path.write_text(_synthetic_row() + '" "\\n', encoding="utf-8")
    with pytest.raises(classify.InputFileError, match="row 2: expected 41 fields, got 1"):
        classify.load_input_csv(str(path), has_header=False)
