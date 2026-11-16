import pytest

from churn.exceptions import DataLoadError
from churn.io.files import read_csv, read_json, write_csv, write_json


def test_read_csv_returns_all_rows(raw_csv, raw_frame):
    frame = read_csv(raw_csv)

    assert frame.shape == raw_frame.shape


def test_read_csv_missing_file_raises(tmp_path):
    with pytest.raises(DataLoadError, match="not found"):
        read_csv(tmp_path / "missing.csv")


def test_read_csv_directory_raises(tmp_path):
    with pytest.raises(DataLoadError, match="not found"):
        read_csv(tmp_path)


def test_read_csv_empty_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")

    with pytest.raises(DataLoadError, match="empty"):
        read_csv(path)


def test_read_csv_header_only_raises(tmp_path):
    path = tmp_path / "header.csv"
    path.write_text("customerID,tenure\n")

    with pytest.raises(DataLoadError, match="no rows"):
        read_csv(path)


def test_read_csv_binary_file_raises(tmp_path):
    path = tmp_path / "binary.csv"
    path.write_bytes(b"\xff\xfe\x00\x81\x00\x9d" * 50)

    with pytest.raises(DataLoadError, match="not a valid CSV"):
        read_csv(path)


def test_read_csv_preserves_original_cause(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")

    with pytest.raises(DataLoadError) as error:
        read_csv(path)

    assert error.value.__cause__ is not None


def test_write_csv_creates_parent_directories(raw_frame, tmp_path):
    path = write_csv(raw_frame, tmp_path / "nested" / "out.csv")

    assert read_csv(path).shape == raw_frame.shape


def test_json_round_trip_keeps_unicode(tmp_path):
    data = {"opis": "odejście klienta", "wartość": 0.265}

    path = write_json(data, tmp_path / "reports" / "summary.json")

    assert read_json(path) == data
    assert "odejście" in path.read_text(encoding="utf-8")


def test_read_json_missing_file_raises(tmp_path):
    with pytest.raises(DataLoadError, match="not found"):
        read_json(tmp_path / "missing.json")


def test_read_json_invalid_content_raises(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(DataLoadError, match="not valid JSON"):
        read_json(path)


def test_write_csv_with_byte_order_mark_for_excel(raw_frame, tmp_path):
    path = write_csv(raw_frame, tmp_path / "excel.csv", encoding="utf-8-sig")

    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert read_csv(path).columns[0] == "customerID"
