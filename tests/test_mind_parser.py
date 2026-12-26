import pandas as pd
import pytest


from newsrec.data.parse_mind import (
    inspect_labels_format,
    validate_news_existence,
    validate_timestamp_format,
)

DT_FORMAT = "%m/%d/%Y %I:%M:%S %p"


def _run_timestamp_validation(raw_values: list) -> dict:
  orig_series = pd.Series(raw_values, dtype="object")
  parsed_series = pd.to_datetime(orig_series, format=DT_FORMAT, errors="coerce")
  return validate_timestamp_format(orig_series, parsed_series, DT_FORMAT)


# 1. All timestamps valid
def test_all_timestamps_valid():
  result = _run_timestamp_validation([
      "11/11/2019 9:05:58 AM",
      "11/12/2019 11:59:59 PM",
  ])
  assert result["missing_count"] == 0
  assert result["malformed_count"] == 0
  assert len(result["malformed_head"]) == 0


# 2. One missing timestamp
def test_one_missing_timestamp():
  result = _run_timestamp_validation([
      "11/11/2019 9:05:58 AM",
      None,
      "11/12/2019 10:00:00 AM",
  ])
  assert result["missing_count"] == 1
  assert result["malformed_count"] == 0
  assert list(result["missing_mask"]) == [False, True, False]


# 3. One malformed timestamp
def test_one_malformed_timestamp():
  result = _run_timestamp_validation([
      "11/11/2019 9:05:58 AM",
      "2019-11-11 09:05:58",  # ISO format instead of MIND US format
      "11/12/2019 10:00:00 AM",
  ])
  assert result["missing_count"] == 0
  assert result["malformed_count"] == 1
  assert list(result["malformed_mask"]) == [False, True, False]
  assert list(result["malformed_head"]) == ["2019-11-11 09:05:58"]


# 4. Only label 0 appears
def test_only_label_zero_appears():
  df = pd.DataFrame({"candidate_news": ["N101-0 N102-0 N103-0"]})
  result = inspect_labels_format(df, col_name="candidate_news")
  assert result["incorrect_labels"] == []
  assert result["malformed_candidates"] == []
  assert result["labels_dict"] == {0: [0, 0, 0]}


# 5. An invalid label such as 2 appears
def test_invalid_label_appears():
  df = pd.DataFrame({"candidate_news": ["N101-0 N102-2 N103-1"]})
  result = inspect_labels_format(df, col_name="candidate_news")
  assert result["incorrect_labels"] == [2]
  assert result["malformed_candidates"] == []


# 6. A malformed token such as N123-0invalid appears
def test_malformed_candidate_token():
  df = pd.DataFrame({"candidate_news": ["N101-1 N123-0invalid N104-0"]})
  result = inspect_labels_format(df, col_name="candidate_news")
  assert result["malformed_candidates"] == ["N123-0invalid"]
  assert result["incorrect_labels"] == []
  assert result["labels_dict"] == {0: [1, 0]}


# 7. A valid-looking candidate references an unknown news ID
def test_candidate_references_unknown_news_id():
  df = pd.DataFrame({
      "click_history": ["N101 N102"],
      "candidate_news": ["N101-0 N999-1"],  # N999 is not in known_news_ids
  })
  known_news_ids = {"N101", "N102", "N103"}

  result = validate_news_existence(
      df=df,
      news_id_set=known_news_ids,
      history_col="click_history",
      candidates_col="candidate_news",
  )
  assert result["history_missing_ids"] == []
  assert result["candidate_missing_ids"] == ["N999"]
