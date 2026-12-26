import pandas as pd
import csv
import re

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

BEHAVIORS_COLS = [
    "impression_id",
    "user_id",
    "impression_time",
    "click_history",
    "candidate_news"
]

NEWS_COLS = [
    "news_id",
    "category",
    "subcategory",
    "title",
    "abstract",
    "url",
    "title_entities",
    "abstract_entities"
]

CANDIDATE_PATTERN = re.compile(r"N\d+-\d+")
ANY_LABEL_PATTERN = re.compile(r"N\d+-.+")


def validate_timestamp_format(orig_df: pd.Series,
                              parsed_df: pd.Series) -> dict:

    missing_count = orig_df.isna().sum()
    malformed_count = (orig_df.notna() & parsed_df.isna()).sum()

    malformed_head = orig_df[orig_df.notna() & parsed_df.isna()].head()

    return {
        "missing_count": missing_count,
        "malformed_count": malformed_count,
        "missing_mask": orig_df.isna(),
        "malformed_mask": orig_df.notna() & parsed_df.isna(),
        "malformed_head": malformed_head
    }


def extract_labels(string: str) -> list[str]:
    labels = list(token.split("-")[1] if
                     "-" in token and ANY_LABEL_PATTERN.fullmatch(token.strip()) else None
                  for token in string.split())

    return labels


def search_malformed_candidates(string: str) -> list[str]:
    labels = [token.strip() for token in string.split() if not CANDIDATE_PATTERN.fullmatch(token.strip())]

    return labels


def inspect_labels_format(df: pd.DataFrame, col_name: str) -> dict:
    labels_dict = {}
    malformed_candiates_dict = {}

    for i, string in enumerate(df[col_name]):
        if pd.isna(string):
            continue

        malformed_candiates_dict[i] = search_malformed_candidates(string)
        labels_dict[i] = extract_labels(string)

    incorrect_labels = [label for i in labels_dict for label in labels_dict[i] if label not in {"0", "1"}]
    malformed_candidates = [candidate for i in malformed_candiates_dict for candidate in malformed_candiates_dict[i]]

    return {
        "incorrect_labels": incorrect_labels,
        "malformed_candidates": malformed_candidates,
        "labels_dict": labels_dict,
        "malformed_candidates_dict": malformed_candiates_dict
    }


def extract_all_news_id(*files, col_name: str) -> set:
    news_id = set()

    for file in files:
        df = pd.read_csv(file,
                        sep='\t',
                        header=None,
                        names=NEWS_COLS,
                        usecols=[col_name],
                        engine='python',
                        quoting=csv.QUOTE_NONE)

        news_id |= set(df.values.ravel())

    return news_id


def validate_news_existence(
        df: pd.DataFrame,
        news_id_set: set[str],
        history_col: str,
        candidates_col: str
) -> dict:

    history_news_id = set()
    candidates_news_id = set()

    for row in df[history_col]:
        if pd.isna(row):
            continue

        history_news_id |= set(row.split())

    for row in df[candidates_col]:
        if pd.isna(row):
            continue

        candidates = [
            token.strip().split("-")[0]
            for token in row.split()
            if CANDIDATE_PATTERN.fullmatch(token.strip())
        ]

        candidates_news_id |= set(candidates)

    non_existent_history_news = history_news_id - news_id_set
    non_existent_candidate_news = candidates_news_id - news_id_set

    return {
        "history_missing_ids": sorted(non_existent_history_news),
        "candidate_missing_ids": sorted(non_existent_candidate_news)
    }



if __name__ == "__main__":
    news_df = pd.DataFrame({})
    behaviors_df = pd.DataFrame({})

    print("———————————————— NEWS ————————————————\n")
    for dataset_mode in ["MINDsmall_train", "MINDsmall_dev"]:
        news_cols_number = None
        news_empty_fields = None

        df = pd.read_csv(RAW_DATA_DIR / dataset_mode / "news.tsv",
                        sep='\t',
                        header=None,
                        engine='python',
                        quoting=csv.QUOTE_NONE)

        print(f"—————{dataset_mode}/news.tsv—————\n")

        news_cols_number = len(df.columns)

        if news_cols_number == len(NEWS_COLS):
            df.columns = NEWS_COLS
        else:
            print("WARNING: The observed number of columns does not correspond to the expected number\n")

        news_empty_fields = df.isna().sum()

        print(f"— Number of columns:{news_cols_number}\n\n"
              f"— Empty fields:\n{news_empty_fields}\n\n"
              f"— Data types:\n{df.dtypes}\n")

        # Data Type Conversion
        # df.insert(0, 'split', dataset_mode.split("_")[1])
        # df = df_sa

    print("———————————————— BEHAVIORS ————————————————\n")
    news_id = extract_all_news_id(RAW_DATA_DIR / "MINDsmall_train" / "news.tsv",
                                  RAW_DATA_DIR / "MINDsmall_dev" / "news.tsv",
                                  col_name="news_id")

    for dataset_mode in ["MINDsmall_train", "MINDsmall_dev"]:
        beh_cols_number = None
        beh_empty_fields = None
        beh_timestamp_format = None
        beh_impressions_format = None
        beh_news_exist = None

        df_sample = pd.read_csv(RAW_DATA_DIR / dataset_mode / "behaviors.tsv",
                                sep='\t',
                                header=None,
                                engine='python')

        beh_cols_number = len(df_sample.columns)
        beh_empty_fields = df_sample.isna().sum()

        if beh_cols_number != len(BEHAVIORS_COLS):

            print(f"—————{dataset_mode}/behaviors.tsv—————\n\n"
                  f"WARNING: The observed number of columns does not correspond to the expected number\n\n"
                  f"— Number of columns:{beh_cols_number}\n"
                  f"— Empty fields:\n{beh_empty_fields}\n\n"
                  f"— Data types:\n{df_sample.dtypes}\n"
                  f"— Timestep format: Could not determine\n"
                  f"— Impressions format: Could not determine\n"
                  f"— Candidate labels format: Could not determine\n"
                  f"— The existence of history and impression item IDs in the news table: Could not determine\n\n"
                  )

            continue

        df_sample.columns = BEHAVIORS_COLS
        beh_empty_fields = df_sample.isna().sum()

        unprocessed_datetime_col = df_sample["impression_time"].copy()
        converted_datetime_col = pd.to_datetime(df_sample["impression_time"],
                                                format="%m/%d/%Y %I:%M:%S %p",
                                                errors='coerce')

        beh_timestamp_format = validate_timestamp_format(orig_df=unprocessed_datetime_col,
                                                         parsed_df=converted_datetime_col)

        beh_impressions_format = df_sample.loc[0, ["candidate_news"]]

        beh_candidate_labels_format = inspect_labels_format(df=df_sample, col_name="candidate_news")

        non_existent_news = validate_news_existence(df=df_sample,
                                                 news_id_set=news_id,
                                                 history_col="click_history",
                                                 candidates_col="candidate_news")

        # Message report for timestamp validation
        ts_missing_count = beh_timestamp_format["missing_count"]
        ts_malformed_count = beh_timestamp_format["malformed_count"]
        ts_malformed_head = beh_timestamp_format["malformed_head"]

        if ts_missing_count or ts_malformed_count:
            timestamp_format_rep = (f"The format should be '%m/%d/%Y %I:%M:%S %p'\n"
                                    f"\t{ts_missing_count} rows have NaN values\n"
                                    f"\t{ts_malformed_count} rows have incorrect datetime format\n\n{ts_malformed_head}\n")

        else:
            timestamp_format_rep = f"All rows follow correct datetime format '%m/%d/%Y %I:%M:%S %p'"

        # Message report for the candidates and labels format validity
        incorrect_labels = beh_candidate_labels_format["incorrect_labels"]
        malformed_candidates = beh_candidate_labels_format["malformed_candidates"]

        if not malformed_candidates and not incorrect_labels:
            candidate_labels_format_rep = "All labels follow the format <NEWS_ID>-<LABEL> where <LABEL> is 0 or 1\n"

        else:
            candidate_labels_format_rep = (f"There are incorrectly represented candidates, among which:\n"
                                       f"\tHaving malformed format: {len(malformed_candidates)} candidates\n"
                                       f"\tHaving unexpected labels: {len(incorrect_labels)} from the set "
                                       f"{set(incorrect_labels)}\n")


        # Message report for the history and candidates existence
        history_missing_ids = non_existent_news["history_missing_ids"]
        candidate_missing_ids = non_existent_news["candidate_missing_ids"]
        history_news_correctness = "valid" if not history_missing_ids else "invalid"
        candidate_news_correctness = "valid" if not candidate_missing_ids else "invalid"


        print(f"—————{dataset_mode}/behaviors.tsv—————\n\n"
              f"— Number of columns:{beh_cols_number}\n\n"
              f"— Empty fields:\n{beh_empty_fields}\n\n"
              f"— Data types:\n{df_sample.dtypes}\n\n"
              f"— Timestep format: {timestamp_format_rep}\n\n"
              f"— Impressions format:\n{beh_impressions_format}\n\n"
              f"— Candidate labels format: {candidate_labels_format_rep}\n\n"
              f"— The existence of history and impression item IDs in the news table:\n"
              f"\tHistory references: {history_news_correctness}\n"
              f"\tMissing history IDs: {len(history_missing_ids)}\n"
              f"\tMissing IDs: {', '.join(history_missing_ids)}\n\n"
              f"\tCandidate references: {candidate_news_correctness}\n"
              f"\tMissing candidate IDs: {len(candidate_missing_ids)}\n"
              f"\tMissing IDs: {', '.join(candidate_missing_ids)}\n\n")


    # Data Types Coversion
