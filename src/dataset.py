from config import TEST_RATIO, RANDOM_SEED, TRAIN_RATIO, VAL_RATIO, BATCH_SIZE, RATINGS_FILE
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# import config and specify the file path to search
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# loading the csv data into a dataframe
# format: MovieLens 1M format (double-colon separated, no header): UserID :: MovieID :: Rating :: Timestamp


def load_ratings(filename: str) -> pd.DataFrame:
    df = pd.read_csv(
        filename,
        sep="::",
        names=["user_id", "item_id", "rating", "timestamp"],
        engine="python",
        encoding="latin-1"
    )

    df = df.drop(columns=["timestamp"])
    return df

# reindex user and item ids to contiguous integers starting at 0


def reindex(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    # map each user id to its position in sorted unique list of all user ids:
    user_encoder = {}
    for idx, uid in enumerate(sorted(df["user_id"].unique())):
        user_encoder[uid] = idx
    # map each item id to its position in sorted unique list of all item ids:
    item_encoder = {}
    for idx, iid in enumerate(sorted(df["item_id"].unique())):
        item_encoder[iid] = idx

    # reindex the user and ids in the dataframe
    df = df.copy()
    df["user_id"] = df["user_id"].map(user_encoder)
    df["item_id"] = df["item_id"].map(item_encoder)

    num_users = len(user_encoder)
    num_items = len(item_encoder)

    print(
        f"  Users: {num_users:,}  |  Items: {num_items:,}  |  Ratings: {len(df):,}")
    return df, num_users, num_items

# randomly split into train / validation / test sets


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # first split into training (incl. validation) and test
    train_val, test = train_test_split(
        df,
        test_size=TEST_RATIO,
        random_state=RANDOM_SEED,
    )

    # separate out validation sample from the training sample
    # Val ratio is relative to the train_val portion, so we rescale it:
    relative_val = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        random_state=RANDOM_SEED,
    )
    print(
        f"  Train: {len(train):,}  |  Val: {len(val):,}  |  Test: {len(test):,}")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)

####### Custom dataset class ###############


class RatingsDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        # converting columns to numpy arrays
        self.users = df["user_id"].values.astype(np.int64)
        self.items = df["item_id"].values.astype(np.int64)
        self.ratings = df["rating"].values.astype(np.float32)

    def __len__(self) -> int:
        return len(self.ratings)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # dtype=torch.long is int64 — required for embedding indices
        user = torch.tensor(self.users[idx],   dtype=torch.long)
        item = torch.tensor(self.items[idx],   dtype=torch.long)
        rating = torch.tensor(self.ratings[idx], dtype=torch.float32)
        return user, item, rating


####### Custom dataloader class ###############
# responsible for batching, loading and parallel data loading
def make_loaders(
    train_df: pd.DataFrame,
    val_df:   pd.DataFrame,
    test_df:  pd.DataFrame,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build DataLoader objects for each split.

    shuffle=True for training (randomise each epoch).
    shuffle=False for val/test (order doesn't matter; we just want the metrics).
    """
    train_loader = DataLoader(
        RatingsDataset(train_df),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,       # background workers for pre-fetching
        pin_memory=False,
    )
    val_loader = DataLoader(
        RatingsDataset(val_df),
        batch_size=BATCH_SIZE,  # why do we still use this batch size
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    test_loader = DataLoader(
        RatingsDataset(test_df),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    return train_loader, val_loader, test_loader


def prepare_data() -> tuple[DataLoader, DataLoader, DataLoader, int, int]:
    """
    Top-level entry point called from main.py.

    Runs the full pipeline:
        raw .dat file  →  DataFrame  →  remapped IDs  →  splits  →  DataLoaders

    Returns:
        train_loader, val_loader, test_loader  — ready-to-iterate DataLoaders
        num_users, num_items                   — needed to size the embedding tables
    """
    print("Loading ratings...")
    df = load_ratings(RATINGS_FILE)

    print("Remapping IDs...")
    df, num_users, num_items = reindex(df)

    print("Splitting data...")
    train_df, val_df, test_df = split_data(df)

    print("Building DataLoaders...")
    train_loader, val_loader, test_loader = make_loaders(
        train_df, val_df, test_df)

    print("Data preparation complete.\n")
    return train_loader, val_loader, test_loader, num_users, num_items
