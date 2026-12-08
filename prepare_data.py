"""准备 ReChorus 课程数据及论文协议使用的公开数据。"""

import argparse
import json
from pathlib import Path
from shutil import copy2
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PHASES = ("train", "dev", "test")
COLUMNS = ["user_id", "item_id", "time"]
COURSE = ("grocery", "movielens")
PAPER = {"paper_movielens": "ml", "paper_phones": "phone"}
GROUPLENS = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
AHNS_COMMIT = "735b0a75ccedbac6b0578fcc5830bebd3a7e88ac"
AUTHOR = f"https://raw.githubusercontent.com/Riwei-HEU/AHNS/{AHNS_COMMIT}/data"
PAPER_SPLIT_SEED = 2026


def download(url, path):
    if path.is_file() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=(15, 90)) as response:
        response.raise_for_status()
        with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
            temp = Path(stream.name)
            try:
                for chunk in response.iter_content(1024 * 1024):
                    stream.write(chunk)
                stream.close()
                temp.replace(path)
            finally:
                stream.close()
                temp.unlink(missing_ok=True)
    return path


def write_metadata(folder, frames, **details):
    train, dev, test = frames
    all_rows = pd.concat(frames, ignore_index=True)
    meta = {
        "dataset": folder.name,
        "users": int(all_rows.user_id.nunique()),
        "items": int(all_rows.item_id.nunique()),
        "interactions": {phase: len(frame) for phase, frame in zip(PHASES, frames)},
        "test_users_absent_from_train": len(set(test.user_id) - set(train.user_id)),
        "test_items_absent_from_train": len(set(test.item_id) - set(train.item_id)),
        **details,
    }
    path = folder / "metadata.json"
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta


def save_frames(folder, frames):
    for phase, frame in zip(PHASES, frames):
        columns = COLUMNS + (["neg_items"] if "neg_items" in frame else [])
        frame.to_csv(folder / f"{phase}.csv", columns=columns, sep="\t", index=False)


def grocery(folder):
    from framework import framework_root

    source = framework_root() / "data" / "Grocery_and_Gourmet_Food"
    frames = []
    for phase in PHASES:
        filename = f"{phase}.csv"
        copy2(source / filename, folder / filename)
        frames.append(pd.read_csv(folder / filename, sep="\t"))
    return write_metadata(
        folder,
        frames,
        source="ReChorus data/Grocery_and_Gourmet_Food",
        split="沿用 ReChorus 的原始划分。每个用户最后一次交互作测试，倒数第二次作验证",
        evaluation_candidates=100,
        candidate_policy="沿用每行 99 个固定负例，保留原始列表中的重复项",
    )


def five_core(positive):
    while True:
        user_n = positive.user_id.value_counts()
        item_n = positive.item_id.value_counts()
        keep = positive.user_id.map(user_n).ge(5) & positive.item_id.map(item_n).ge(5)
        if keep.all():
            return positive
        positive = positive.loc[keep]


def remap(frames, lexicographic=False):
    all_rows = pd.concat(frames, ignore_index=True)
    for col in ("user_id", "item_id"):
        # ReChorus 的 MovieLens Notebook 按原始字符串排序后分配 ID。
        order = str if lexicographic else int
        values = sorted(all_rows[col].unique(), key=order)
        ids = {value: index for index, value in enumerate(values, start=1)}
        for frame in frames:
            frame[col] = frame[col].map(ids)


def movielens(folder):
    archive = download(GROUPLENS, RAW / "ml-1m.zip")
    with ZipFile(archive) as source, source.open("ml-1m/ratings.dat") as stream:
        ratings = pd.read_csv(
            stream, sep="::", engine="python", names=["user_id", "item_id", "rating", "time"]
        )
    positive = five_core(ratings.loc[ratings.rating >= 4, COLUMNS]).copy()
    # ReChorus 按全局时间跨度切分。统一用 UTC 的自然日，便于跨机器复现。
    day = positive.time // 86_400
    day -= day.min()
    train_cut = int(day.max() * 0.8)
    dev_cut = int(day.max() * 0.9)

    train = positive.loc[day <= train_cut].copy()
    dev = positive.loc[(day > train_cut) & (day <= dev_cut)]
    test = positive.loc[day > dev_cut]
    users = set(train.user_id)
    items = set(train.item_id)
    dev = dev.loc[dev.user_id.isin(users) & dev.item_id.isin(items)].sort_values("time").copy()
    test = test.loc[test.user_id.isin(users) & test.item_id.isin(items)].sort_values("time").copy()
    frames = (train, dev, test)
    remap(frames, lexicographic=True)

    # 验证和测试从用户全量已知正例的补集中均匀抽 99 个不同物品。
    all_rows = pd.concat(frames, ignore_index=True)
    clicked = all_rows.groupby("user_id").item_id.agg(set).to_dict()
    catalog = np.arange(1, len(items) + 1)
    for frame, seed in [(dev, 1), (test, 2)]:
        rng = np.random.default_rng(seed)
        negatives = {
            u: np.setdiff1d(catalog, list(clicked[u]), assume_unique=True)
            for u in frame.user_id.unique()
        }
        frame["neg_items"] = [
            rng.choice(negatives[u], 99, replace=False).tolist() for u in frame.user_id
        ]

    save_frames(folder, frames)
    return write_metadata(
        folder,
        frames,
        source=GROUPLENS,
        split="评分至少为 4，迭代 5-core，UTC 全局时间跨度 80/10/10，验证和测试只保留训练见过的用户和物品",
        evaluation_candidates=100,
        candidate_policy="每条正交互配 99 个无放回均匀负例",
        candidate_seeds={"dev": 1, "test": 2},
    )


def read_author(path):
    # 每行是一个用户及其对应的物品列表。
    pairs = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            user, *items = map(int, line.split())
            pairs.extend((user, item) for item in items)
    return pd.DataFrame(pairs, columns=COLUMNS[:2])


def paper_data(folder):
    name = PAPER[folder.name]
    train_url = f"{AUTHOR}/{name}/train.txt"
    test_url = f"{AUTHOR}/{name}/test.txt"
    train = read_author(download(train_url, RAW / name / "train.txt"))
    test = read_author(download(test_url, RAW / name / "test.txt"))
    remap((train, test))

    # 从作者训练部分随机留出约 10%，训练中给每个现有用户和物品至少保留一次交互。
    rng = np.random.default_rng(PAPER_SPLIT_SEED)
    users = train.user_id.to_numpy()
    items = train.item_id.to_numpy()
    user_count = np.bincount(users)
    item_count = np.bincount(items)
    dev_ids = []
    target_size = round(len(train) * 0.1)
    for index in rng.permutation(len(train)):
        user, item = users[index], items[index]
        if user_count[user] > 1 and item_count[item] > 1:
            dev_ids.append(index)
            user_count[user] -= 1
            item_count[item] -= 1
            if len(dev_ids) == target_size:
                break
    dev = train.loc[sorted(dev_ids)].copy()

    # 作者的发布数据没有时间戳。time 记录读入顺序，供 BaseReader 排序。
    train["time"] = np.arange(len(train))
    dev["time"] = train.loc[dev.index, "time"]
    test["time"] = np.arange(len(test))
    frames = (train.drop(dev.index), dev, test)
    save_frames(folder, frames)
    return write_metadata(
        folder,
        frames,
        source={"train": train_url, "test": test_url},
        split="作者测试列表完整保留，验证由作者原训练集随机留出约 10%。训练给每个原训练用户与物品至少保留一条交互",
        published_train_interactions=len(train),
        split_seed=PAPER_SPLIT_SEED,
        time_column="原文件读入顺序",
        evaluation_candidates="全物品",
    )


def prepare(group="all"):
    names = {"course": COURSE, "paper": tuple(PAPER), "all": (*COURSE, *PAPER)}
    builders = {"grocery": grocery, "movielens": movielens}
    summary = {}
    for name in names[group]:
        folder = DATA / name
        folder.mkdir(parents=True, exist_ok=True)
        meta = folder / "metadata.json"
        if meta.is_file() and all((folder / f"{phase}.csv").is_file() for phase in PHASES):
            summary[name] = json.loads(meta.read_text(encoding="utf-8"))
        else:
            build = builders.get(name, paper_data)
            summary[name] = build(folder)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["course", "paper", "all"], nargs="?", default="all")
    args = parser.parse_args()
    for info in prepare(args.group).values():
        counts = info["interactions"]
        print(f"{info['dataset']}  train={counts['train']:,}  dev={counts['dev']:,}  test={counts['test']:,}")
