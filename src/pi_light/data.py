"""Pi Light: data. Refactored from the supplied notebooks."""

from .config import display, load_financial_dataset, np
from . import config as _cfg

# Mục 3 – Load/split một dataset trong queue
# Hàm này giữ đúng các biến df / split mà code gốc phía sau đang dùng.

def activate_dataset(dataset_key):
    pass  # runtime state is held in config

    _cfg.DATASET_KEY=dataset_key
    _cfg.DATASET_NAME=_cfg.DATASET_NAMES[dataset_key]
    _cfg.OUTPUT_DIR=_cfg.OUTPUT_ROOT/dataset_key
    _cfg.OUTPUT_DIR.mkdir(parents=True,exist_ok=True)

    print("\n"+"#"*100)
    print("DATASET:",_cfg.DATASET_NAME)
    print("OUTPUT:",_cfg.OUTPUT_DIR)
    print("#"*100)

    _cfg.df,_cfg.split=load_financial_dataset(dataset_key, _cfg.DATA_DIR, _cfg.OUTPUT_DIR)

    print("Samples:",len(_cfg.df))
    display(_cfg.df["label_name"].value_counts().rename_axis("label").to_frame("count"))

    for part in ["train","val","test"]:
        counts=np.bincount(_cfg.split[part]["y"],minlength=_cfg.NUM_CLASSES)
        print(part,len(_cfg.split[part]["y"]),counts)
        if (counts==0).any():
            raise RuntimeError(f"{_cfg.DATASET_NAME}/{part} thiếu class: {counts}")

    return _cfg.df,_cfg.split
