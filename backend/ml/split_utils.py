"""학습/검증 나누기 공통 함수.

metadata.csv 에 split 열(train/valid)이 있으면 그대로 따르고,
없으면 예전처럼 화자 단위 GroupShuffleSplit(8:2)으로 나눕니다.
"""
import numpy as np


def split_indices(splits, X, y, groups, test_size=0.2, random_state=42):
    splits = np.array([(s or "").strip().lower() for s in splits])
    if len(splits) and set(splits) <= {"train", "valid"} and {"train", "valid"} <= set(splits):
        print("metadata.csv 의 split 열(train/valid)을 그대로 사용합니다.")
        return np.where(splits == "train")[0], np.where(splits == "valid")[0]
    from sklearn.model_selection import GroupShuffleSplit
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    return next(gss.split(X, y, groups))
