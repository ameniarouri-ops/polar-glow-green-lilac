import sys
sys.path.insert(0, ".")

from src.data_loader import load_split
from src.config import ACTIVITY_LABELS

Xtr, ytr, gtr = load_split("train")
Xte, yte, gte = load_split("test")

print("Shapes:", Xtr.shape, Xte.shape)
print("Dtypes:", Xtr.dtypes.value_counts().to_dict())
print("NaN:", Xtr.isna().sum().sum(), Xte.isna().sum().sum())
print(ytr.map(ACTIVITY_LABELS).value_counts())
print("Subjects train/test:", gtr.nunique(), gte.nunique())
print("Overlap:", set(gtr) & set(gte))
print("Min/Max:", Xtr.values.min(), Xtr.values.max())
print("Duplicate columns:", Xtr.columns.duplicated().sum())