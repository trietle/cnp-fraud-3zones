"""Train-only preprocessing.

encoding="frequency" (default): frequency encoding of categoricals plus median imputation.
encoding="ordinal" (Tier 1): categoricals become integer codes 1..K by train frequency.
    impute=False  trees: codes and numerics keep NaN. Unseen and missing categories are NaN.
    impute=True   embedding nets: unseen, missing and rare (< min_count) categories get code 0,
                  numerics get median imputation. Code columns come first and are never
                  standardized. Dataset.cat_cardinalities lists the embedding table sizes.
    missing_indicator  adds one 0/1 column per distinct train missingness pattern of the numeric
                  columns (impute=True only). They are placed last and never scaled.
    numeric_transform="quantile" maps numerics to a normal distribution with train quantiles. The
                quantile subsample uses random_state=prep_seed (95), the same for every train seed.
    Categorical columns keep the column order of the data.
    log1p_cols  numeric columns that get log(1 + x) after imputation and before scaling. Meant for
                skewed positive columns such as TransactionAmt. Trees do not need it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fraud_exp.data.loading import ID_COL, TARGET, TIME_COL, Dataset
from fraud_exp.data.validation import check_features_no_target

MISSING = "__MISSING__"
DEFAULT_EXTRA_CAT = ["card1", "card2", "card3", "card5", "addr1", "addr2"]


D_COLS = [f"D{i}" for i in (*range(1, 9), *range(10, 16))]   # D9 is not a time gap


def add_features(df: pd.DataFrame, d_gaps: bool = True) -> pd.DataFrame:
    """Row-wise features. Each row uses only its own values, so train, val and test can differ
    in nothing but their rows. A source column that is missing (another dataset) is skipped.

    time     hour and dow of TransactionDT (relative, the start date is unknown)
    amount   amt_log and amt_cents (fractional part, a hint of foreign currency)
    D gaps   D{x}n = day - D{x} replaces D{x} when the data has more than one D column.
             D{x} counts days since an event and grows with time. D{x}n is the calendar day
             of that event and stays comparable across windows. d_gaps=False keeps the raw D{x}
             columns (Tier 1 of the Colab notebook). D{x}n is a calendar day, so on a chronological
             split many val and test rows lie above the train maximum.
    strings  email provider and suffix, device name, OS name, browser name
    """
    new = {}
    if TIME_COL in df:
        t = df[TIME_COL].to_numpy()
        new["hour"] = (t // 3600) % 24
        new["dow"] = (t // 86400) % 7
    if "TransactionAmt" in df:
        amt = df["TransactionAmt"]
        new["amt_log"] = np.log1p(amt)
        new["amt_cents"] = (amt - np.floor(amt)).round(3)
    present = [c for c in D_COLS if c in df]
    # D1 alone (Sparkov) would give a card id
    use_d = d_gaps and TIME_COL in df and len(present) > 1
    if use_d:
        day = df[TIME_COL] // 86400
        for c in present:
            new[f"{c}n"] = day - df[c]
    for c in ("P_emaildomain", "R_emaildomain"):
        if c in df:
            s = df[c].astype("object").where(df[c].notna()).str.lower()
            new[f"{c}_provider"] = s.str.split(".").str[0]
            new[f"{c}_suffix"] = s.str.split(".").str[-1]
    if "DeviceInfo" in df:
        s = df["DeviceInfo"].astype("object").where(df["DeviceInfo"].notna()).str.lower()
        name = s.str.split(r"[-\s/]|build", n=1, regex=True).str[0]
        new["device_name"] = name.str.replace(r"^rv:.*$", "rv", regex=True)   # rv:57.0 is a version
    if "id_30" in df:
        s = df["id_30"].astype("object").where(df["id_30"].notna()).str.lower()
        new["os_name"] = s.str.split(" ").str[0]
    if "id_31" in df:
        s = df["id_31"].astype("object").where(df["id_31"].notna()).str.lower()
        new["browser_name"] = s.str.replace(r"\s*\d.*$", "", regex=True)
    out = df.drop(columns=present) if use_d else df
    return pd.concat([out, pd.DataFrame(new, index=df.index)], axis=1)


@dataclass
class Preprocessor:
    use_time: bool = False
    d_gaps: bool = True           # D{x}n = day - D{x} in place of the raw D{x} (add_features)
    standardize: bool = False
    drop_regex: list[str] = field(default_factory=list)   # feature-group ablation
    encoding: str = "frequency"   # frequency or ordinal
    impute: bool = True           # median imputation of numerics (False keeps NaN for trees)
    min_count: int = 1            # ordinal only: categories rarer than this are treated as unseen
    missing_indicator: bool = False
    numeric_transform: str = "standard"   # standard (uses `standardize`) or quantile
    log1p_cols: list[str] = field(default_factory=list)
    prep_seed: int = 95           # quantile subsample seed, fixed for all train seeds
    extra_categorical: list[str] = field(default_factory=lambda: list(DEFAULT_EXTRA_CAT))
    cat_cols: list[str] = field(default_factory=list)
    num_cols: list[str] = field(default_factory=list)
    freq: dict[str, dict[str, float]] = field(default_factory=dict)
    codes: dict[str, dict[str, int]] = field(default_factory=dict)
    ind_cols: list[str] = field(default_factory=list)       # names of indicator columns
    ind_src: dict[str, str] = field(default_factory=dict)   # indicator name -> source column
    quantile: object = None
    medians: dict[str, float] = field(default_factory=dict)
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)
    fitted: bool = False

    @property # can call the method as variable e.g prep.feature_names
    def feature_names(self) -> list[str]:
        return self.cat_cols + self.num_cols + self.ind_cols

    @property
    def cat_cardinalities(self) -> list[int] | None:
        """Embedding table sizes (code 0 is unknown). None unless codes feed an embedding net."""
        if self.encoding == "ordinal" and self.impute:
            return [len(self.codes[c]) + 1 for c in self.cat_cols]
        return None

    @staticmethod
    def _key(s: pd.Series) -> pd.Series:
        return s.astype(object).where(s.notna(), MISSING).astype(str)

    def fit(self, train: pd.DataFrame) -> Preprocessor:
        """Fit on TRAIN only."""
        train = add_features(train, self.d_gaps)
        excluded = {ID_COL, TARGET} | (set() if self.use_time else {TIME_COL})
        cols = [c for c in train.columns if c not in excluded]
        if self.drop_regex:
            pats = [re.compile(r) for r in self.drop_regex]
            cols = [c for c in cols if not any(p.fullmatch(c) for p in pats)]
        obj = {c for c in cols if train[c].dtype == object or str(train[c].dtype) == "str"}
        extra = set(self.extra_categorical)
        # Categorical columns keep the column order of the data, as in the Colab notebook.
        self.cat_cols = [c for c in cols if c in obj or c in extra]
        if self.encoding not in ("frequency", "ordinal"):
            raise ValueError(f"unknown encoding {self.encoding}")
        self.freq, self.codes = {}, {}
        for c in self.cat_cols:
            counts = self._key(train[c]).value_counts()
            if self.encoding == "frequency":
                self.freq[c] = (counts / len(train)).to_dict()
            else:
                kept = counts[(counts >= self.min_count) & (counts.index != MISSING)]
                order = sorted(kept.items(), key=lambda kv: (-kv[1], kv[0]))
                self.codes[c] = {k: i + 1 for i, (k, _) in enumerate(order)}
        nums = [c for c in cols if c not in self.cat_cols]
        self.num_cols = [c for c in nums if train[c].notna().any()]
        self.medians = {c: float(train[c].median()) for c in self.num_cols}
        for c in self.log1p_cols:
            if c in self.num_cols and train[c].min() < 0:
                raise ValueError(f"log1p_cols: {c} has negative values in train")
        self.ind_cols, self.ind_src = [], {}
        if self.missing_indicator and self.impute:
            seen: set[bytes] = set()
            for c in self.num_cols:
                m = train[c].isna().to_numpy()
                if not m.any():
                    continue
                key = m.tobytes()
                if key in seen:
                    continue   # same missingness pattern as an earlier column
                seen.add(key)
                self.ind_cols.append(f"{c}__isna")
                self.ind_src[f"{c}__isna"] = c
        if self.numeric_transform == "quantile":
            from sklearn.preprocessing import QuantileTransformer

            enc = self._encode(train)[self.num_cols]
            self.quantile = QuantileTransformer(
                n_quantiles=1000, output_distribution="normal", subsample=200_000,
                random_state=self.prep_seed).fit(enc.to_numpy())
        elif self.standardize:
            enc = self._encode(train)[self._scaled_cols()]
            self.means = enc.mean().to_dict()
            self.stds = enc.std().replace(0, 1.0).fillna(1.0).to_dict()
        self.fitted = True
        check_features_no_target(self.feature_names)
        return self

    def _scaled_cols(self) -> list[str]:
        """Code columns are indices, so only numerics are scaled in ordinal mode."""
        return self.num_cols if self.encoding == "ordinal" else self.cat_cols + self.num_cols

    def _encode(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for c in self.cat_cols:
            s = self._key(df[c])
            if self.encoding == "frequency":
                out[c] = s.map(self.freq[c]).fillna(0.0).astype("float32").to_numpy()
            else:
                enc = s.map(self.codes[c])
                out[c] = (enc.fillna(0.0) if self.impute else enc).astype("float32").to_numpy()
        for c in self.num_cols:
            v = df[c].fillna(self.medians[c]) if self.impute else df[c]
            if c in self.log1p_cols:
                v = np.log1p(v.astype("float32").clip(lower=0))   # float32 as in the notebook
            out[c] = v.astype("float32").to_numpy()
        for name, src in self.ind_src.items():
            out[name] = df[src].isna().astype("float32").to_numpy()
        return pd.DataFrame(out, index=df.index)

    def transform(self, df: pd.DataFrame, name: str = "") -> Dataset:
        if not self.fitted:
            raise RuntimeError("Preprocessor must be fitted on train first")
        X = self._encode(add_features(df, self.d_gaps))
        if self.numeric_transform == "quantile":
            q = self.quantile.transform(X[self.num_cols].to_numpy())
            X[self.num_cols] = q.astype("float32")
        elif self.standardize:
            for c in self._scaled_cols():
                X[c] = ((X[c] - self.means[c]) / self.stds[c]).astype("float32")
        return self.dataset(X, df, name)

    def dataset(self, X: pd.DataFrame, df: pd.DataFrame, name: str = "") -> Dataset:
        """Wrap transformed features X of the rows df. Also used when X comes from the cache."""
        return Dataset(X=X, y=df[TARGET].to_numpy(), ids=df[ID_COL].to_numpy(), name=name,
                       cat_cardinalities=self.cat_cardinalities,
                       n_indicators=len(self.ind_cols),
                       cat_columns=list(self.cat_cols) if self.encoding == "ordinal" else None)
