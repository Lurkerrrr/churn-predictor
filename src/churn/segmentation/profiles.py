"""Description of customer segments: size, typical customer and churn rate."""

import numpy as np
import pandas as pd

from churn.segmentation.clustering import CustomerSegmentation


def segment_profiles(
    segmentation: CustomerSegmentation, X: pd.DataFrame, y: pd.Series | None = None
) -> pd.DataFrame:
    """One row per segment: name, customers, share, medians of the clustering features,
    share of month-to-month contracts and, if churn labels are given, the churn rate."""
    segments = pd.Series(segmentation.predict(X), index=X.index, name="segment")
    groups = X.groupby(segments)
    table = pd.DataFrame({"name": pd.Series(segmentation.names)})
    table["customers"] = groups.size().reindex(table.index, fill_value=0).astype("int64")
    table["share"] = (table["customers"] / len(X)).round(4)
    for feature in segmentation.features:
        table[f"median_{feature}"] = groups[feature].median().round(2)
    if "Contract" in X.columns:
        table["month_to_month_share"] = (
            groups["Contract"]
            .apply(lambda contract: (contract == "Month-to-month").mean())
            .round(4)
        )
    if y is not None:
        table["churn_rate"] = (
            pd.Series(np.asarray(y), index=X.index).groupby(segments).mean().round(4)
        )
    table.index.name = "segment"
    return table
