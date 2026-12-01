import pandas as pd
import pytest
from churn.features import add_tenure_bucket
 
def test_tenure_bucket_labels():
    df = pd.DataFrame({"tenure": [1, 13, 40]})
    out = add_tenure_bucket(df)
    assert list(out["bucket"]) == ["new", "mid", "loyal"]
 
def test_rejects_negative_tenure():
    with pytest.raises(ValueError):
        add_tenure_bucket(pd.DataFrame({"tenure": [-1]}))
 
def test_model_beats_baseline(trained_model, holdout):
    X, y = holdout
    assert trained_model.score(X, y) >= 0.80
