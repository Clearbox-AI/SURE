import pytest
import numpy as np
import polars as pl
import pandas as pd
from pathlib import Path
from sure import Preprocessor
from sure.utility import (compute_statistical_metrics, compute_mutual_info,
			  compute_utility_metrics_class, compute_utility_metrics_regr)
from sure.privacy import (distance_to_closest_record, dcr_stats, number_of_dcr_equal_to_zero, validation_dcr_test, 
			  adversary_dataset, membership_inference_test)
@pytest.fixture
def real_data():
    test_dir = Path(__file__).parent
    df = pl.read_csv(test_dir / "resources" / "dataset.csv")
    return df

@pytest.fixture
def synthetic_data():
    test_dir = Path(__file__).parent
    df = pl.read_csv(test_dir / "resources" / "synthetic_dataset.csv")
    return df

@pytest.fixture
def validation_data():
    test_dir = Path(__file__).parent
    df = pl.read_csv(test_dir / "resources" / "validation_dataset.csv")
    return df

def test_statistical_metrics(real_data, synthetic_data):
    """Test computation of statistical metrics between real and synthetic data"""    
    num_stats, cat_stats, _ = compute_statistical_metrics(real_data, synthetic_data)
    
    assert isinstance(num_stats, dict)

def test_mutual_info(real_data, synthetic_data):
    """Test computation of mutual information metrics"""
    preprocessor = Preprocessor(real_data, num_fill_null='forward', scaling='standardize')
    real_preprocessed = preprocessor.transform(real_data)
    synth_preprocessed = preprocessor.transform(synthetic_data)
    
    corr_real, corr_synth, corr_diff = compute_mutual_info(real_preprocessed, synth_preprocessed)
    
    assert corr_real.shape == corr_synth.shape

def test_privacy_metrics(real_data, synthetic_data, validation_data):
    """Test computation of privacy metrics"""    
    # Test DCR computations
    dcr_synth_train = distance_to_closest_record("synth_train", synthetic_data, real_data)
    dcr_synth_valid = distance_to_closest_record("synth_val", synthetic_data, validation_data)
        
    # Test DCR stats
    stats_train = dcr_stats("synth_train", dcr_synth_train)
    stats_valid = dcr_stats("synth_val", dcr_synth_valid)
        
    # Test validation
    share = validation_dcr_test(dcr_synth_train, dcr_synth_valid)
    assert isinstance(share['percentage'], float)
    assert 0 <= share['percentage'] <= 100

def test_membership_inference(real_data, synthetic_data, validation_data):
    """Test membership inference attack"""    
    adversary_df = adversary_dataset(real_data, validation_data)
    ground_truth = adversary_df["privacy_test_is_training"]
    
    mia_results = membership_inference_test(adversary_df, synthetic_data, ground_truth)
    
    assert isinstance(mia_results, dict)


# ---- regressions fixed after 0.2.16 ---------------------------------------

def _small_frames(n=240, seed=0):
    rng = np.random.default_rng(seed)
    def frame(k):
        x1 = rng.normal(size=k); x2 = rng.normal(size=k)
        return pd.DataFrame({"x1": x1, "x2": x2,
                             "y_num": 3 * x1 - x2 + rng.normal(scale=0.1, size=k),
                             "y_cat": np.where(x1 + x2 > 0, "yes", "no")})
    return frame(n), frame(n), frame(n // 2)


def test_dcr_text_columns_from_pandas():
    """Text columns of a pandas frame are categorical (pandas 3 no longer types them object)."""
    real = pd.DataFrame({"c": ["a", "b", "c", "a"], "n": [1.0, 2.0, 3.0, 4.0]})
    synth = pd.DataFrame({"c": ["a", "b", "z", "c"], "n": [1.0, 2.0, 3.0, 4.0]})
    dcr = distance_to_closest_record("other", synth, real, parallel=False, save_data=False)
    assert dcr.shape == (4,)
    assert dcr[0] == 0 and dcr[1] == 0          # exact copies
    assert dcr[2] > 0 and dcr[3] > 0            # a value the real data never pairs with that number


def test_dcr_more_than_256_categories_do_not_collide():
    """The codes of one column were kept in a byte, so the 1st, 257th and 513th value of a
    column were the same code: three different values at distance 0 from one another."""
    real = pd.DataFrame({"c": [f"v{i:04d}" for i in range(600)]})
    dcr = distance_to_closest_record("other", real, real.iloc[[0]], parallel=False, save_data=False)
    assert dcr[0] == 0
    assert (dcr[1:] == 1.0).all()               # with 8-bit codes, rows 256 and 512 came out 0


@pytest.mark.parametrize("as_polars", [False, True])
@pytest.mark.parametrize("predictions", [False, True])
def test_utility_metrics_regression_runs(as_polars, predictions):
    """It raised for pandas targets (.to_pandas) and for polars ones (pd.concat)."""
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeRegressor
    train, synth, test = _small_frames()
    conv = (lambda d: pl.from_pandas(d)) if as_polars else (lambda d: d)
    X = lambda d: conv(d[["x1", "x2"]]); y = lambda d: conv(d[["y_num"]])["y_num"]
    out = compute_utility_metrics_regr(X(train), X(synth), X(test), y(train), y(synth), y(test),
                                       regressors=[LinearRegression, DecisionTreeRegressor],
                                       predictions=predictions, save_data=False)
    assert len(out) == (5 if predictions else 3)
    models_real = out[0].to_pandas() if as_polars else out[0]
    assert len(models_real) == 2
    if predictions:
        pred = out[3].to_pandas() if as_polars else out[3]
        assert pred.columns[0] == "Ground truth" and len(pred) == len(test)


def test_utility_metrics_classification_roc_auc_with_text_labels():
    """ROC AUC was empty whenever the labels were text."""
    from sklearn.linear_model import LogisticRegression
    train, synth, test = _small_frames()
    X = lambda d: d[["x1", "x2"]]
    real, synthetic, _ = compute_utility_metrics_class(X(train), X(synth), X(test), train["y_cat"], synth["y_cat"], test["y_cat"],
                                                       classifiers=[LogisticRegression], save_data=False)
    auc = real["ROC AUC Real"].iloc[0]
    assert auc is not None and 0.9 < auc <= 1.0


def test_detection_with_brackets_in_category_values():
    """The one-hot column names carry the values of the data: "<50" or "[0, 10)" as a
    category made XGBoost refuse the column names."""
    from sure.utility import detection
    rng = np.random.default_rng(0)
    def frame(k, p):
        return pd.DataFrame({"x": rng.normal(size=k),
                             "band": rng.choice(["<50", "[50, 70)", ">=70"], size=k, p=p)})
    out = detection(frame(300, [.5, .3, .2]), frame(300, [.2, .3, .5]), save_data=False)
    assert 0 <= out["ROC_AUC"] <= 1
    assert set(out["feature_importances"]) == {"x", "band"}


def test_models_that_need_a_rows_by_rows_matrix_are_left_out():
    from sure._lazypredict import REGRESSORS, CLASSIFIERS
    names = {name for name, _ in REGRESSORS} | {name for name, _ in CLASSIFIERS}
    assert not names & {"GaussianProcessRegressor", "KernelRidge", "GaussianProcessClassifier"}


def test_quick_model_lists():
    tr, sy, te = _small_frames()
    X = lambda d: d[["x1", "x2"]]
    regr = compute_utility_metrics_regr(X(tr), X(sy), X(te), tr["y_num"], sy["y_num"], te["y_num"],
                                        regressors="quick", save_data=False)
    y = lambda d: (d["y_cat"] == "yes").astype(int)      # XGBClassifier does not take text labels
    clas = compute_utility_metrics_class(X(tr), X(sy), X(te), y(tr), y(sy), y(te),
                                         classifiers="quick", save_data=False)
    for tables, n in ((regr, 6), (clas, 5)):
        assert len(tables[0]) == n and len(tables[1]) == n


def test_lightgbm_is_in_the_tables():
    """Its fit was called with arguments a Pipeline refuses; the error was swallowed."""
    tr, sy, te = _small_frames()
    X = lambda d: d[["x1", "x2"]]
    regr = compute_utility_metrics_regr(X(tr), X(sy), X(te), tr["y_num"], sy["y_num"], te["y_num"], save_data=False)
    clas = compute_utility_metrics_class(X(tr), X(sy), X(te), tr["y_cat"], sy["y_cat"], te["y_cat"], save_data=False)
    assert "LGBMRegressor" in regr[0].index and "LGBMRegressor" in regr[1].index
    assert "LGBMClassifier" in clas[0].index and "LGBMClassifier" in clas[1].index


def _holdout_frames(n_train, n_holdout, seed=0, coarse=False):
    rng = np.random.default_rng(seed)
    def frame(k):
        if coarse:   # few values per column: most rows are identical to another row
            return pd.DataFrame({"a": rng.integers(0, 3, k).astype(float), "b": rng.choice(["x", "y", "z"], k)})
        return pd.DataFrame({"a": rng.normal(size=k), "b": rng.normal(size=k), "c": rng.choice(["x", "y", "z"], k)})
    return frame(n_train), frame(n_holdout), frame(n_train)


@pytest.mark.parametrize("coarse", [False, True])
def test_holdout_dcr_test_is_50_without_a_leak(coarse):
    """Synthetic rows drawn independently of both sets, 80/20 split: validation_dcr_test
    answers about 80 (sizes) or, where every synthetic row is at distance 0 from both sets,
    100 and "exact copy of the training dataset"; the answer is 50."""
    from sure.privacy import holdout_dcr_test
    train, holdout, synth = _holdout_frames(1600, 400, coarse=coarse)
    out = holdout_dcr_test(synth, train, holdout, parallel=False, save_data=False)
    assert 44 < out["percentage"] < 56
    assert out["rows_compared"] == 400 and out["draws"] == 10
    assert abs(out["closer_to_train"] + out["ties"] + out["closer_to_holdout"] - 100) < 0.01
    old = validation_dcr_test(
        distance_to_closest_record("synth_train", synth.copy(), train.copy(), parallel=False, save_data=False),
        distance_to_closest_record("synth_val", synth.copy(), holdout.copy(), parallel=False, save_data=False),
        save_data=False)["percentage"]
    assert (old == 100) if coarse else (old > 70)
    assert ("ties" in out["warnings"]) == coarse


def test_holdout_dcr_test_sees_a_leak():
    """Synthetic rows that are training rows with a little noise are closer to the training set."""
    from sure.privacy import holdout_dcr_test
    train, holdout, _ = _holdout_frames(1600, 400)
    synth = train.sample(800, random_state=1).reset_index(drop=True)
    synth["a"] = synth["a"] + np.random.default_rng(2).normal(scale=1e-3, size=len(synth))
    out = holdout_dcr_test(synth, train, holdout, parallel=False, save_data=False)
    assert out["percentage"] > 60       # each cut keeps a quarter of the training rows
    same = holdout_dcr_test(synth, train.iloc[:400], train.iloc[:400], parallel=False, save_data=False)
    assert same["percentage"] == 50 and same["ties"] == 100 and same["draws"] == 1


def test_dcr_missing_value_is_not_equal_to_everything():
    """A missing number counted 0 against any number, a numeric column with one missing
    value counted 0 for every pair of rows, and a missing category was equal to any
    category the first table does not have: rows that share only their blanks were clones."""
    real = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [10.0, 20.0, 30.0, np.nan], "c": ["a", "b", "a", "z"]})
    synth = pd.DataFrame({"x": [np.nan, 2.0, 4.0], "y": [10.0, 20.0, np.nan], "c": ["a", None, "z"]})
    dcr = distance_to_closest_record("other", synth, real, parallel=False, save_data=False)
    assert dcr[0] == pytest.approx(1 / 3)       # (missing, 10, a) against (1, 10, a): x differs
    assert dcr[1] == pytest.approx(1 / 3)       # (2, 20, missing) against (2, 20, b): c differs
    assert dcr[2] == 0                          # (4, missing, z) is the fourth real row
    assert number_of_dcr_equal_to_zero("other", dcr, save_data=False) == 1


def test_dcr_without_missing_values_is_unchanged():
    rng = np.random.default_rng(0)
    frame = lambda k: pd.DataFrame({"x": rng.normal(size=k), "y": rng.integers(0, 50, k).astype(float),
                                    "c": rng.choice(list("abcdef"), k)})
    real, synth = frame(300), frame(200)
    dcr = distance_to_closest_record("other", synth, real, parallel=False, save_data=False)
    X = synth[["x", "y"]].to_numpy()[:, None, :]; Y = real[["x", "y"]].to_numpy()[None, :, :]
    both = pd.concat([real, synth])
    spans = (both[["x", "y"]].max() - both[["x", "y"]].min()).to_numpy()
    gower = (np.abs(X - Y) / spans).sum(axis=2) + (synth["c"].to_numpy()[:, None] != real["c"].to_numpy()[None, :])
    assert np.allclose(dcr, gower.min(axis=1) / 3, atol=1e-5)
