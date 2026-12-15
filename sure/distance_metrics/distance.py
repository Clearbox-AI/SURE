import pyximport
import os
import warnings as _warnings
from multiprocessing import Pool

import numpy  as np
import pandas as pd
import polars as pl
from sklearn.preprocessing import OrdinalEncoder

from typing import Dict, List, Tuple, Union
int_type    = Union[int, np.int8, np.uint8, np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64]
float_type  = Union[float, np.float16, np.float32, np.float64]

from ..report_generator.report_generator import _save_to_json

from sure import _drop_cols

try:
    # the routine compiled when the package was built
    from sure.distance_metrics.gower_matrix_c import gower_matrix_c
except ImportError:
    # a source checkout: compile it now. pyximport keeps what it compiles in one
    # folder per user (~/.pyxbld), shared by every copy of SURE on the machine.
    pyximport.install(setup_args={"include_dirs": np.get_include()})
    from sure.distance_metrics.gower_matrix_c import gower_matrix_c


def _polars_to_pandas(dataframe: pl.DataFrame | pl.LazyFrame):
    if isinstance(dataframe, pl.DataFrame):
        dataframe = dataframe.to_pandas()
    if isinstance(dataframe, pl.LazyFrame):
        dataframe = dataframe.collect().to_pandas()
    return dataframe

def _gower_matrix(
                X_categorical: np.ndarray,
                X_numerical: np.ndarray,
                Y_categorical: np.ndarray,
                Y_numerical: np.ndarray,
                numericals_ranges: np.ndarray,
                features_weight_sum: float,
                fill_diagonal: bool,
                first_index: int = -1,
            ) -> np.ndarray:
    """
    _summary_

    Parameters
    ----------
    X_categorical : np.ndarray
        2D array containing only the categorical features of the X dataframe as uint32 values, shape (x_rows, cat_features).
    X_numerical : np.ndarray
        2D array containing only the numerical features of the X dataframe as float32 values, shape (x_rows, num_features).
    Y_categorical : np.ndarray
        2D array containing only the categorical features of the Y dataframe as uint32 values, shape (y_rows, cat_features).
    Y_numerical : np.ndarray
        2D array containing only the numerical features of the Y dataframe as float32 values, shape (y_rows, num_features).
    numericals_ranges : np.ndarray
        1D array containing the range (max-min) of each numerical feature as float32 values, shap (num_features,).
    features_weight_sum : float
        Sum of the feature weights used for the final average computation (usually it's just the number of features, each
        feature has a weigth of 1).
    fill_diagonal : bool
       Whether to fill the matrix diagonal values with a value larger than 1 (5.0). It must be True to get correct values
       if your computing the matrix just for one dataset (comparing a dataset with itself), otherwise you will get DCR==0
       for each row because on the diagonal you will compare a pair of identical instances.
    first_index : int, optioanl
        This is required only in case of parallel computation: the computation will occur batch by batch so ther original
        diagonal values will no longer be on the diagonal on each batch. We use this index to fill correctly the diagonal
        values. If -1 it's assumed there's no parallel computation, by default -1

    Returns
    -------
    np.ndarray
        1D array containing the Distance to the Closest Record for each row of x_dataframe shape (x_dataframe rows, )
    """
    return gower_matrix_c(
        X_categorical,
        X_numerical,
        Y_categorical,
        Y_numerical,
        numericals_ranges,
        features_weight_sum,
        fill_diagonal,
        first_index,
    )

def distance_to_closest_record(
                        dcr_name: str,
                        x_dataframe: pd.DataFrame | pl.DataFrame | pl.LazyFrame,
                        y_dataframe: pd.DataFrame | pl.DataFrame | pl.LazyFrame = None,
                        feature_weights: np.ndarray | List = None,
                        parallel: bool = True,
                        save_data: bool = True,
                        path_to_json: str = ""
                    ) -> np.ndarray:
    """
    Compute the distancees to closest record of dataframe X from dataframe Y using 
    a modified version of the Gower's distance. 
    The two dataframes may contain mixed datatypes (numerical and categorical).

    Paper references:
    * A General Coefficient of Similarity and Some of Its Properties, J. C. Gower
    * Dimensionality Invariant Similarity Measure, Ahmad Basheer Hassanat

    Parameters
    ----------
    dcr_name : str
        Name with which the DCR will be saved with in the JSON file used to generate the final report.
        Can be one of the following:
            - synth_train
            - synth_val
            - other
    x_dataframe : pd.DataFrame
        A dataset containing numerical and categorical data.
    categorical_features : List
        List of booleans that indicates which features are categorical.
        If categoricals_features[i] is True, feature i is categorical.
        Must have same length of x_dataframe.columns.
    y_dataframe : pd.DataFrame, optional
        Another dataset containing numerical and categorical data, by default None.
        It must contains the same columns of x_dataframe.
        If None, the distance matrix is computed between x_dataframe and x_dataframe
    feature_weights : List, optional
        List of features weights to use computing distances, by default None.
        If None, each feature weight is 1.0
    parallel : Boolean, optional
        Whether to enable the parallelization to compute Gower matrix, by default True
    save_data : bool
        If True, saves the DCR information into the JSON file used to generate the final report.
    path_to_json : str
        Path to the JSON file used to generate the final report.

    Returns
    -------
    np.ndarray
        1D array containing the Distance to the Closest Record for each row of x_dataframe
        shape (x_dataframe rows, )

    Raises
    ------
    TypeError
        If dc_name is not one of the names listed above.
    TypeError
        If X and Y don't have the same (number of) columns.
    """
    if dcr_name != "synth_train" and dcr_name != "synth_val" and dcr_name != "other":
        raise TypeError("dcr_name must be one of the following:\n    -\"synth_train\"\n    -\"synth_val\"\n    -\"other\"")

    # Converting X Dataset to pd.DataFrame
    X = _polars_to_pandas(x_dataframe)
      
    # Convert any temporal features to int
    temporal_columns = X.select_dtypes(include=['datetime']).columns
    X[temporal_columns] = X[temporal_columns].astype('int64')
  
    # If a second dataframe is provided, the distances are calculated using it; otherwise, they are calculated within X itself.
    if y_dataframe is None:
        Y = X
        fill_diagonal = True
    else:
        # Converting X Dataset into pd.DataFrame
        Y = _polars_to_pandas(y_dataframe)
        fill_diagonal = False
        Y[temporal_columns] = Y[temporal_columns].astype('int64')

    # Drop columns that are present in Y but are missing in X and vice versa
    X, Y = _drop_cols(X, Y)
    
    if not isinstance(X, np.ndarray):
        if not np.array_equal(X.columns, Y.columns):
            raise TypeError("X and Y dataframes have different columns.")
    else:
        if not X.shape[1] == Y.shape[1]:
            raise TypeError("X and Y arrays have different number of columns.")
        
    # Get categorical features
    # Every column that is not a number is categorical. Comparing the dtypes with
    # pl.Utf8 only matched pandas' object columns; pandas 3 gives text its own dtype.
    categorical_features = np.array([not pd.api.types.is_numeric_dtype(t) for t in X.dtypes])

    # Both datafrmaes are turned into numpy arrays
    if not isinstance(X, np.ndarray):
        X = np.asarray(X)
    if not isinstance(Y, np.ndarray):
        Y = np.asarray(Y)

    X_categorical = X[:, categorical_features]
    Y_categorical = Y[:, categorical_features]

    if feature_weights is None:
        # If no weights are specified, all weights are 1
        feature_weights = np.ones(X.shape[1])
    else:
        feature_weights = np.array(feature_weights)

    # The sum of the weights is necessary to compute the mean value in the end (division)
    weight_sum = feature_weights.sum().astype("float32")

    # Perform label encoding on categorical features of X and Y
    if categorical_features.any():
        # Category codes are 32-bit: in 8 bits the codes above 255 wrapped, so two
        # different values of a column with more than 256 of them could compare
        # equal and the distance came out too small. Encoded as int64 and then
        # cast, because NumPy 2 refuses to write the -1 of an unknown or missing
        # value into an unsigned type directly.
        encoder = OrdinalEncoder(
            handle_unknown='use_encoded_value', 
            dtype="int64", 
            unknown_value=-1, 
            encoded_missing_value=-1
        )

        # Apply the encoder on all categorical columns at once
        # Categorical feature matrix of X (num_rows_X x num_cat_feat)
        # Fitted on both tables: fitted on X alone, a value of Y that X does not have got
        # the code of a missing value, and a missing value of X was "equal" to it.
        encoder.fit(np.concatenate((X_categorical, Y_categorical)))
        X_categorical = encoder.transform(X_categorical).astype("uint32")
        # Categorical feature matrix of Y (num_rows_Y x num_cat_feat)
        Y_categorical = encoder.transform(Y_categorical).astype("uint32")
    else:
        X_categorical = X_categorical.astype("uint32")
        Y_categorical = Y_categorical.astype("uint32")   

    # Numerical feature matrix of X (num_rows_X x num_num_feat)
    X_numerical = X[:, np.logical_not(categorical_features)].astype("float32")

    # Numerical feature matrix ofMatrice delle feature numeriche di Y (num_rows_Y x num_num_feat)
    Y_numerical = Y[:, np.logical_not(categorical_features)].astype("float32")

    # The range of the numerical features is necessary for the way Gower distances are calculated.
    # I find the minimum and maximum for each numerical feature by concatenating X and Y, and then 
    # calculate the range by subtracting all the minimum values from the maximum values.

    # Over the values that are present: with amin/amax one missing value made the range
    # of its column NaN, and the whole column then counted 0 in every distance.
    both_numerical = np.concatenate((X_numerical, Y_numerical))
    if both_numerical.shape[1]:
        with np.errstate(all="ignore"), _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)     # a column with no value at all
            numericals_ranges = np.nanmax(both_numerical, axis=0) - np.nanmin(both_numerical, axis=0)
        # a constant or an empty column: every difference is 0, any range will do
        numericals_ranges[~(numericals_ranges > 0)] = 1.0
    else:
        numericals_ranges = np.zeros(0, dtype="float32")
    numericals_ranges = numericals_ranges.astype("float32")

    X_rows = X.shape[0]

    """
    Perform a parallel calculation on a DataFrame by dividing the data into chunks
    and distributing the chunks across multiple CPUs (all the ones available CPUs except one).
    divide the total number of rows in X by the number of CPUs used to determine the size of the chunks on 
    which the parallel calculation is performed. 
    The for loop with index executes the actual calculation, and index is passed to fill the value that 
    corresponds to the distance from the same instance in case of calculation on a single DataFrame 
    (fill_diagonal == True).
    """
    if parallel:
        result_objs = []
        number_of_cpus = os.cpu_count() - 1
        chunk_size = int(X_rows / number_of_cpus)
        chunk_size = chunk_size if chunk_size > 0 else 1
        with Pool(processes=number_of_cpus) as pool:
            for index in range(0, X_rows, chunk_size):
                result = pool.apply_async(
                    _gower_matrix,
                    (
                        X_categorical[index : index + chunk_size],
                        X_numerical[index : index + chunk_size],
                        Y_categorical,
                        Y_numerical,
                        numericals_ranges,
                        weight_sum,
                        fill_diagonal,
                        index,
                    ),
                )
                result_objs.append(result)
            results = [result.get() for result in result_objs]
        dcr = np.concatenate(results)
    else:
        dcr = _gower_matrix(
                    X_categorical,
                    X_numerical,
                    Y_categorical,
                    Y_numerical,
                    numericals_ranges,
                    weight_sum,
                    fill_diagonal,
                )
    if save_data:
        _save_to_json("dcr_"+dcr_name, dcr, path_to_json)
    return dcr
    
def dcr_stats(dcr_name: str, 
              distances_to_closest_record: np.ndarray,
              save_data: bool = True,
              path_to_json: str = "") -> Dict:
    """
    This function returns the statisitcs for an array containing DCR computed previously.

    Parameters
    ----------
    dcr_name : str
        Name with which the DCR will be saved with in the JSON file used to generate the final report.
        Can be one of the following:
            - synth_train
            - synth_val
            - other
    distances_to_closest_record : np.ndarray
        A 1D-array containing the Distance to the Closest Record for each row of a dataframe
        shape (dataframe rows, )
    save_data : bool
        If True, saves the DCR information into the JSON file used to generate the final report.
    path_to_json : str
        Path to the JSON file used to generate the final report.

    Returns
    -------
    Dict
        A dictionary containing mean and percentiles of the given DCR array.
    """
    if dcr_name != "synth_train" and dcr_name != "synth_val" and dcr_name != "other":
        raise TypeError("dcr_name must be one of the following:\n    -\"synth_train\"\n    -\"synth_val\"\n    -\"other\"")

    dcr_mean = np.mean(distances_to_closest_record)
    dcr_percentiles = np.percentile(distances_to_closest_record, [0, 25, 50, 75, 100])
    dcr_stats = {
        "mean": dcr_mean.item(),
        "min": dcr_percentiles[0].item(),
        "25%": dcr_percentiles[1].item(),
        "median": dcr_percentiles[2].item(),
        "75%": dcr_percentiles[3].item(),
        "max": dcr_percentiles[4].item(),
    }
    if save_data:
        _save_to_json("dcr_"+dcr_name+"_stats", dcr_stats, path_to_json)
    return dcr_stats

def number_of_dcr_equal_to_zero(dcr_name: str, 
                                distances_to_closest_record: np.ndarray,
                                save_data: bool = True,
                                path_to_json: str = "") -> int_type:
    """
    Return the number of 0s in the given DCR array, that is the number of duplicates/clones detected.

    Parameters
    ----------
    distances_to_closest_record : np.ndarray
        A 1D-array containing the Distance to the Closest Record for each row of a dataframe
        shape (dataframe rows, )
    save_data : bool
        If True, saves the DCR information into the JSON file used to generate the final report.
    path_to_json : str
        Path to the JSON file used to generate the final report.

    Returns
    -------
    int
        The number of 0s in the given DCR array.
    """
    if dcr_name != "synth_train" and dcr_name != "synth_val" and dcr_name != "other":
        raise TypeError("dcr_name must be one of the following:\n    -\"synth_train\"\n    -\"synth_val\"\n    -\"other\"")

    zero_values_mask = distances_to_closest_record == 0.0
    if save_data:
        _save_to_json("dcr_"+dcr_name+"_num_of_zeros", zero_values_mask.sum(), path_to_json)
    return zero_values_mask.sum()

# def dcr_histogram(
#             dcr_name: str,
#             distances_to_closest_record: np.ndarray, 
#             bins: int = 20, 
#             scale_to_100: bool = True,
#             save_data: bool = True,
#             path_to_json: str = ""
#         ) -> Dict:
#     """
#     Compute the histogram of a DCR array: the DCR values equal to 0 are extracted before the
#     histogram computation so that the first bar represent only the 0 (duplicates/clones)
#     and the following bars represent the standard bins (with edge) of an histogram.

#     Parameters
#     ----------
#     distances_to_closest_record : np.ndarray
#         A 1D-array containing the Distance to the Closest Record for each row of a dataframe
#         shape (dataframe rows, )
#     bins : int, optional
#         _description_, by default 20
#     scale_to_100 : bool, optional
#         Wheter to scale the histogram bins between 0 and 100 (instead of 0 and 1), by default True

#     Returns
#     -------
#     Dict
#         A dict containing the following items:
#             * bins, histogram bins detected as string labels.
#               The first bin/label is 0 (duplicates/clones), then the format is [inf_edge, sup_edge).
#             * count, histogram values for each bin in bins
#             * bins_edge_without_zero, the bin edges as returned by the np.histogram function without 0.
#     """
#     if dcr_name != "synth_train" and dcr_name != "synth_val" and dcr_name != "other":
#         raise TypeError("dcr_name must be one of the following:\n    -\"synth_train\"\n    -\"synth_val\"\n    -\"other\"")

#     range_bins_with_zero = ["0.0"]
#     number_of_dcr_zeros = number_of_dcr_equal_to_zero(dcr_name, distances_to_closest_record)
#     dcr_non_zeros = distances_to_closest_record[distances_to_closest_record > 0]
#     counts_without_zero, bins_without_zero = np.histogram(
#         dcr_non_zeros, bins=bins, range=(0.0, 1.0), density=False
#     )
#     if scale_to_100:
#         scaled_bins_without_zero = bins_without_zero * 100
#     else:
#         scaled_bins_without_zero = bins_without_zero

#     range_bins_with_zero.append("(0.0-{:.2f})".format(scaled_bins_without_zero[1]))
#     for i, left_edge in enumerate(scaled_bins_without_zero[1:-2]):
#         range_bins_with_zero.append(
#             "[{:.2f}-{:.2f})".format(left_edge, scaled_bins_without_zero[i + 2])
#         )
#     range_bins_with_zero.append(
#         "[{:.2f}-{:.2f}]".format(
#             scaled_bins_without_zero[-2], scaled_bins_without_zero[-1]
#         )
#     )

#     counts_with_zero = np.insert(counts_without_zero, 0, number_of_dcr_zeros)

#     dcr_hist = {
#         "bins": range_bins_with_zero,
#         "counts": counts_with_zero.tolist(),
#         "bins_edge_without_zero": bins_without_zero.tolist(),
#     }
    
#        if save_data:
#        _save_to_json("dcr_"+dcr_name+"_hist", dcr_hist, path_to_json)
#     return dcr_hist

def validation_dcr_test(
                dcr_synth_train: np.ndarray, 
                dcr_synth_validation: np.ndarray,
                save_data: bool = True,
                path_to_json: str = ""
            ) -> float_type:
    """
    .. note::
        The 50% below holds only when the training and the validation set have the same number
        of rows and no synthetic row is at the same distance from both. With an 80/20 split and
        no leak the percentage is about 80; where many rows are identical it falls well under 50.
        :func:`holdout_dcr_test` takes the three tables and corrects for both.

    - If the returned percentage is close to (or smaller than) 50%, then the synthetic datset's records are equally close to the original training set and to the validation set.
      In this casse the synthetic data does not allow to conjecture whether a record was or was not contained in the training dataset.
    - If the returned percentage is greater than 50%, then the synthetic datset's records are closer to the training set than to the validation set, indicating 
      that vulnerable records are present in the synthetic dataset.

    Parameters
    ----------
    dcr_synth_train : np.ndarray
        A 1D-array containing the Distance to the Closest Record for each row of the synthetic
        dataset wrt the training dataset, shape (synthetic rows, )
    dcr_synth_validation : np.ndarray
        A 1D-array containing the Distance to the Closest Record for each row of the synthetic
        dataset wrt the validation dataset, shape (synthetic rows, )
    save_data : bool
        If True, saves the DCR information into the JSON file used to generate the final report.
    path_to_json : str
        Path to the JSON file used to generate the final report.

    Returns
    -------
    float
        The percentage of synthetic rows closer to the training dataset than to the validation dataset.

    Raises
    ------
    ValueError
        If the two DCR array given as parameters have different shapes.
    """
    if dcr_synth_train.shape != dcr_synth_validation.shape:
        raise ValueError("Dcr arrays have different shapes.")

    warnings = ""
    percentage = 0.0

    if dcr_synth_train.sum() == 0:
        percentage = 100.0
        warnings = (
            "The synthetic dataset is an exact copy/clone of the training dataset."
        )
    elif (dcr_synth_train == dcr_synth_validation).all():
        percentage = 0.0
        warnings = (
            "The validation dataset is an exact copy/clone of the training dataset."
        )
    else:
        if dcr_synth_validation.sum() == 0:
            warnings = "The synthetic dataset is an exact copy/clone of the validation dataset."

        number_of_rows = dcr_synth_train.shape[0]
        synth_dcr_smaller_than_holdout_dcr_mask = dcr_synth_train < dcr_synth_validation
        synth_dcr_smaller_than_holdout_dcr_sum = (
            synth_dcr_smaller_than_holdout_dcr_mask.sum()
        )
        percentage = synth_dcr_smaller_than_holdout_dcr_sum / number_of_rows * 100
    
    dcr_validation = {"percentage": round(percentage,4), "warnings": warnings}
    if save_data:
        _save_to_json("dcr_validation", dcr_validation, path_to_json)
    return dcr_validation

def holdout_dcr_test(
                synthetic: pd.DataFrame | pl.DataFrame | pl.LazyFrame,
                train: pd.DataFrame | pl.DataFrame | pl.LazyFrame,
                holdout: pd.DataFrame | pl.DataFrame | pl.LazyFrame,
                n_draws: int = 10,
                random_state: int = 0,
                feature_weights: np.ndarray | List = None,
                parallel: bool = True,
                save_data: bool = True,
                path_to_json: str = ""
            ) -> Dict:
    """
    Share of synthetic rows that are closer to the training set than to a holdout set the
    generator never saw, read against 50%.

    It answers the same question as :func:`validation_dcr_test`, from the three tables instead
    of two arrays of distances, and without the two effects that move that test away from 50%
    when nothing has leaked:

    - **Sizes.** The closest of 8,000 rows is closer than the closest of 2,000 for no other
      reason than there being more of them: with an 80/20 split and no leak, about 80% of the
      synthetic rows are closer to the training set. Here the larger of the two sets is cut
      to the size of the smaller one, at random, ``n_draws`` times, and the results averaged.
    - **Ties.** A synthetic row at the same distance from both sets (typically 0 from both,
      in tables of few coarse columns where many real rows are identical) says nothing either
      way. It counts as half, where :func:`validation_dcr_test` counts it as "not closer".

    Parameters
    ----------
    synthetic, train, holdout : pd.DataFrame, pl.DataFrame or pl.LazyFrame
        The synthetic table, the rows the generator was trained on and the rows kept out of
        its training. Same columns in the three.
    n_draws : int
        Number of random cuts of the larger set, by default 10. Not used when the two sets
        have the same number of rows.
    random_state : int
        Seed of the cuts, by default 0.
    feature_weights, parallel
        As in :func:`distance_to_closest_record`.
    save_data : bool
        If True, saves the result into the JSON file used to generate the final report.
    path_to_json : str
        Path to the JSON file used to generate the final report.

    Returns
    -------
    dict
        ``percentage``: share closer to training plus half the ties, 0-100. About 50 when
        the synthetic rows are as close to the rows the generator saw as to rows it did not
        see; above 50 when they are closer to the rows it saw.
        ``closer_to_train``, ``ties``, ``closer_to_holdout``: the three shares, 0-100.
        ``std``: standard deviation of ``percentage`` over the draws.
        ``rows_compared``: rows of each set in every comparison; ``draws``; ``warnings``.
    """
    synthetic, train, holdout = (_polars_to_pandas(d) for d in (synthetic, train, holdout))
    if len(train) == 0 or len(holdout) == 0 or len(synthetic) == 0:
        raise ValueError("The synthetic, training and holdout tables must all have rows.")
    size = min(len(train), len(holdout))
    draws = 1 if len(train) == len(holdout) else max(1, int(n_draws))
    rng = np.random.default_rng(random_state)

    def dcr(name, table):
        # copies: distance_to_closest_record changes the tables it is given
        return np.asarray(distance_to_closest_record(name, synthetic.copy(), table.copy(),
                                                     feature_weights=feature_weights,
                                                     parallel=parallel, save_data=False))
    def cut(table):
        return table if len(table) == size else table.iloc[np.sort(rng.choice(len(table), size, replace=False))]

    fixed_train = dcr("synth_train", train) if len(train) == size else None
    fixed_holdout = dcr("synth_val", holdout) if len(holdout) == size else None
    closer, ties = [], []
    for _ in range(draws):
        d_train = fixed_train if fixed_train is not None else dcr("synth_train", cut(train))
        d_holdout = fixed_holdout if fixed_holdout is not None else dcr("synth_val", cut(holdout))
        tie = np.isclose(d_train, d_holdout, rtol=0.0, atol=1e-12)
        closer.append(float(((d_train < d_holdout) & ~tie).mean() * 100))
        ties.append(float(tie.mean() * 100))
    per_draw = np.array(closer) + np.array(ties) / 2

    warnings = ""
    if size < 100:
        warnings = f"Only {size} rows in the smaller of the two sets: the percentage is unstable."
    elif np.mean(ties) > 50:
        warnings = (f"{np.mean(ties):.0f}% of the synthetic rows are at the same distance from both sets (ties): "
                    "on these columns the test can say little.")
    result = {
        "percentage": round(float(per_draw.mean()), 4),
        "closer_to_train": round(float(np.mean(closer)), 4),
        "ties": round(float(np.mean(ties)), 4),
        "closer_to_holdout": round(float(100 - np.mean(closer) - np.mean(ties)), 4),
        "std": round(float(per_draw.std()), 4),
        "rows_compared": int(size),
        "draws": int(draws),
        "warnings": warnings,
    }
    if save_data:
        _save_to_json("dcr_validation", result, path_to_json)
    return result
