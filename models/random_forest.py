import torch

from sklearn.ensemble import RandomForestClassifier


def two_forests(n, X, y, samples_prop, max_depth, binary, output_type):
    """
    Learn a single random forest on (X, y) and wrap it as a set of base classifiers.

    The caller is responsible for passing only the half of the training set that is reserved for learning the trees;
        the majority vote weights are then learned on the other half (see training.py).
    (The name is kept for backward compatibility: earlier versions learned two forests, one on each half.)

    n (int): number of trees in the forest.
    X, y: features and labels to learn on.
    samples_prop (float): proportion of examples used to train each tree (sklearn's max_samples).
    max_depth (int or "None"): sklearn.ensemble.RandomForestClassifier argument.
    binary (bool): whether or not the dataset is binary.
    output_type (str): whether the trees must predict a class or a class probability for every class.

    Returns a list containing one predictor function (the forest), and the number of base classifiers (n).
    """
    assert type(n) == int, f"n must be an integer, got {n}."
    assert 0 <= samples_prop <= 1, f"samples_prop (cfg.model.samples_prop) must be in [0, 1], got {samples_prop}."
    assert max_depth == "None" or type(max_depth) == int, f"cfg.model.max_depth must be int/None, got {max_depth}."
    assert output_type in ['proba', 'class'], f"output_type must be in ['proba', 'class'], got {output_type}."

    if max_depth == "None":
        max_depth = None

    trees = trained_random_forest(n, (X, y), samples_prop=samples_prop, max_depth=max_depth)
    predictors = lambda x: trees_predict(x, trees, binary_dataset=binary, output_type=output_type)

    return [predictors], n


def trained_random_forest(n, data, samples_prop=1., max_depth=None):
    """
    Create a trained sklearn.ensemble.RandomForestClassifier instance and return its trees.
    samples_prop (float): proportion of data used to train each tree.
    """
    bootstrap = True
    if samples_prop == 1.:
        bootstrap = False
        samples_prop = None

    forest = RandomForestClassifier(n_estimators=n,
                                    criterion="gini",
                                    max_depth=max_depth,
                                    max_features='sqrt',
                                    min_samples_split=2,
                                    min_samples_leaf=1,
                                    bootstrap=bootstrap,
                                    max_samples=samples_prop,
                                    n_jobs=-1,
                                    class_weight='balanced_subsample')
    forest.fit(*data)

    return forest.estimators_


def trees_predict(x, trees, binary_dataset=True, output_type="class"):
    """
    Depending on the output_type, returns the prediction of each tree in the forest.

    Note: the trees in forest.estimators_ are fitted on the *encoded* labels (0, ..., n_classes - 1), not on the
        original ones. For binary datasets (labels in {-1, 1}), the trees thus predict in {0, 1}, hence the mapping below.
    """
    if output_type == "proba":
        pred = torch.stack([torch.from_numpy(t.predict_proba(x)).float() for t in trees], 1)
    else:
        pred = torch.stack([torch.from_numpy(t.predict(x)).float() for t in trees], 1)

    if binary_dataset:
        # If binary task, we want the predictions to be in [-1, 1].
        return 2 * pred - 1

    return pred
