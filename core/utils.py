import math
import torch
import numpy as np
import random
import hydra

from torch.special import erf

from core.expected_risk import BetaInc
from models.random_forest import two_forests

BINARY_DATASETS = ['MUSH', 'TTT', 'HABER', 'PHIS', 'ADULT', 'CODRNA', 'SVMGUIDE']
MULTICLASS_DATASETS = ['MNIST', 'PENDIGITS', 'PROTEIN', 'SENSORLESS', 'SHUTTLE', 'FASHION']


def whether_to_run_run(cfg):
    """
    Many tests ensuring that the current run has consistent hyperparameters.
    """
    assert cfg.training.distribution in ["categorical", "dirichlet", "gaussian"]
    if cfg.training.distribution == "categorical":
        assert cfg.model.prior == "adjusted"
    elif cfg.training.distribution == "dirichlet":
        assert cfg.model.prior in ["adjusted", 1]
    elif cfg.training.distribution == "gaussian":
        assert cfg.model.prior == 0

    assert cfg.model.pred == 'RandomForests', "The only supported model is RandomForests."
    assert cfg.model.output in ['class', 'proba'], "RandomForests implies class or proba"
    assert cfg.dataset in BINARY_DATASETS + MULTICLASS_DATASETS, f"Unsupported dataset {cfg.dataset}."

    assert cfg.training.risk in ['FO', 'SO', 'Bin', 'Cbound', 'VCdim']
    if cfg.training.risk == "Bin":
        assert cfg.training.rand_N > 0


def create_root_dir(cfg):
    ROOT_DIR = f"{hydra.utils.get_original_cwd()}/results/{cfg.dataset}/{cfg.training.risk}/{cfg.training.distribution}/"

    # Certain information are relevant to know only with some hyperparameters configurations.
    if cfg.training.distribution == 'gaussian':
        ROOT_DIR += f"output={cfg.model.output}/"

    if cfg.training.distribution == 'dirichlet':
        ROOT_DIR += f"prior={cfg.model.prior}/"

    if cfg.training.risk == 'Bin':
        ROOT_DIR += f"r-N={cfg.training.rand_N}/"
    return ROOT_DIR


def split_halves(data):
    """
    Index at which the training set is split: the trees are learned on data.X_train[:idx], and the majority vote
        weights on data.X_train[idx:]. Every risk type uses this same split.
    """
    return len(data.X_train) // 2


def initialize_predictors(cfg, data):
    """
    Learn the forest on the first half of the training set. Returns the predictors and the number of base classifiers.
    """
    idx = split_halves(data)
    return two_forests(cfg.model.n, data.X_train[:idx], data.y_train[:idx], samples_prop=cfg.model.samples_prop,
                       max_depth=cfg.model.max_tree_depth, binary=data.binary, output_type=cfg.model.output)


def updating_first_seed_results(seed_results, time, train_err, test_err, deterministic_bound, part_bnd):
    # Some results are saved before the finetune (risk = FO) is done...
    seed_results["train-error"] = train_err['error']
    seed_results["test-error"] = test_err['error']
    seed_results["deterministic_bound"] = deterministic_bound
    seed_results["part_bnd"] = part_bnd
    seed_results["time"] = time
    return seed_results


def updating_last_seed_results(seed_results, cfg, train_error, test_error, part_bnd_tnd, i):
    # ... and other results after the finetune.
    seed_results["seed"] = cfg.training.seed + i
    seed_results["train-error_finetune"] = train_error['error']
    seed_results["test-error_finetune"] = test_error['error']
    seed_results["part_bnd_tnd"] = part_bnd_tnd
    return seed_results


def log_stirling_approximation(m):
    """
    Stirling's approximation for the logarithm of the factorial
    """
    if m == 0:
        return 0
    if m < 25:
        return math.log(math.factorial(m))
    return m * torch.log(m) - m + 0.5 * torch.log(2 * math.pi * m)


def log_binomial_coefficient(m, k):
    """
    Logarithm of the binomial coefficient using Stirling's approximation
    """
    return (log_stirling_approximation(m) -
            log_stirling_approximation(k) -
            log_stirling_approximation(m - k))


def log_prob_bin(k, m, r):
    """
    Logarithm of P(x = k), if X ~ Bin(m, r)
    """
    epsilon = torch.tensor(1e-10)
    if not torch.is_tensor(r):
        r = torch.tensor(r)
    return log_binomial_coefficient(m, k) + k * torch.log(torch.max(r, epsilon)) + \
                                      (m - k) * torch.log(torch.max(1 - r, epsilon))


def get_n_classes(dataset):
    """
    Given a dataset name, returns the number of classes it contains.
    """
    if dataset in BINARY_DATASETS:
        return 2
    elif dataset == "PROTEIN":
        return 3
    elif dataset == "SHUTTLE":
        return 7
    elif dataset in ["MNIST", "FASHION", "PENDIGITS"]:
        return 10
    elif dataset == "SENSORLESS":
        return 11
    assert False, "Incorrect dataset"


def deterministic(random_state):
    """
    Set the random seed for all the packages that are used.
    """
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    random.seed(random_state)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def I(l, u):
    """
    Computes the regularized incomplete beta function at x = 0.5.
    """
    return BetaInc.apply(l, u, torch.tensor(0.5), torch.tensor(1))


def Phi(z):
    """
    Survival function (1 - CDF) of a standard normal distribution at point z, i.e. P(Z > z).
    """
    return 1 / 2 * (1 - erf(z / 2 ** 0.5))
