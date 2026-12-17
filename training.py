import hydra
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

import wandb
wandb.login()

from data.init import Dataset, TorchDataset
from models.majority_vote import MultipleMajorityVote

from core.losses import initialize_risk
from core.deterministic_bounding import clip_weak_learners, compute_part_bound, manual_coordinate_descent, \
    weights_rescaling
from core.wandb_formatting import create_config_dico, create_run_name
from core.bounds import BOUNDS
from core.monitors import MonitorMV
from core.utils import whether_to_run_run, create_root_dir, deterministic, get_n_classes, initialize_predictors, \
    split_halves, updating_first_seed_results, updating_last_seed_results
from core.Cbound.launcher import C_bound_optimization
from core.optimization import stochastic_routine, evaluate_multiset


def make_loader(X, y, batch_size, num_workers, shuffle):
    """
    The training / evaluation routines expect a list of dataloaders (one per majority vote in MultipleMajorityVote).
        Since a single forest is learned, the list always contains a single dataloader.
    """
    return [DataLoader(TorchDataset(X, y), batch_size=batch_size, num_workers=num_workers, shuffle=shuffle)]


@hydra.main(config_path='base_config.yaml')
def main(cfg):
    # This function tests whether the hyperparameters are coherent with each others.
    whether_to_run_run(cfg)

    # For each run, there exists a unique repository.
    ROOT_DIR = Path(create_root_dir(cfg))
    print("Results will be saved in: ", ROOT_DIR.resolve(), ".")

    train_errors, test_errors, bounds, times = [], [], [], []
    # We iterate for as many trials as required, incrementing the random seed by 1 for each one.
    for i in range(cfg.num_trials):
        current_seed = cfg.training.seed + i
        print(f"Current seed: {current_seed}.")

        # Each package has its random seed set according to the current seed.
        deterministic(current_seed)

        SAVE_DIR = ROOT_DIR / f"seed={current_seed}"
        SAVE_DIR.mkdir(parents=True, exist_ok=True)

        if (SAVE_DIR / "err-b.npy").is_file():
            # If results are already saved in that folder, the run has already been done.
            print("Run already done, skipping...")

            # The aggregated results are later computed for the corresponding number of trials.
            seed_results = np.load(SAVE_DIR / "err-b.npy", allow_pickle=True).item()

        else:
            seed_results = {}
            if cfg.is_using_wandb:
                # If using WandB, then the hyperparameters must be consigned in a particular way.
                config = create_config_dico(cfg)
                run_name = create_run_name(config, current_seed)
                wandb.init(name=str(run_name), project=cfg.project_name, config=config)

            # Initialize the dataset, loss utilized, etc.
            data = Dataset(cfg.dataset, normalize=cfg.training.normalize_data,
                           data_path=Path(hydra.utils.get_original_cwd()) / "data", valid_size=0)

            n_classes = get_n_classes(cfg.dataset)
            multiclass = n_classes > 2
            loss, bound_coeff, kl_factor = initialize_risk(cfg, n_classes)
            distribution_name = cfg.training.distribution

            ### Base classifiers: a forest learned on the first half of the training set. ###
            predictors, n = initialize_predictors(cfg, data)
            # This corresponds to the prior value to consider for each parameter.
            prior_coefficient = 1 / n if cfg.model.prior == "adjusted" else int(cfg.model.prior)
            # This corresponds to the replacement value to use in the "clip_weak_learners" method.
            prior_value = -5 if distribution_name == "categorical" else prior_coefficient

            betas = [torch.ones(n) * prior_coefficient]  # uniform prior
            model = MultipleMajorityVote(predictors, betas, n_classes, [1.], distribution_name, kl_factor,
                                         cfg.model.output)

            ### Majority vote weights: learned on the second half of the training set. ###
            # The trees won't change anymore, so the inputs are replaced once and for all by the trees' predictions.
            idx = split_halves(data)
            X_mv = model.forward([data.X_train[idx:]])[0]
            y_mv = data.y_train[idx:]
            X_test = model.forward([data.X_test])[0]

            m_train = len(y_mv)
            trainloader = make_loader(X_mv, y_mv, batch_size=cfg.training.batch_size, num_workers=cfg.num_workers,
                                      shuffle=True)
            testloader = make_loader(X_test, data.y_test, batch_size=4096, num_workers=cfg.num_workers, shuffle=False)

            # The bound to optimize (none for VCdim, which directly minimizes the error). The bound is always computed
            #   with the total number of examples m_train, whatever the batch size.
            if cfg.training.risk == 'VCdim':
                bound = None
            else:
                bound = lambda _, modl, risk: BOUNDS[cfg.bound.type](m_train, modl, risk, cfg.bound.delta, bound_coeff)

            monitor = MonitorMV(SAVE_DIR)
            optimizer = Adam(model.parameters(), lr=cfg.training.lr)
            # init learning rate scheduler
            lr_scheduler = ReduceLROnPlateau(optimizer, 'min', factor=0.1, patience=2)

            # The Cbound algorithm has a training pipeline of his own.
            if cfg.training.risk == "Cbound":
                cbound, tr_err, te_err, time = C_bound_optimization(cfg, X_mv.numpy(), y_mv,
                                                                    X_test.numpy(), data.y_test)
                seed_results["deterministic_bound"] = cbound
                seed_results["train-error"] = tr_err
                seed_results["train-error_finetune"] = tr_err
                seed_results["test-error"] = te_err
                seed_results["test-error_finetune"] = te_err
                seed_results["time"] = time
            else:
                # First training phase
                model, final_bound, train_error, test_error, time = \
                    stochastic_routine(trainloader, testloader, model, optimizer, bound, m_train, loss, monitor,
                                       lr_scheduler, cfg)
                # part_bnd refers to the partition bound.
                #   deterministic_bound refers to the benchmark bound (factor 2, in the case of risk = FO).
                #   The proposed bounds are optimized with risk = FO, since the objective function is similar to that
                #   of the factor-2 bound.
                if cfg.training.risk == "FO":
                    part_bnd = compute_part_bound(model, bound, m_train, n, trainloader, loss, distribution_name,
                                                  final_bound['bound'])
                    # The dirichlet distribution is not allowed for the benchmarks algorithms
                    deterministic_bound = final_bound['bound'] * 2 if distribution_name != "dirichlet" else 2

                    # Results are compiled in the 'seed_results' dictionary
                    seed_results = updating_first_seed_results(seed_results, time, train_error, test_error,
                                                               deterministic_bound, part_bnd.item())

                    if distribution_name == "gaussian" and multiclass:
                        # The partition bound does not concern the multiclass gaussian approach
                        part_bnd_tnd = part_bnd
                    else:
                        # Clipping the weight of base predictors that barely have an effect on the prediction
                        model = clip_weak_learners(model, m_train, bound, trainloader, loss, prior_value,
                                                   distribution_name)

                        # Manual coordinate descent on the weights
                        model = manual_coordinate_descent(model, m_train, bound, trainloader, loss, distribution_name)

                        # Finally: we try finding the optimal weight scaling for the partition bound.
                        model = weights_rescaling(model, m_train, bound, trainloader, loss, distribution_name)

                        # We need to recompute the train error, test error, and the bounds
                        part_bnd_tnd = compute_part_bound(model, bound, m_train, n, trainloader, loss,
                                                          distribution_name)
                        train_error = evaluate_multiset(trainloader, model)
                        test_error = evaluate_multiset(testloader, model)

                    # Results are compiled in the 'seed_results' dictionary
                    seed_results = updating_last_seed_results(seed_results, cfg, train_error, test_error,
                                                              part_bnd_tnd.item(), i)
                else:
                    seed_results = updating_first_seed_results(seed_results, time, train_error, test_error,
                                                               final_bound['bound'], part_bnd=2)
                    seed_results = updating_last_seed_results(seed_results, cfg, train_error, test_error,
                                                              part_bnd_tnd=2, i=i)

            # save seed results
            np.save(SAVE_DIR / "err-b.npy", seed_results)
            monitor.close()

            if cfg.is_using_wandb:
                wandb.log(seed_results)
                wandb.finish()

        train_errors.append(seed_results["train-error"])
        test_errors.append(seed_results["test-error"])
        bounds.append(seed_results["deterministic_bound"])
        times.append(seed_results["time"])

    results = {"train-error": (np.mean(train_errors), np.std(train_errors)),
               "test-error": (np.mean(test_errors), np.std(test_errors)),
               cfg.bound.type: (np.mean(bounds), np.std(bounds)),
               "time": (np.mean(times), np.std(times))}

    np.save(ROOT_DIR / "err-b.npy", results)


if __name__ == "__main__":
    main()
