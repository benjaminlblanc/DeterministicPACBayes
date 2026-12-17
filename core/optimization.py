from copy import deepcopy
from time import time
from tqdm import tqdm
import torch

from core.bounds import vcdim_bound
from core.deterministic_bounding import compute_part_bound


def train_stochastic_multiset(dataloaders, model, optimizer, epoch, bound=None, loss=None, monitor=None):
    """
    Training loop over a list of dataloaders (one per majority vote of a MultipleMajorityVote; a single one here).
        Each batch is given to the model as a list of (labels, predictions of the base classifiers) pairs.
    """
    model.train()

    last_iter = epoch * len(dataloaders[0])

    for i, batches in enumerate(zip(*dataloaders)):
        data = [(batch[1], batch[0]) for batch in batches]
        m_batch = sum(len(batch[0]) for batch in batches)
        optimizer.zero_grad()

        if bound is not None:
            # If there is a bound to optimize, we optimize it; otherwise, we minimize the risk
            cost = bound(m_batch, model, model.risk(data, loss))
        else:
            cost = model.risk(data, loss)

        cost.backward()
        optimizer.step()

        if monitor:
            monitor.write(last_iter + i, train={"Train-obj": cost.item()})


def evaluate_multiset(dataloaders, model, epoch=-1, bounds=None, loss=None, monitor=None, tag="val"):
    """
    Evaluation loop over a list of dataloaders (see train_stochastic_multiset). If no loss is given, the deterministic
        risk (majority vote error) is computed.
    """
    model.eval()

    risk = 0.
    m = 0

    for batches in zip(*dataloaders):
        data = [(batch[1], batch[0]) for batch in batches]
        risk += model.risk(data, loss=loss, mean=False)
        m += len(batches[0][0])

    risk /= m
    total_metrics = {"error": risk.item()}

    if bounds is not None:
        for k in bounds.keys():
            if bounds[k] is not None:
                total_metrics[k] = bounds[k](m, model, risk).item()

    if monitor:
        monitor.write(epoch, **{tag: total_metrics})

    return total_metrics


def stochastic_routine(trainloader, testloader, model, optimizer, bound, m, loss, monitor, lr_scheduler, cfg):
    """
    Main training pipeline.
    m (int): number of examples the majority vote weights are learned on.
    """
    bound_type = cfg.bound.type
    num_epochs = cfg.training.num_epochs
    distribution_name = cfg.training.distribution
    risk_type = cfg.training.risk

    best_obj = float("inf")
    best_model = deepcopy(model)
    no_improv = 0

    metric_to_optimize = bound_type if bound is not None else "error"

    # To keep track of the total training time
    t1 = time()

    pbar = tqdm(range(num_epochs))
    for e in pbar:
        no_improv += 1
        # A training epoch is completed
        train_stochastic_multiset(trainloader, model, optimizer, epoch=e, bound=bound, loss=loss, monitor=monitor)
        # Model selection is done on the training set.
        train_stats = evaluate_multiset(trainloader, model, epoch=e, bounds={bound_type: bound}, loss=loss,
                                        monitor=monitor, tag="train")

        pbar.set_description("train obj %s" % train_stats[metric_to_optimize])
        # If there are improvements, we update the best model
        if train_stats[metric_to_optimize] < best_obj:
            best_obj = train_stats[metric_to_optimize]
            best_model = deepcopy(model)
            no_improv = 0
        if lr_scheduler:
            lr_scheduler.step(train_stats[metric_to_optimize])
        # This is the criteria for early stopping
        if no_improv == num_epochs // 4:
            break
    t2 = time()

    test_error = evaluate_multiset(testloader, best_model)
    # The reported train error is the majority vote error (best_obj may be a bound or a surrogate loss).
    train_error = evaluate_multiset(trainloader, best_model)
    string = f"Test error: {round(test_error['error'], 4)}"
    if risk_type == "VCdim":
        final_bound = {'bound': vcdim_bound(m, best_model, train_error['error'], cfg.bound.delta)}
        string += f"; VC-dim bound: {round(final_bound['bound'], 4)}"
    else:
        final_bound = {'bound': round(best_obj, 4)}
        string += f"; {bound_type} bound: {round(best_obj, 4)}"

    if risk_type == "FO":
        n = torch.prod(torch.tensor(best_model.get_unchanged_post().shape))
        partition_bound = compute_part_bound(best_model, bound, m, n, trainloader, loss, distribution_name,
                                             final_bound['bound'])
        string += f"; partition bound: {round(partition_bound.item(), 4)}"
    print(string)

    return best_model, final_bound, train_error, test_error, t2 - t1
