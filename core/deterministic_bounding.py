import prtpy
import torch
import numpy as np

from core.utils import Phi, I
from tqdm import tqdm


def get_b_c(possible_values, n, distribution):
    """
    Returns the values of b and c used by the partition bound.

    c is obtained by solving a 2-bin partition problem on the voters' weights: when the majority vote errs, the weight
        of the wrong voters is at least that of the biggest bin of the most balanced partition.
    Note: the trees of a forest are not complementary (unlike the former complemented decision stumps, where voter i
        and voter i + n/2 always disagreed), so every voter is treated as an independent item of the partition.
    """
    if possible_values.is_cuda:
        possible_values = possible_values.cpu()
    possible_values_np = possible_values.detach().numpy()
    sum_absolute = torch.sum(torch.abs(possible_values))

    ### Partition problem. ###
    try:
        # This function computes the partitioning problem (2 bins)
        sums = prtpy.partition(algorithm=prtpy.partitioning.ilp,
                               items=np.sort(np.abs(possible_values_np)),
                               objective=prtpy.obj.MaximizeSmallestSum,
                               numbins=2,
                               time_limit=5)  # time limit, in seconds (should be resolved in ~0.01 sec.)
    except ValueError:
        # In cases where the function does not converge to a solution fast enough, we avoid a crash by doing as follows
        sums = [[sum_absolute / 2], [sum_absolute / 2]]
    sum_1 = torch.sum(torch.tensor(sums[0]))
    sum_2 = torch.sum(torch.tensor(sums[1]))

    biggest_sum = torch.max(sum_1, sum_2)
    smallest_sum = torch.min(sum_1, sum_2)

    ### Min/max error. ###
    min_err, max_err = 0, biggest_sum + smallest_sum

    ### We are now ready to compute the bounds for both b and c. ###
    if distribution == "categorical":
        return min_err, biggest_sum
    elif distribution == "dirichlet":
        return I(max_err, min_err), I(smallest_sum, biggest_sum)
    elif distribution == "gaussian":
        # Phi is the survival function, so 1 - Phi(x) = Phi(-x).
        return Phi(max_err / n ** 0.5), 1 - Phi((biggest_sum - smallest_sum) / n ** 0.5)
    raise NotImplementedError(distribution)


def compute_bound(model, bound, m, trainloader, loss):
    """
    Computes the (batch-averaged) PAC-Bayes bound over a list of dataloaders (see MultipleMajorityVote).
    m (int): number of examples the bound is computed on.
    """
    cur_PB_bound, count = 0, 0
    for batches in zip(*trainloader):
        data = [(batch[1], batch[0]) for batch in batches]
        batch_size = len(data[0][0])
        cur_PB_bound += batch_size * bound(m, model, model.risk(data, loss))
        count += batch_size
    return cur_PB_bound / count


def compute_part_bound(model, bound, m, n, trainloader, loss, distribution_name, Gibbs_risk=None):
    """
    Pipeline for computing the partition bound on the deterministic risk.
    m (int): number of examples the weights are learned on; n (int): number of base classifiers.
    """
    post = model.get_post()
    b, c = get_b_c(post, n, distribution_name)

    # If the bound on the Gibbs risk is not given, we have to compute it
    if Gibbs_risk is None:
        Gibbs_risk = compute_bound(model, bound, m, trainloader, loss)
    return (Gibbs_risk - b) / (c - b)

def clip_weak_learners(model, m, bound, trainloader, loss, prior_coefficient, distribution_name):
    """
    Assigns the prior value to predictors with small weights, so that the partition bound is the smallest possible.
    """
    best_post = model.get_unchanged_post().clone()
    sorted_post = torch.sort(torch.abs(best_post.clone()))[0]
    post = model.get_unchanged_post().clone()
    n = len(best_post)
    best_bound = compute_part_bound(model, bound, m, n, trainloader, loss, distribution_name)
    print(f"\nCurrent partition bound: {round(best_bound.item(), 4)}.")
    print("Clipping weak learners...")
    pbar = tqdm(list(range(10, 100, 10)) + list(range(91, 100, 1)))
    for i in pbar:
        max_idx = int(n * i / 100) - 1
        # We try several simplification of the posterior by clipping the smallest values to the prior values. Having
        #   lesser small values help to obtain better partitioning bound.
        post[torch.abs(best_post) <= sorted_post[max_idx]] = prior_coefficient
        model.set_post(post)
        cur_bound = compute_part_bound(model, bound, m, n, trainloader, loss, distribution_name)
        if cur_bound < best_bound:
            best_bound = cur_bound.clone()
            best_post = post.clone()
    model.set_post(best_post)
    print(f"\nCurrent partition bound: {round(best_bound.item(), 4)}.")
    return model

def manual_coordinate_descent(model, m, bound, trainloader, loss, distribution_name):
    """
    Manual coordinate descent.
    """
    print("Manual coordinate descent...")
    best_post = model.get_unchanged_post().clone()
    n = len(best_post)
    best_bound = compute_part_bound(model, bound, m, n, trainloader, loss, distribution_name)
    while True:
        previous_best_bound = best_bound.clone()
        rang, factor = [], torch.max(model.get_unchanged_post()) / 100
        for i in range(len(best_post)):
            if best_post[i] >= factor:
                rang.append(i)
        np.random.shuffle(rang)
        pbar = tqdm(rang[:min(100, len(rang))])
        for i in pbar:
            for change in ['min', 'max']:
                post = model.get_unchanged_post().detach()
                new_post_i = post[i] + factor * ((change == 'max') - (change == 'min'))
                if torch.sign(post[i]) == torch.sign(new_post_i):
                    # We slightly modify the current weighting
                    post[i] = new_post_i
                    model.set_post(post)
                    # And compute the resulting bound.
                    cur_bound = compute_part_bound(model, bound, m, n, trainloader, loss, distribution_name)
                    if cur_bound < best_bound:
                        best_bound = cur_bound.clone()
                        best_post = post.clone()
                    else:
                        post[i] = best_post[i]
                        model.set_post(post)
        if previous_best_bound < best_bound + 1e-2:
            break
    model.set_post(best_post.requires_grad_(True))
    print(f"\nCurrent partition bound: {round(best_bound.item(), 4)}.")
    return model


def weights_rescaling(model, m, bound, trainloader, loss, distribution_name):
    """
    We try several rescaling values for computing the optimal partition bound (the higher the rescaling factor, the
    better the values for b and c are, but the worse the KL penalty is).
    """
    print("Weights rescaling...")
    initial_post = model.get_unchanged_post().clone()
    best_post = model.get_unchanged_post().clone()
    n = len(best_post)
    best_bound = compute_part_bound(model, bound, m, n, trainloader, loss, distribution_name)
    low = 0
    high = 10 if distribution_name in ['categorical', 'dirichlet'] else 1e2
    pbar = tqdm(range(15))
    for _ in pbar:
        try:
            mean = (low + high) / 2
            post = initial_post * mean
            model.set_post(post)
            cur_bound = compute_part_bound(model, bound, m, n, trainloader, loss, distribution_name)
            if cur_bound < best_bound:
                best_bound = cur_bound.clone()
                best_post = post.clone()
        except AssertionError:
            model.set_post(best_post)
            high -= 1
    model.set_post(best_post)
    print(f"\nCurrent partition bound: {round(best_bound.item(), 4)}.")
    return model