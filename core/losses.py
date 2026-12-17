import torch

from core.expected_risk import gaussian_cdf_precomputations, BetaInc
from core.utils import Phi, log_prob_bin


def initialize_risk(cfg, n_classes):
    """
    Initialize the loss function, the bound coefficient and the kl factor given the considered risk.
    """
    dst = cfg.training.distribution
    if cfg.training.risk == "FO":
        loss = lambda x, y, z: moment_loss(x, y, z, cfg.model.pred, dst, n_classes, 1, cfg.model.output)
        bound_coeff = 1.
        kl_factor = 1.
    elif cfg.training.risk == "SO":
        loss = lambda x, y, z: moment_loss(x, y, z, cfg.model.pred, dst, n_classes, 2, cfg.model.output)
        bound_coeff = 4.
        kl_factor = 2.
    elif cfg.training.risk == "Bin":
        loss = lambda x, y, z: bin_loss(x, y, z, cfg.model.pred, dst, n_classes, cfg.training.rand_N, cfg.model.output)
        bound_coeff = 2.
        kl_factor = cfg.training.rand_N
    elif cfg.training.risk == "Cbound":
        loss = None
        bound_coeff = None
        kl_factor = None
    elif cfg.training.risk == "VCdim":
        loss = lambda x, y, z: deterministic_loss(x, y, z, dst, n_classes)
        bound_coeff = 1.
        kl_factor = 1.
    else:
        raise NotImplementedError
    return loss, bound_coeff, kl_factor


def deterministic_loss(y_target, y_pred, theta, distribution, n_classes):
    """
    Compute the loss of the corresponding deterministic classifier.
    """
    if n_classes == 2:
        y_pred = (y_pred + 1) / 2
        y_target = (y_target + 1) / 2
    y_pred_oh = torch.nn.functional.one_hot(y_pred.to(torch.long), n_classes)
    y_target = y_target.to(torch.long)
    weighted_preds = y_pred_oh.transpose(1, 2) * theta
    summed_preds = torch.sum(weighted_preds, dim=2)
    if n_classes == 2:
        if distribution == "gaussian":
            return torch.nn.BCELoss(reduction='none')(torch.sigmoid(summed_preds[:, 1]), y_target.squeeze().to(torch.float))
        # The weights sum to 1 up to floating point errors (e.g. 1.0000002), which BCELoss does not accept.
        return torch.nn.BCELoss(reduction='none')(summed_preds[:, 1].clamp(0., 1.), y_target.squeeze().to(torch.float))
    if distribution == "gaussian":
        return torch.nn.CrossEntropyLoss(reduction='none')(torch.sigmoid(summed_preds), y_target.squeeze())
    return torch.nn.CrossEntropyLoss(reduction='none')(summed_preds, y_target.squeeze())

def bin_loss(y_target, y_pred, theta, predictor, distribution, n_classes, order, output_type):
    """
    Loss used for the computation of the binomial bound.
    """
    first_order_loss = moment_loss(y_target, y_pred, theta, predictor, distribution, n_classes, order=1, output_type=output_type)
    if not torch.is_tensor(first_order_loss):
        first_order_loss = torch.tensor(first_order_loss)
    bin_loss = torch.zeros(len(first_order_loss))
    for i in range(order // 2, order + 1):
        bin_loss += torch.exp(log_prob_bin(torch.tensor(i), torch.tensor(order), first_order_loss))
    return bin_loss

def moment_loss(y_target, y_pred, theta, predictor, distribution, n_classes, order, output_type):
    """
    Moment loss (see the article). First moment (order = 1) corresponds to the "standard" stochastic loss.
    """
    if distribution == 'categorical':
        return torch.where(y_target != y_pred, theta, torch.tensor(0.)).sum(1) ** order
    elif distribution == 'dirichlet':
        correct = torch.where(y_target == y_pred, theta, torch.zeros(1)).sum(1)
        wrong = torch.where(y_target != y_pred, theta, torch.zeros(1)).sum(1)
        return [BetaInc.apply(c, w, torch.tensor(0.5), torch.tensor(order)) for c, w in zip(correct, wrong)]
    elif distribution == 'gaussian':
        if n_classes == 2:
            inner_Phi = (torch.squeeze(y_target) * torch.sum(torch.reshape(theta, (1, -1)) * y_pred, dim=1)) / \
                        torch.sum(y_pred ** 2, dim=1) ** 0.5
            return Phi(inner_Phi) ** order
        return gaussian_cdf_precomputations(y_pred, y_target, theta, n_classes, torch.tensor(order),
                                            predictor, output_type)
    raise NotImplementedError(distribution)