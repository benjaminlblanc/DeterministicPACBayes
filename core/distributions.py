import torch
from torch import lgamma, digamma


def log_Beta(vec):
    """
    Logarithm of the beta function.
    """
    return lgamma(vec).sum() - lgamma(vec.sum())


class Categorical:
    def __init__(self, theta, n_classes, _):
        # The theta parameters are real values. To access the true values parametrizing the distribution, we apply a
        #   softmax over these values (see self.get_post).
        self.theta = theta
        self.n_classes = n_classes

    def KL(self, beta):
        # KL divergence between two categorical distributions
        t = self.get_post()
        return (t * torch.log(t / beta)).sum()

    def deterministic_risk(self, batch, mean=True):
        # Risk of the majority vote weighted by the parameters of the distribution
        theta = self.get_post()

        y_target, y_pred = batch
        if self.n_classes == 2:
            y_pred = (y_pred + 1) / 2
            y_target = (y_target + 1) / 2
        y_pred_oh = torch.nn.functional.one_hot(y_pred.to(torch.long), self.n_classes)
        weighted_preds = y_pred_oh.transpose(1, 2) * theta
        summed_preds = torch.sum(weighted_preds, dim=2)
        agg_preds = torch.argmax(summed_preds, dim=1).reshape(-1, 1)

        r = torch.where(y_target != agg_preds, torch.ones(1), torch.zeros(1))

        if mean:
            return r.mean()
        return r.sum()

    def approximated_risk(self, batch, loss, mean=True):
        # Risk of the average stochastic classifier, given a certain loss
        t = self.get_post()
        y_target, y_pred = batch
        r = loss(y_target, y_pred, t)

        if mean:
            return r.mean()
        return r.sum()

    def get_post(self):
        # Transformation to get the actual distribution parameters
        return torch.nn.functional.softmax(self.theta, dim=0)

    def get_unchanged_post(self):
        # Transformation to get the actual distribution parameters
        return self.theta

class Dirichlet:
    def __init__(self, alpha, n_classes, _):
        # The alpha parameters are real values. To access the true values parametrizing the distribution, we apply the
        #   exponential function over these values (see self.get_post).
        self.alpha = alpha
        self.n_classes = n_classes

    # Kullback-Leibler divergence between two Dirichlets
    def KL(self, beta):
        # KL divergence between two dirichlet distributions
        alphas = self.get_post()
        res = log_Beta(beta) - log_Beta(alphas)
        res += torch.sum((alphas - beta) * (digamma(alphas) - digamma(alphas.sum())))

        return res

    def deterministic_risk(self, batch, mean):
        # Risk of the classifier centered on the mean of the distribution
        alphas = self.get_post()

        y_target, y_pred = batch
        if self.n_classes == 2:
            y_pred = (y_pred + 1) / 2
            y_target = (y_target + 1) / 2
        y_pred_oh = torch.nn.functional.one_hot(y_pred.to(torch.long), self.n_classes)
        weighted_preds = y_pred_oh.transpose(1, 2) * alphas
        summed_preds = torch.sum(weighted_preds, dim=2)
        agg_preds = torch.argmax(summed_preds, dim=1).reshape(-1, 1)

        r = torch.where(y_target != agg_preds, torch.ones(1), torch.zeros(1))
        if mean:
            return r.mean()
        return r.sum()

    def approximated_risk(self, batch, loss, mean=True):
        # Risk of the average stochastic classifier, given a certain loss
        y_target, y_pred = batch
        alphas = self.get_post()
        r = loss(y_target, y_pred, alphas)

        if mean:
            return sum(r) / len(y_target)
        return sum(r)

    def get_post(self):
        # Transformation to get the actual distribution parameters
        return torch.exp(self.alpha)

    def get_unchanged_post(self):
        return self.alpha


class Gaussian:

    def __init__(self, w, n_classes, output_type):
        self.w = w
        self.n_classes = n_classes
        self.output_type = output_type

    def KL(self, beta):
        # KL divergence between two gaussian distributions
        return torch.sum((self.w - beta) ** 2 / 2)

    def deterministic_risk(self, batch, mean=True):
        # Risk of the classifier centered on the mode of the distribution
        y_target, y_pred = batch
        if self.n_classes == 2:
            y_pred = (y_pred + 1) / 2
            y_target = (y_target + 1) / 2
        y_pred_oh = torch.nn.functional.one_hot(y_pred.to(torch.long), self.n_classes)
        weighted_preds = y_pred_oh.transpose(1, 2) * self.w
        summed_preds = torch.sum(weighted_preds, dim=2)
        agg_preds = torch.argmax(summed_preds, dim=1).reshape(-1, 1)

        r = torch.where(y_target != agg_preds, torch.ones(1), torch.zeros(1))

        if mean:
            return r.mean()
        return r.sum()

    def approximated_risk(self, batch, loss, mean=True):
        # Risk of the average stochastic classifier, given a certain loss
        y_target, y_pred = batch
        r = loss(y_target, y_pred, self.w)

        if mean:
            return sum(r) / len(r)
        return sum(r)

    def get_post(self):
        return self.w

    def get_unchanged_post(self):
        return self.w


distr_dict = {
    "categorical": Categorical,
    "dirichlet": Dirichlet,
    "gaussian": Gaussian
}