import torch

from core.distributions import distr_dict

class MajorityVote(torch.nn.Module):
    """
    The basic class for the majority vote.
    prior (torch.tensor of size <number of base classifiers>): prior weights for every base classifier.
    n_classes (int): number of classes for the given task.
    kl_factor (float): KL penalty factor.
    output_type (str): type of prediction rendered by the base classifiers.
    """
    def __init__(self, voters, prior, n_classes, distr_name, kl_factor=1., output_type='class'):
        super(MajorityVote, self).__init__()

        if distr_name not in ["dirichlet", "gaussian", "categorical"]:
            raise NotImplementedError

        self.num_voters = len(prior)
        self.distribution_name = distr_name
        self.n_classes = n_classes
        self.output_type = output_type

        # We initialize the current distribution.
        self.post = None
        self.distribution = distr_dict[distr_name](self.post, self.n_classes, self.output_type)

        # We initialize the distribution initial posterior, depending on the distribution name.
        if distr_name == "dirichlet":
            post = torch.rand(self.num_voters) * 2 + 1e-9  # uniform draws in (0, 2]
        else:
            post = torch.rand(self.num_voters) * 4 - 2  # uniform draws in [-2, 2]
        self.set_post(post)

        self.prior = prior
        self.voters = voters
        self.kl_factor = kl_factor

    def forward(self, x):
        return self.voters(x)

    def risk(self, batch, loss=None, mean=True):
        # If the loss function is given, then the deterministic risk is computed using this loss.
        #   Otherwise, the deterministic risk is computed.
        if loss is not None:
            return self.distribution.approximated_risk(batch, loss, mean)

        return self.distribution.deterministic_risk(batch, mean)

    def KL(self):
        return self.kl_factor * self.distribution.KL(self.prior)

    def get_post(self):
        return self.distribution.get_post()

    def get_unchanged_post(self):
        return self.distribution.get_unchanged_post()

    def get_post_grad(self):
        return self.post.grad

    def set_post(self, value):
        assert len(value) == self.num_voters
        self.post = torch.nn.Parameter(value, requires_grad=True)

        if self.distribution_name == "categorical":
            self.distribution.theta = self.post
        elif self.distribution_name == "dirichlet":
            self.distribution.alpha = self.post
        elif self.distribution_name == "gaussian":
            self.distribution.w = self.post

class MultipleMajorityVote(torch.nn.Module):
    """
    A weighted combination of majority votes, one per set of voters. In the current setup, a single forest is used,
        so there is a single majority vote with weight 1.
    voter_sets (list): one predictor function per majority vote.
    priors (list of torch.tensor of size <number of base classifiers>): prior weights for each majority vote.
    n_classes (int): number of classes for the given task.
    weights (list of floats summing to 1): weight of each base majority vote.
    kl_factor (float): KL penalty factor.
    output_type (str): type of prediction rendered by the base classifiers.
    """
    def __init__(self, voter_sets, priors, n_classes, weights, distr_name, kl_factor=1., output_type='class'):
        super(MultipleMajorityVote, self).__init__()

        assert len(voter_sets) == len(priors), "must specify same number of voter_sets and priors"
        assert len(voter_sets) == len(weights), "must specify one weight per voter set"
        assert abs(sum(weights) - 1.) < 1e-8, weights

        self.mvs = torch.nn.ModuleList([MajorityVote(voters, prior, n_classes, distr_name, kl_factor, output_type)
                                        for voters, prior in zip(voter_sets, priors)])
        self.weights = weights
        self.distribution_name = distr_name

    def forward(self, xs):
        return [mv.forward(x) for mv, x in zip(self.mvs, xs)]

    def risk(self, batchs, loss=None, mean=True):
        risks = []
        for mv, w, batch in zip(self.mvs, self.weights, batchs):
            risks.append(w * mv.risk(batch, loss, mean))
        return sum(risks)

    def KL(self):
        return sum([w * mv.KL() for mv, w in zip(self.mvs, self.weights)])

    def get_post(self):
        return torch.cat([mv.get_post() for mv in self.mvs], 0)

    def get_unchanged_post(self):
        return torch.cat([mv.get_unchanged_post() for mv in self.mvs], 0)

    def get_post_grad(self):
        return torch.cat([mv.post.grad for mv in self.mvs], 0)

    def set_post(self, value):
        value = torch.reshape(value, (len(self.mvs), -1))
        for i in range(len(self.mvs)):
            self.mvs[i].set_post(value[i])
