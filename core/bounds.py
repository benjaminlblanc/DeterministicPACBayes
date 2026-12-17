import numpy as np
import torch

from core.kl_inv import klInvFunction


def vcdim_bound(m, model, err, delta):
    """
    Implementation of the VC-dim generalization bound (the VC dimension is taken to be the number of base classifiers).
    """
    vc_dim = torch.tensor(model.get_post().shape)
    return (err + ((vc_dim * (np.log(2 * m / vc_dim) + 1) + np.log(4 / delta)) / m) ** 0.5).item()

def seeger_bound(m, model, risk, delta, coeff=1, verbose=False, monitor=None):
    """
    Implementation of Seeger's PAC-Bayes bound (KL divergence).
    """
    kl = model.KL()
    const = np.log(2 * (m ** 0.5) / delta)

    if coeff == 0:
        bound = 1
    else:
        bound = coeff * klInvFunction.apply(risk, torch.max(kl + const, torch.tensor(0)) / m)

    if verbose:
        print(f"Empirical risk={risk.item()}, KL={kl}, const={const}, m={m}")
        print(f"Bound={bound.item()}\n")

    if monitor:
        monitor.write(train={"KL": kl.item(), "risk": risk.item()})

    return bound


# PAC-Bayes bounds that can be optimized (cfg.bound.type). vcdim_bound is computed after training, for risk = VCdim.
BOUNDS = {
    "seeger": seeger_bound
}
