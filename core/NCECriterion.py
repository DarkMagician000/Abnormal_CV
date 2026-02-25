import torch
import torch.nn as nn

eps = 1e-7

class NCECriterion(nn.Module):
    """
    Noise Contrastive Estimation Loss.
    """
    def __init__(self, len_neg):
        super().__init__()
        self.num_data = len_neg

    def forward(self, x):
        """
        Args:
            x: output matrix with size (batch_size, k+1).
               Each element is P(1|vi, normal_v) = (exp(torch.mm(vi, v.t()))/tau)/Zi
        Returns:
            NCE Loss
        """
        batch_size = x.size(0)
        k = x.size(1) - 1  # Number of negative samples

        # Assume noise distribution is uniform
        q_noise = 1.0 / self.num_data

        # Loss for positive pairs: P(1|normal_v, vi)
        p_p = x.select(1, 0)
        log_D1 = torch.div(p_p, p_p.add(k * q_noise + eps)).log_()

        # Loss for negative pairs: P(0|normal_v, vi_prime)
        p_n = x.narrow(1, 1, k)
        log_D0 = torch.div(p_n.clone().fill_(k * q_noise), p_n.add(k * q_noise + eps)).log_()

        # Final NCE loss
        loss = -(log_D1.sum(0) + log_D0.view(-1, 1).sum(0)) / batch_size

        return loss
