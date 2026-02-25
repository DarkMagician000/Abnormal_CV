import torch
import torch.nn as nn

class NCEAverage(nn.Module):
    def __init__(self, feature_dim, len_neg, len_pos, tau, Z_momentum=0.9, Z=-1):
        super(NCEAverage, self).__init__()
        self.len_neg = len_neg
        self.len_pos = len_pos
        self.embed_dim = feature_dim
        self.register_buffer('params', torch.tensor([Z, tau, Z_momentum,]))
        print(f'[NCE]: params Z {Z}, Z_momentum {Z_momentum}, tau {tau}')

    def nce_core(self, pos_logits, neg_logits):
        """
        calculate P(vi|normal_v) = exp(torch.mm(vi, normal_v.t()))/tau / Zi
        :param pos_logits: inner product between normal vectors
        :param neg_logits: inner product between normal and anormal vectors
        :return: matrix with shape ((num_normal_v-1)*num_normal_v, num_negative + 1 )
        """
        logits = torch.cat([pos_logits, neg_logits], dim=-1)
        
        # ========== FIX 1: CLIP LOGITS ==========
        logits = torch.clamp(logits, min=-50, max=50)
        
        # ========== FIX 2: SUBTRACT MAX FOR NUMERICAL STABILITY ==========
        logits_max, _ = torch.max(logits, dim=1, keepdim=True)
        logits = logits - logits_max  # Prevent overflow
        
        outs = torch.exp(logits / self.params[1].item())
        
        # ========== FIX 3: CHECK FOR INF/NAN ==========
        if torch.isinf(outs).any() or torch.isnan(outs).any():
            print(f"WARNING: outs has inf/nan. logits range: [{logits.min():.2f}, {logits.max():.2f}]")
            outs = torch.nan_to_num(outs, nan=1e-8, posinf=1e8, neginf=1e-8)
        
        Z = self.params[0].item()
        if Z < 0:
            # initialize Z as mean of first batch
            Z_new = outs.mean() * self.len_neg
            
            # ========== FIX 4: PREVENT INF Z ==========
            if torch.isinf(Z_new) or torch.isnan(Z_new) or Z_new > 1e10:
                print(f"WARNING: Z_new is {Z_new}, setting to 1e6")
                Z_new = torch.tensor(1e6)
            
            self.params[0] = Z_new
            Z = self.params[0].clone().detach().item()
            print('normalization constant Z is set to {:.1f}'.format(Z))
        else:
            Z_new = outs.mean() * self.len_neg
            
            # ========== FIX 5: PREVENT INF Z UPDATE ==========
            if torch.isinf(Z_new) or torch.isnan(Z_new) or Z_new > 1e10:
                print(f"WARNING: Z_new is {Z_new}, keeping old Z")
                Z_new = self.params[0].clone()
            
            self.params[0].data = (1 - self.params[2]) * Z_new + self.params[2] * self.params[0]
            Z = self.params[0].clone().detach().item()
        
        # ========== FIX 6: PREVENT DIVISION BY ZERO/INF ==========
        Z = max(Z, 1e-8)  # Ensure Z is not too small
        outs = torch.div(outs, Z).contiguous()
        
        probs = self.extract_probs(outs)
        return outs, probs

    def extract_probs(self, out):
        # ========== FIX 7: SAFE NORMALIZATION ==========
        out_sum = torch.sum(out, dim=1, keepdim=True)
        out_sum = torch.clamp(out_sum, min=1e-8)  # Prevent division by zero
        probs = out / out_sum
        return probs[:, 0].mean()

    def forward(self,  n_vec, a_vec, indices_n, indices_a, normed_vec):
            n_scores = torch.mm(n_vec, n_vec.t())
            pos_logits = n_scores[~torch.eye(n_scores.shape[0], dtype=bool)].reshape(n_vec.size(0), -1).view(-1, 1)
            n_a_scores = torch.mm(n_vec, a_vec.t())
            neg_logits = n_a_scores.repeat(1, (n_vec.size(0) - 1)).view(pos_logits.size(0), -1)
            outs, probs = self.nce_core(pos_logits, neg_logits)
            return outs, probs