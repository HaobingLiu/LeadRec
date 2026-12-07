import torch
import torch.nn as nn
import torch.nn.functional as F

class DiffNet(nn.Module):
    def __init__(self, args):
        super(DiffNet, self).__init__()
        self.args = args
        self.timestamp_embed = nn.Embedding(args.timestamps, args.dim)
        self.net = nn.Sequential(
            nn.Linear(args.dim * 2, args.dim * 3),
            nn.SiLU(),
            nn.Linear(args.dim * 3, args.dim)
        )
        self.ln = nn.Identity()

    def forward(self, feats, t):
        if not torch.is_tensor(t):
            t = torch.tensor(t, dtype=torch.long, device=feats.device)
        else:
            t = t.to(feats.device).long()
        t_embed = self.timestamp_embed(t)
        if t_embed.dim() == 1:
            t_embed = t_embed.unsqueeze(0).expand(feats.size(0), -1)

        x = torch.cat([feats, t_embed], dim=-1)
        res = self.net(x)
        return self.ln(res)


class DiffModel(nn.Module):
    def __init__(self, args):
        super(DiffModel, self).__init__()
        self.DiffNet = DiffNet(args)
        self.prevalues = setting_values(args.timestamps, args.device)
        self.args = args
        self.dev = args.device
        self.timestamps = args.timestamps

        self.ln2 = nn.Identity()

    def _ensure_prevalues_device(self, device):

        if self.prevalues is None:
            return
        for k, v in self.prevalues.items():
            if isinstance(v, torch.Tensor) and v.device != device:
                self.prevalues[k] = v.to(device)

    def forward(self, last_feats, t, diff_mode):
        timestamps = self.timestamps

        self._ensure_prevalues_device(last_feats.device)
        if diff_mode == 'train':
            noise = torch.randn(last_feats.size(), device=self.dev)
            loss, x0 = p_loss_caculate_theta(self.DiffNet, last_feats, t, noise, self.prevalues)
            return loss, self.ln2(x0)
        elif diff_mode == 'infer':
            x0 = sample(self.DiffNet, last_feats, self.timestamps, self.prevalues, self.args.T_hat, diff_mode)
            return self.ln2(x0)


def sample(model, x0, timesteps, pre_values, T_hat, diff_mode):


    if pre_values is None:
        return NotImplementedError("pre_values is None!!")
    return p_sample_loop(model, x0, timesteps, pre_values, T_hat, diff_mode)


def p_sample_loop(model, x_start, timesteps, pre_values, T_hat, diff_mode='train'):


    device = next(model.parameters()).device


    noise = torch.randn(x_start.size(), device=device)
    x_t = q_sample(x_start, T_hat, noise, pre_values)


    for t in reversed(range(0, T_hat + 1)):
        x_t = p_sample(model, x_t, t, pre_values)

    return x_t


def p_sample(model, x, t, pre_values):
    alphas = pre_values["alphas"]
    sqrt_one_minus_alphas_cumpord = pre_values['sqrt_one_minus_alphas_cumpord']
    betas = pre_values['betas']
    posterior_variance = pre_values['posterior_variance']
    alphas = extract(alphas, t, x.size())
    sqrt_one_minus_alphas_cumpord = extract(sqrt_one_minus_alphas_cumpord, t, x.size())
    betas = extract(betas, t, x.size())
    posterior_variance_t = extract(posterior_variance, t, x.size())
    t = torch.tensor(t).to(x.device)
    eps_theta = model(x, t)

    mean = (1 / (alphas.sqrt())) * (x - (betas / sqrt_one_minus_alphas_cumpord) * eps_theta)


    if t > 0:
        theta = torch.randn_like(x)
        x_pre = mean + posterior_variance_t.sqrt() * theta
    else:
        x_pre = mean

    return x_pre


def p_loss_caculate_theta(denoise_model, x_start, t, noise=None, pre_values=None):
    if pre_values is None:
        return NotImplementedError("pre_values is None!!")
    if noise is None:
        noise = torch.randn(x_start.size(), device=x_start.device)

    x_t = q_sample(x_start=x_start, t=t, noise=noise, pre_values=pre_values)
    pred = denoise_model(x_t, t)
    sqrt_alphas_cumpord = pre_values["sqrt_alphas_cumpord"]
    sqrt_one_minus_alphas_cumpord = pre_values["sqrt_one_minus_alphas_cumpord"]
    sqrt_alphas_cumpord_t = sqrt_alphas_cumpord[t]
    sqrt_one_minus_alphas_cumpord_t = sqrt_one_minus_alphas_cumpord[t]
    x0 = (1 / sqrt_alphas_cumpord_t) * (x_t - (sqrt_one_minus_alphas_cumpord_t * pred))

    return (noise - pred).square().mean(), x0


def q_sample(x_start, t, noise=None, pre_values=None):

    sqrt_alphas_cumpord = pre_values["sqrt_alphas_cumpord"]
    sqrt_one_minus_alphas_cumpord = pre_values["sqrt_one_minus_alphas_cumpord"]

    if noise is None:
        noise = torch.randn_like(x_start, device=x_start.device)
    sqrt_alphas_cumpord_t = sqrt_alphas_cumpord[t]
    sqrt_one_minus_alphas_cumpord_t = sqrt_one_minus_alphas_cumpord[t]
    return sqrt_alphas_cumpord_t * x_start + sqrt_one_minus_alphas_cumpord_t * noise


def extract(a, t, x_shape):
    return a[t]


def linear_beta_schedule(timesteps):
    start = 0.001
    end = 0.02
    return torch.linspace(start, end, timesteps)


def setting_values(timesteps, device):
    betas = linear_beta_schedule(timesteps)
    alphas = 1. - betas
    alphas_cumpord = torch.cumprod(alphas, axis=0)
    alphas_cumpord_prev = F.pad(alphas_cumpord[:-1], (1, 0), value=1.0)


    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)

    sqrt_alphas_cumpord = torch.sqrt(alphas_cumpord)
    sqrt_one_minus_alphas_cumpord = torch.sqrt(1. - alphas_cumpord)

    posterior_variance = betas * (1. - alphas_cumpord_prev) / (1. - alphas_cumpord)

    pre_values = {}
    pre_values["betas"] = betas.to(device)
    pre_values["alphas"] = alphas.to(device)
    pre_values["alphas_cumpord"] = alphas_cumpord.to(device)
    pre_values["sqrt_recip_alphas"] = sqrt_recip_alphas.to(device)
    pre_values["sqrt_alphas_cumpord"] = sqrt_alphas_cumpord.to(device)
    pre_values["sqrt_one_minus_alphas_cumpord"] = sqrt_one_minus_alphas_cumpord.to(device)
    pre_values["posterior_variance"] = posterior_variance.to(device)

    return pre_values
