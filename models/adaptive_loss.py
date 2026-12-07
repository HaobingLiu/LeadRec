import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveLossWeight(nn.Module):


    def __init__(self, num_tasks=3, init_value=0.0):


        super(AdaptiveLossWeight, self).__init__()
        self.num_tasks = num_tasks


        if isinstance(init_value, list):
            assert len(init_value) == num_tasks, "init_value list length must equal num_tasks"
            self.log_vars = nn.Parameter(torch.tensor(init_value, dtype=torch.float32))
        else:
            self.log_vars = nn.Parameter(torch.full((num_tasks,), init_value))
    def forward(self, losses, return_weights=False):


        if isinstance(losses, (list, tuple)):
            losses = torch.stack(losses)

        assert losses.shape[0] == self.num_tasks, \
            f"Number of losses{losses.shape[0]} does not match the number of tasks {self.num_tasks}"


        if self.log_vars.device != losses.device:
            self.log_vars.data = self.log_vars.data.to(losses.device)


        weights = 0.5 * torch.exp(-self.log_vars)
        weighted_losses = weights * losses + 0.5 * self.log_vars


        total_loss = weighted_losses.sum()

        if return_weights:
            weights = weights.detach()
            return total_loss, weights
        else:
            return total_loss

    def get_weights(self):

        with torch.no_grad():
            weights = 0.5 * torch.exp(-self.log_vars).cpu().numpy()
        return weights

    def get_log_vars(self):

        with torch.no_grad():
            log_vars = self.log_vars.cpu().numpy()
        return log_vars


class LossWeightAdapter:


    @staticmethod
    def get_adaptive_weight_module(strategy='uncertainty', num_tasks=3, **kwargs):


        if strategy == 'uncertainty':

            init_value = kwargs.get('init_value', 0.0)
            return AdaptiveLossWeight(num_tasks=num_tasks, init_value=init_value)
