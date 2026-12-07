import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    def __init__(self, num_embeddings, embed_dim, vq_dim, commitment_cost=0.25):


        super(VectorQuantizer, self).__init__()

        self.vq_dim = vq_dim
        self.embed_dim = embed_dim
        self._num_embeddings = num_embeddings


        self._embedding = nn.Embedding(self._num_embeddings, self.vq_dim)
        self._embedding.weight.data.uniform_(
            -1 / self._num_embeddings,
            1 / self._num_embeddings
        )

        self._commitment_cost = commitment_cost


        self.rho = nn.Parameter(torch.tensor(0.1))

        self.vq_mlp = torch.nn.Sequential(
            torch.nn.Linear(self.embed_dim, int(self.embed_dim / 4)),
            torch.nn.Linear(int(self.embed_dim / 4), self.vq_dim)
        )
        self.mashup_vq_mlp = torch.nn.Sequential(
            torch.nn.Linear(self.embed_dim, int(self.embed_dim / 4)),
            torch.nn.Linear(int(self.embed_dim / 4), self.vq_dim)
        )

    def forward(self, inputs, tag):


        if tag == 'mashup':
            return 0, self.mashup_vq_mlp(inputs)

        inputs = self.vq_mlp(inputs)

        flat_inputs = inputs.view(-1, self.vq_dim)

        distances = (
            torch.sum(flat_inputs ** 2, dim=1, keepdim=True)
            + torch.sum(self._embedding.weight ** 2, dim=1)
            - 2 * torch.matmul(flat_inputs, self._embedding.weight.t())
        )

        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)

        encodings = torch.zeros(
            encoding_indices.shape[0],
            self._num_embeddings,
            device=inputs.device
        )

        encodings.scatter_(1, encoding_indices, 1)

        quantized = torch.matmul(
            encodings,
            self._embedding.weight
        ).view(inputs.shape)

        e_latent_loss = F.mse_loss(
            quantized.detach(),
            inputs
        )

        q_latent_loss = F.mse_loss(
            quantized,
            inputs.detach()
        )

        loss = (q_latent_loss + self._commitment_cost * e_latent_loss) * self.vq_dim


        quantized = inputs + (quantized - inputs).detach()


        return loss, inputs + self.rho * quantized
