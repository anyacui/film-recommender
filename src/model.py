import torch
from torch import nn
from config import EMBEDDING_DIM, MLP_LAYERS, DROPOUT


class NCF (nn.Module):
    def __init__(self, num_users, num_items, embedding_dim=EMBEDDING_DIM, dropout=DROPOUT):
        super().__init__()
        # declare user and item embedding tables
        self.user_embeddings = nn.Embedding(num_users, embedding_dim)
        self.item_embeddings = nn.Embedding(num_items, embedding_dim)

        layers = []

        input_size = embedding_dim * 2      # 256 (concatenated user + item)

        for hidden_size in MLP_LAYERS:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_size = hidden_size               # next layer's input = this layer's output

        # Linear(32, 1) → single predicted rating
        layers.append(nn.Linear(input_size, 1))

        self.mlp = nn.Sequential(*layers)

    def forward(self, user_id, item_id):
        # get the embedding vectors
        # SYNTAX: () is used to access row of table, not [] so that it hooks into autograd and there is gradient tracking
        user_emb = self.user_embeddings(user_id)
        item_emb = self.item_embeddings(item_id)

        # concatenate along feature dimension
        x = torch.cat([user_emb, item_emb], dim=1)
        output = self.mlp(x)

        return output.squeeze()
