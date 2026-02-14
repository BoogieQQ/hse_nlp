import torch
import copy

import torch.nn as nn
import numpy as np
from sklearn.decomposition import TruncatedSVD

class EmbeddingFactorization(nn.Module):

    def __init__(self, vocab_size, embed_dim, hidden_embed_dim=64):
        super().__init__()
        self.vocab_size  = vocab_size
        self.embed_dim  = embed_dim
        self.hidden_embed_dim = hidden_embed_dim
        
        self.A = nn.Embedding(vocab_size, hidden_embed_dim)
        self.B = nn.Linear(hidden_embed_dim, embed_dim, bias=False)
        
    def forward(self, input_ids):
        embeds = self.B(self.A(input_ids))
        return embeds
    
    def init_by_svd(self, orig_embeds):
        embedding_matrix = orig_embeds.weight.data.cpu().numpy()
        
        svd = TruncatedSVD(n_components=self.hidden_embed_dim)
        US = svd.fit_transform(embedding_matrix)
        V = svd.components_

        self.A.weight.data.copy_(torch.from_numpy(US))
        self.B.weight.data.copy_(torch.from_numpy(V.T))

class MyALBERT(nn.Module):
    def __init__(self, model, hidden_embed_dim=64):
        super().__init__()
        
        self.model = copy.deepcopy(model)
        
        orig_embeds = self.model.bert.embeddings.word_embeddings

        new_embeds = EmbeddingFactorization(
            orig_embeds.num_embeddings, 
            orig_embeds.embedding_dim, 
            hidden_embed_dim
        )
        
        new_embeds.init_by_svd(orig_embeds)
        
        self.model.bert.embeddings.word_embeddings = new_embeds

    def forward(self, input_ids=None, attention_mask=None,labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)