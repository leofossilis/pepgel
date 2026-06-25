# Sequence utils #
import torch
from tqdm import tqdm
from subutility.id_maps import *
from subutility.seq_encoder import *

def get_embeddings(seq, esm_model, esm_tokenizer):
    with torch.no_grad():
        encoded_data = tokenizer (seq, padding=True, return_tensors='pt').to('cuda')
        outputs = encoder(**encoded_data)
        embeddings = outputs.last_hidden_state #[:, 0, :]
    #torch.cuda.empty_cache()
    del encoded_data, outputs
    return embeddings.mean(dim=0)[0].squeeze(0)

def generate_embeddings(seq, encoder, tokenizer):
    for param in encoder.parameters():
            param.requires_grad = False
            
    is_frozen = all(p.requires_grad == False for p in encoder.parameters())
    print(f'all weights are frozen: {is_frozen}')
        
    embs = []
    with torch.no_grad():
        for s in tqdm(seq,total=len(seq),desc='Generating embeddings'):
            e = get_embeddings(s,esm_model=encoder, esm_tokenizer=tokenizer).to(torch.float16)
            embs.append(e.cpu())
    return embs