import torch
import tomllib
from transformers import AutoModel, AutoTokenizer

with open("config.toml", 'rb') as f:
    config = tomllib.load(f)

# Initialize ESM2 transformer stack on GPU
encoder_name = config['sequence_encoder']['name']
tokenizer = AutoTokenizer.from_pretrained(encoder_name, do_lower_case=False)
encoder = AutoModel.from_pretrained(
    encoder_name, 
    output_hidden_states=True,
    ignore_mismatched_sizes=True,
    add_pooling_layer=False
).to('cuda').eval() # Set to evaluation mode explicitly