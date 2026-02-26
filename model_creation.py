#in this file will create different models for the object detection task
#DETR like model, anchor based model (YOLO, SSD, etc.)
#transformer based model (DETR, Deformable DETR, etc.)
#and other models that are relevant to the object detection task

from pyclbr import Class
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models as models
import torchvision.ops as ops
import torchvision.io as io
import numpy as np

from transformer import Transformer
from open_clip import create_model_and_transforms

#start with DETR like model using transformer encoder decoder architecture
class my_DETR_model(nn.Module):
    def __init__(self,num_classes,num_queries,num_heads,num_encoder_layers,num_decoder_layers,dim_feedforward,dropout,activation,) -> None: #num_queries is the number of max object we want to detect used by the cross attention decoder
        super().__init__()

        self.num_classes = num_classes
        self.num_queries = num_queries
        self.num_heads = num_heads
        self.num_encoder_layers = num_encoder_layers
        self.num_decoder_layers = num_decoder_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.activation = activation

        #self.init_encoder_image()
        #self.transformer = Transformer(d_model=512, nhead=8, num_encoder_layers=6, num_decoder_layers=6, dim_feedforward=2048, dropout=0.1, activation='relu')

        self.query_embed = nn.Parameter(torch.randn(num_queries, 512)) #learnable query tokens for the cross attention decoder
        self.class_embed = nn.Linear(512, num_classes + 1)
        self.bbox_embed = nn.Linear(512, 4)

        self.input_proj = nn.Conv2d(3, 512, kernel_size=1)
    
    def positional_encoding(self,x,max_len):
        pe = torch.zeros(max_len, x.shape[1]).to(x.device)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, x.shape[1], 2).float() * (-math.log(10000.0) / x.shape[1])).to(x.device)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1).to(x.device)
        return x + pe[:x.shape[0],:]
    def encoder_block(self):
        encoder_layer = nn.TransformerEncoderLayer(self.d_model, self.num_heads, self.dim_feedforward, self.dropout, self.activation)
        encoder_norm = nn.LayerNorm(self.d_model)
        self.encoder = nn.TransformerEncoder(encoder_layer, self.num_encoder_layers, encoder_norm)
        return self.encoder
    def decoder_block(self):
        self.decoder_layer = nn.TransformerDecoderLayer(self.d_model, self.num_heads, self.dim_feedforward, self.dropout, self.activation)
        self.decoder_norm = nn.LayerNorm(self.d_model)
        self.decoder = nn.TransformerDecoder(self.decoder_layer, self.num_decoder_layers, self.decoder_norm)
        return self.decoder


    def custom_encoder_image(self):
        if self.encoder_type == 'vit':
            visual, _, image_processor = create_model_and_transforms(model_name="ViT-B-16", pretrained="openai")
            self.encoder = visual.visual
        elif self.encoder_type == 'resnet':
            self.encoder = models.resnet50(pretrained=True)
        elif self.encoder_type == 'mobilenet':
            self.encoder = models.mobilenet_v2(pretrained=True)
        elif self.encoder_type == 'efficientnet':
            self.encoder = models.efficientnet_b0(pretrained=True)
        elif self.encoder_type == 'efficientnet_v2':
            self.encoder = models.efficientnet_v2_s(pretrained=True)
        elif self.encoder_type == 'custom':
            return self.encoder_block()

    def create_patch_embeddings(self,x):
        b,c,h,w = x.shape
        patches = x.reshape(b,c,h//self.patch_size,self.patch_size,w//self.patch_size,self.patch_size)
        patches = patches.permute(0,2,4,1,3,5)
        patches = patches.reshape(b,-1,c*self.patch_size*self.patch_size)
        b,num_patches,patch_dim = patches.shape #patch_dim is the patch_size^2 * c
        return patches

    def forward(self,x):
        encoder = self.custom_encoder_image()
        decoder = self.custom_decoder_image()
        b,_,h,w = x.shape
        self.query_embed = self.query_embed.unsqueeze(0).expand(b,-1,-1)
        if self.encoder_type == 'custom':
            x = self.create_patch_embeddings(x)
            x = self.positional_encoding(x,self.num_queries)
            x = self.encoder(x)
            x = self.decoder(x,self.query_embed)
            x = self.bbox_embed(x)
            return x
        else:
            x = self.encoder(x)
            


        



        return x
         

