import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
diffusers_src_path = os.path.abspath(os.path.join(current_dir, "../diffusers/src"))
sys.path.insert(0, diffusers_src_path)

print("Using diffusers from:", diffusers_src_path)

import torch
from huggingface_hub import hf_hub_download, upload_file
from diffusers import DiffusionPipeline
from diffusers.models import AutoencoderKL
from safetensors.torch import load_file
from PIL import Image
from diffusers.models.autoencoders.vae import Encoder
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import random
import numpy as np
from datetime import datetime
from torchvision import models, transforms
import pickle
from sense_new import sense_v1
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

def preload(path, start_sub = 0, num_sub_per_type = 2, acc = 4.0, num_sl = 10, Cartesian = False, contrast_type = 3):
    subdirs = sorted(os.listdir(path))
    subdir = subdirs[contrast_type]
    fnames = [filename for filename in sorted(os.listdir(os.path.join(path, subdir))) if filename.endswith('.pickle')]
    print(subdir, '- loading', num_sub_per_type, 'of', len(fnames), 'subjects')

    subpath = os.path.join(path, subdir)
    train_fnames = fnames[start_sub:start_sub+num_sub_per_type]
    
    train_ksp, train_csm = None, None
    for j, train_fname in enumerate(train_fnames):
        with open(os.path.join(subpath, train_fname), 'rb') as f:
            ksp, csm = pickle.load(f)
            ksp, csm = ksp[:num_sl], csm[:num_sl]
            if j == 0:
                train_ksp = torch.tensor(ksp)
                train_csm = torch.tensor(csm)
            else:
                train_ksp = torch.cat((train_ksp, torch.tensor(ksp)))
                train_csm = torch.cat((train_csm, torch.tensor(csm)))
            print('ksp:', ksp.shape, '\tcsm:', csm.shape)
    
    if acc == 0:
        mask = torch.ones_like(train_ksp)
    else:
        mask_filename = 'poisson_mask_2d_acc4.0_320by320.npy'
        mask_np = np.load(mask_filename).astype(np.complex64)
        mask_np = np.tile(mask_np, [train_ksp.shape[0],train_ksp.shape[1],1,1])
        mask = torch.tensor(mask_np)
    
    print(f"Loaded dataset of {train_ksp.shape[0]} slices\n")
    return train_ksp, train_csm, mask

def preprocess(ksp, csm, mask):
    coil_imgs = torch.fft.ifftshift(
        torch.fft.ifft2(
            torch.fft.ifftshift(ksp, dim=[-1,-2]), dim=[-1,-2], norm="ortho"
        ), dim=[-1,-2]
    )

    org = torch.sum(coil_imgs * torch.conj(csm), dim=1, keepdim=True)
    us_ksp = ksp * mask
    return org, us_ksp.type(torch.complex64), csm.type(torch.complex64), mask

class DataGenBrain(Dataset):
    def __init__(self, start_sub=0, num_sub=1, device='cuda', acc=4.0, mask_type=False, 
                 data_path='/scratch/zbz4gu/FastMRI brain data/', contrast=3):
        self.path = data_path
        self.start_sub = start_sub
        self.num_sub = num_sub
        self.device = device
        self.acc = acc
        self.type = mask_type
        self.contrast = contrast
        
        self.ksp, self.csm, self.msk = preload(
            self.path, self.start_sub, self.num_sub,
            acc=self.acc, num_sl=10, Cartesian=self.type, contrast_type=self.contrast
        )
        self.org, self.us_ksp, self.csm, self.msk = preprocess(self.ksp, self.csm, self.msk)

    def __len__(self):
        return self.org.size(0)
   
    def __getitem__(self, i):
        return (
            self.org[i:i+1].to(self.device),
            self.us_ksp[i:i+1].to(self.device),
            self.csm[i:i+1].to(self.device),
            self.msk[i:i+1].to(self.device),
        )

print("\n\nMRI Inference\n\n")
subject = "mri_brain"
main_dir = "/home/zbz4gu/LatentConstraints"
results_dir = "/home/zbz4gu/LatentConstraints/MRI_inference_results1"

# ======= PRETRAINED MODEL IMPORT
pipe = DiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16,
    variant="fp16",
).to("cuda")

# lora_path = f'{main_dir}/{subject}_model'
# pipe.load_lora_weights(lora_path, weight_name="pytorch_lora_weights.safetensors")

# embedding_path = f"{main_dir}/{subject}_model/{subject}_model_emb.safetensors"
lora_path = f'{main_dir}/models_training/{subject}_model1'
pipe.load_lora_weights(lora_path, weight_name="pytorch_lora_weights.safetensors")

embedding_path = f"{main_dir}/models_training/{subject}_model1/{subject}_model1_emb.safetensors"
state_dict = load_file(embedding_path)
pipe.load_textual_inversion(
    state_dict["clip_l"], token=["<s0>", "<s1>"],
    text_encoder=pipe.text_encoder, tokenizer=pipe.tokenizer
)
pipe.load_textual_inversion(
    state_dict["clip_g"], token=["<s0>", "<s1>"],
    text_encoder=pipe.text_encoder_2, tokenizer=pipe.tokenizer_2
)

num_images = 1
pipe.encoder_train = True
prompt = "MRI brain scan, T2-weighted"
pipe.starting_step = 15
pipe.framework = "mri"
pipe.constraint = True

pipe.current_date = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
pipe.early_prj_stop_flag = False

def save_tensor_as_image(tensor, file_path, saving_mode='L'):
    tensor = tensor.cpu().detach().numpy()
    tensor = np.clip(tensor, -1, 1)
    tensor += 1
    tensor *= 0.5
    tensor = (tensor * 255).astype(np.uint8)
    image = Image.fromarray(tensor, mode=saving_mode)
    image.save(file_path)

def convert_to_grayscale(image_tensor):
    if image_tensor.ndim == 4:
        weights = torch.tensor([0.2989, 0.5870, 0.1140], device=image_tensor.device).view(1, 3, 1, 1)
    elif image_tensor.ndim == 3:
        weights = torch.tensor([0.2989, 0.5870, 0.1140], device=image_tensor.device).view(3, 1, 1)
    else:
        raise ValueError("Unexpected image tensor shape!")

    grayscale_image = (weights * image_tensor).sum(dim=1 if image_tensor.ndim == 4 else 0, keepdim=True)
    return grayscale_image

dataset = DataGenBrain(start_sub=0, num_sub=1, device='cuda', 
                       data_path="/scratch/zbz4gu/FastMRI brain data")
loader = DataLoader(dataset, batch_size=1, shuffle=False)

for idx, (org, us_ksp, csm, mask) in enumerate(loader):
    print(f"\n>>> Inference on sample {idx+1} ...")
    pipe.image_count = idx + 1

    us_ksp = us_ksp.squeeze(0)
    csm = csm.squeeze(0) 
    mask = mask.squeeze(0)

    A = sense_v1(30)

    file_name = f"mri_image_{idx+1}.png"

    save_path = os.path.join(results_dir, file_name)

    pipe.first_cycle = True

    image = pipe(
        prompt=prompt,
        height=320,
        width=320,
        num_inference_steps=25,
        cross_attention_kwargs={"scale": 1.0},
        b=us_ksp,
        tstCsm=csm,
        tstMask=mask,
        A=A
    )
    
    image = image.float().cpu().detach().numpy()
    image = image[0] #SZ
    real_part = image[0]  # hly
    imag_part = image[1]  # hly
    magnitude = np.sqrt(real_part**2 + imag_part**2) # hly
    magnitude -= magnitude.min()  # hly
    magnitude /= magnitude.max()  # hly
    magnitude = (magnitude * 255).astype(np.uint8) # hly
    image = Image.fromarray(magnitude) #SZ
    image.save(save_path)
    # save_tensor_as_image(image.squeeze(), save_path, "L")
    print(f"Saved image at: {save_path}")

    # image = torch.mean(image, dim=1, keepdim=True)
    # save_tensor_as_image(image.squeeze(), save_path, "L")
    # print(f"Saved image at: {save_path}")

    # tensor = image.squeeze()
    # tensor = convert_to_grayscale(tensor).squeeze()
    # tensor = tensor.cpu().detach().numpy()
    # tensor = (tensor - tensor.min()) / (tensor.max() - tensor.min() + 1e-8)  
    # tensor = (tensor * 255).astype(np.uint8)
    # image = Image.fromarray(tensor, mode="L")
    # image.save(save_path)

print("Done!")