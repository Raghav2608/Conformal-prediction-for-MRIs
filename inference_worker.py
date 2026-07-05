import torch
import argparse
from pathlib import Path
import nibabel as nib
import numpy as np
import torch.nn.functional as F
import os
from typing import List,Tuple
from base_model.inference import sliding_window_inference,probs_to_brats_labels
import torch.multiprocessing as mp
from inference_worker import worker
from itertools import batched
import math
from base_model.model import UNet3D

def z_score(vol, eps=1e-8):
    mask = vol > 0
    if not mask.any():
        return vol
    m, s = vol[mask].mean(), vol[mask].std() + eps
    out = np.zeros_like(vol)
    out[mask] = (vol[mask] - m) / s
    return out

def load_modalities(patient_path:str) -> Tuple[List[torch.Tensor],]:
    modalities = []
    seg = None
    for file_name in os.listdir(patient_path):
        reg_nib = nib.load(os.path.join(patient_path,file_name))
        mri = np.array(reg_nib.get_fdata())
        if "seg" in file_name:
            seg = mri
            continue
        
        reg_nib = nib.load(os.path.join(patient_path,file_name))
        mri = np.array(reg_nib.get_fdata())
        modalities.append(z_score(mri))
    return modalities,seg

def worker(model_path:str,files:List[str],gpu_id:int,architecture:torch.nn.Module):
    device = torch.device(f"cuda:{gpu_id}")
    weights = torch.load(model_path)
    model = architecture
    model.load_state_dict(weights["model"])
    model.to(device)
    model.eval()

    for file in files:
        modalities, _ = load_modalities(file)
        modalities = np.stack(modalities,axis=0)
        modalities = torch.Tensor(modalities) #don't use from_numpy it creates a double_tensor
        modalities = modalities.unsqueeze(0)
        
        #perform sliding window inference
        segmented_image = sliding_window_inference(
        model=model.to(device),
        image=modalities.to(device),
        device=device
        )
        #shape of segmented_mask should be (3,H,W,D)
    
        #create mask after inference
        masked_image = probs_to_brats_labels(
        segmented_image.squeeze(0)
        )
        #shape of mask should be (H,W,D) 
        
        np.save(file=file + "/" +"prediction_mask.npy",arr=masked_image)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True) 
    num_gpus = torch.cuda.device_count()

    current_image_path = "/kaggle/working/BraTS2021_Training_Data/Cal"
    files = []
    
    for patient in os.listdir(current_image_path):
        patient_path = os.path.join(current_image_path,patient)
        files.append(patient_path)

    chunks = []
    for batch in batched(files,math.ceil(len(files)/num_gpus)):
        chunks.append(batch)

    with mp.Pool(processes=num_gpus) as pool:
        args = [("/kaggle/input/models/raghavbaheti/seg-v2/pytorch/default/1/best_model (4).pt",
                chunks[gpu_id],
                gpu_id,
                UNet3D()) for gpu_id in range(num_gpus)]
        results = pool.starmap(worker, args)