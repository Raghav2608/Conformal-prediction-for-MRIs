import torch
import nibabel as nib
import numpy as np
# from .inference import sliding_window_inference
import scipy.ndimage as ndi
from numpy.typing import NDArray
from typing import List,Tuple
import math
import os
import matplotlib.pyplot as plt
def cross_kernel(kernel_size:int) -> NDArray :
    k = np.zeros((kernel_size, kernel_size, kernel_size), dtype=np.uint8)
    c = kernel_size // 2
    k[c, c, :] = 1
    k[c, :, c] = 1
    k[:, c, c] = 1
    return k

def dilate(kernel_size:int,image:NDArray,iterations:int) -> NDArray:
    kernel = cross_kernel(kernel_size=kernel_size)
    for _ in range(iterations):
        image = ndi.binary_dilation(image, structure=kernel)
    return np.array(image)


def coverage_ratio(prediction:NDArray,label:NDArray,lam:int):
    """
    Fraction of mask_a's foreground that overlaps with mask_b's foreground.
    coverage = |A ∩ B| / |A|
    """
    prediction = dilate(3,prediction,lam)
    prediction_mask = prediction > 0
    label_mask = label > 0

    if prediction_mask != label_mask:
        raise ValueError(f"Shape mismatch: {prediction_mask.shape} vs {label_mask.shape}")

    intersection = np.logical_and(prediction_mask, label_mask).sum()
    area_a = label_mask.sum()

    if area_a == 0:
        return 0.0  # or np.nan, depending on how you want to handle empty masks

    return intersection / area_a



def compute_non_conformity_score(threshold:float,prediction:NDArray,label:NDArray) -> int:
    lambda_list = range(100)
    for lam in lambda_list:
        score = coverage_ratio(prediction,label,lam)
        if score > threshold:
            return lam



def conformalize(threshold:float,alpha:float,predictions:List[NDArray],labels:List[NDArray]) -> int:
    assert len(predictions) == len(labels)
    n = len(predictions)
    chosen_lamdas: List[int] = []
    quantile_index = math.ceil((n + 1)*(1 - alpha))
    
    for index, prediction in enumerate(predictions):
        label = labels[index]
        chosen_lamda = compute_non_conformity_score(threshold,prediction,label)
        chosen_lamdas.append(chosen_lamda)
    
    chosen_lamdas.sort()
    picked_lamda = chosen_lamdas[quantile_index]
    return picked_lamda

def z_score(vol, eps=1e-8):
    mask = vol > 0
    if not mask.any():
        return vol
    m, s = vol[mask].mean(), vol[mask].std() + eps
    out = np.zeros_like(vol)
    out[mask] = (vol[mask] - m) / s
    return out

def load_modalities(patient_path:str) -> Tuple[List[torch.Tensor],torch.Tensor]:
    seg = None
    modalities = []
    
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

def show_side_by_side(vol1, vol2, axis=2, cmap='gray', titles=('Volume 1', 'Volume 2')):
    n_slices = vol1.shape[axis]
    
    for i in range(n_slices):
        slice1 = np.take(vol1, i, axis=axis)
        slice2 = np.take(vol2, i, axis=axis)

        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        axes[0].imshow(slice1, cmap=cmap)
        axes[0].set_title(f'{titles[0]} - slice {i}')
        axes[0].axis('off')

        axes[1].imshow(slice2, cmap=cmap)
        axes[1].set_title(f'{titles[1]} - slice {i}')
        axes[1].axis('off')

        plt.tight_layout() 
        plt.show()

if __name__ == "__main__":
    print(cross_kernel(3))   

    

