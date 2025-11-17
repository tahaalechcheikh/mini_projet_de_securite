import pydicom
import pywt
import numpy as np
import os
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
from Crypto.Util import Counter
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import matplotlib.pyplot as plt
import time
import matplotlib
import pandas as pd
import tkinter as tk
from tkinter import filedialog

def load_dcm_image(path):
    ds = pydicom.dcmread(path)
    img = ds.pixel_array.astype(np.float32)
    img = 255 * (img - np.min(img)) / (np.max(img) - np.min(img))
    return img.astype(np.float32)

def dwt_compress(img, wavelet='haar', level=1, threshold=4, quant_step=10):
    coeffs = pywt.wavedec2(img, wavelet=wavelet, level=level)
    cA, details = coeffs[0], coeffs[1:]
    new_details = []
    for (cH, cV, cD) in details:
        cH = np.where(np.abs(cH) < threshold, 0, cH)
        cV = np.where(np.abs(cV) < threshold, 0, cV)
        cD = np.where(np.abs(cD) < threshold, 0, cD)
        new_details.append((cH, cV, cD))
    new_coeffs = [cA] + new_details
    arr, slices = pywt.coeffs_to_array(new_coeffs)
    arr = np.round(arr / quant_step) * quant_step
    return arr.astype(np.float32), slices, wavelet

def dwt_decompress(arr, coeff_slices, wavelet):
    coeffs = pywt.array_to_coeffs(arr, coeff_slices, output_format='wavedec2')
    img = pywt.waverec2(coeffs, wavelet)
    img = np.clip(img, 0, 255)
    return img.astype(np.float32)

def pad(img):
    h, w = img.shape
    pad_h = (16 - h % 16) if h % 16 != 0 else 0
    pad_w = (16 - w % 16) if w % 16 != 0 else 0
    padded = np.pad(img, ((0, pad_h), (0, pad_w)), 'constant')
    return padded.astype(np.float32)

def aes_encrypt(img, key, mode='CBC', nonce=None):
    padded = pad(img)
    if padded.dtype == np.uint8:
        img_bytes = padded.tobytes()
    else:
        img_bytes = padded.astype(np.float32).tobytes()

    if mode == 'CBC':
        iv = get_random_bytes(16)
        cipher = AES.new(key, AES.MODE_CBC, iv)
    elif mode == 'CFB':
        iv = get_random_bytes(16)
        cipher = AES.new(key, AES.MODE_CFB, iv)
    elif mode == 'OFB':
        iv = get_random_bytes(16)
        cipher = AES.new(key, AES.MODE_OFB, iv)
    elif mode == 'CTR':
        if nonce is None:
            nonce = get_random_bytes(8)
        counter = Counter.new(64, prefix=nonce, initial_value=0)
        cipher = AES.new(key, AES.MODE_CTR, counter=counter)
        iv = nonce
    else:
        raise ValueError("Mode non supporté")

    encrypted = cipher.encrypt(img_bytes)
    return encrypted, iv, padded.shape

def aes_decrypt(encrypted, key, iv, padded_shape, mode='CBC'):
    if mode == 'CBC':
        cipher = AES.new(key, AES.MODE_CBC, iv)
    elif mode == 'CFB':
        cipher = AES.new(key, AES.MODE_CFB, iv)
    elif mode == 'OFB':
        cipher = AES.new(key, AES.MODE_OFB, iv)
    elif mode == 'CTR':
        cipher = AES.new(key, AES.MODE_CTR, nonce=iv)
    else:
        raise ValueError("Mode non supporté")
    decrypted = cipher.decrypt(encrypted)
    arr = np.frombuffer(decrypted, dtype=np.float32)
    if arr.size != np.prod(padded_shape):
        arr = np.resize(arr, np.prod(padded_shape))
    return arr.reshape(padded_shape)

def get_metrics(original, decrypted):
    original = original.astype(np.float32)
    decrypted = decrypted.astype(np.float32)
    data_range = original.max() - original.min()
    if data_range < 1e-5:
        return 0.0, 1.0
    psnr = peak_signal_noise_ratio(original, decrypted, data_range=data_range)
    ssim = structural_similarity(original, decrypted, data_range=data_range)
    return psnr, ssim

def get_correlation(image):
    """Calcule la corrélation entre pixels voisins horizontaux."""
    img = image.astype(np.float32)
    img_flat = img.flatten()
    img_shift = np.roll(img_flat, -1)
    # On ignore le dernier pixel pour éviter le débordement
    return np.corrcoef(img_flat[:-1], img_shift[:-1])[0, 1]

def get_npcr_uaci(original, encrypted):
    original_uint8 = normalize_image(original, warn=False)
    encrypted_uint8 = normalize_image(encrypted, warn=False)
    diff = original_uint8 ^ encrypted_uint8
    size = diff.size
    if size == 0:
        npcr = np.inf
        uaci = np.inf
    else:
        npcr = np.sum(diff != 0) / size * 100
        uaci = np.mean(np.abs(original_uint8 - encrypted_uint8)) / 255 * 100
    return npcr, uaci

def normalize_image(img, warn=True):
    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    img = img.astype(np.float32)
    min_val = img.min()
    max_val = img.max()
    denom = max_val - min_val
    if not np.isfinite(min_val) or not np.isfinite(max_val) or (denom < 1e-5) or (max_val < min_val):
        if warn:
            print(f"Warning: Invalid image values detected in normalize_image. min={min_val}, max={max_val}")
        # Return an array filled with inf if division by zero would occur
        return np.full_like(img, np.inf, dtype=np.float32)
    norm = (img - min_val) / denom * 255
    norm = np.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(norm, 0, 255).astype(np.uint8)

def get_entropy(image):
    hist = np.histogram(image, bins=256)[0]
    prob = hist / np.sum(hist)
    return -np.sum([p * np.log2(p) for p in prob if p > 0])

def select_dcm_file():
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select DICOM image",
        filetypes=[("DICOM files", "*.dcm"), ("All files", "*")]
    )
    root.destroy()
    return file_path

def safe_entropy(image):
    """Calculate entropy safely, returning np.nan if image is invalid."""
    if image is None or not np.any(np.isfinite(image)):
        return np.nan
    # Ensure we have uint8 values for histogram
    if image.dtype != np.uint8:
        image = normalize_image(image, warn=False)
    hist = np.histogram(image, bins=256)[0]
    prob = hist / hist.sum()
    entropy = -np.sum([p * np.log2(p) for p in prob if p > 0])
    return entropy if np.isfinite(entropy) else np.nan

def safe_correlation(image):
    """Calculate correlation safely, returning np.nan if image is invalid."""
    if image is None or not np.any(np.isfinite(image)):
        return np.nan
    if np.all(image == image.flat[0]):  # Constant image
        return np.nan
    try:
        return get_correlation(image)
    except:
        return np.nan

def get_npcr_uaci_encrypted(encrypted1, encrypted2):
    """Calculate NPCR and UACI directly on encrypted bytes."""
    # Convert to uint8 arrays
    arr1 = np.frombuffer(encrypted1, dtype=np.uint8)
    arr2 = np.frombuffer(encrypted2, dtype=np.uint8)
    
    # Ensure same length
    min_len = min(len(arr1), len(arr2))
    arr1 = arr1[:min_len]
    arr2 = arr2[:min_len]
    
    # Calculate NPCR
    diff = arr1 != arr2
    npcr = np.sum(diff) / min_len * 100
    
    # Calculate UACI
    uaci = np.mean(np.abs(arr1.astype(np.int16) - arr2.astype(np.int16))) / 255 * 100
    
    return npcr, uaci

# --- MAIN SCRIPT ---

# Ask user to select a DICOM image
image_path = select_dcm_file()
if not image_path:
    print("No image selected. Exiting.")
    exit()

key = get_random_bytes(16)
modes = ['CBC', 'CFB', 'OFB', 'CTR']

all_results = []

# 1. Compression des images médicales à l’aide de la Transformation en Ondelettes Discrète (DWT)
# Chargement et normalisation de l'image DICOM
image = load_dcm_image(image_path)
print(f"Loaded image: min={image.min()}, max={image.max()}, dtype={image.dtype}, shape={image.shape}")
# Compression DWT
compressed, coeff_slices, wavelet = dwt_compress(image, threshold=4, quant_step=10)
print(f"Compressed: min={compressed.min()}, max={compressed.max()}, dtype={compressed.dtype}")
# Décompression pour évaluer la qualité de la compression seule
decompressed = dwt_decompress(compressed, coeff_slices, wavelet)
print(f"Decompressed: min={decompressed.min()}, max={decompressed.max()}, dtype={decompressed.dtype}")
compressed_uint8 = normalize_image(compressed)
decompressed_uint8 = normalize_image(decompressed)

base_name = os.path.splitext(os.path.basename(image_path))[0]

# Création des dossiers pour sauvegarder les résultats
main_dir = f"resultats/{base_name}"
os.makedirs(main_dir, exist_ok=True)
os.makedirs(f"{main_dir}/histogrammes_comparés", exist_ok=True)
os.makedirs(f"{main_dir}/images_compressées", exist_ok=True)
os.makedirs(f"{main_dir}/images_chiffrées", exist_ok=True)
os.makedirs(f"{main_dir}/images_dechiffrees", exist_ok=True)
os.makedirs(f"{main_dir}/images_decompressées", exist_ok=True)
os.makedirs(f"{main_dir}/images_originales", exist_ok=True)

# Sauvegarde des images originales et compressées
orig_img_path = f"{main_dir}/images_originales/{base_name}_original.png"
comp_img_path = f"{main_dir}/images_compressées/{base_name}_compressed.png"
plt.imsave(orig_img_path, normalize_image(image), cmap='gray')
plt.imsave(comp_img_path, normalize_image(compressed), cmap='gray')

# 2. Chiffrement des images médicales compressées en utilisant AES-128 bits dans 4 modes
psnr_comp, ssim_comp = get_metrics(image, decompressed_uint8)

for mode in modes:
    print(f"\n--- Traitement AES mode {mode} ---")
    start = time.time()
    # Génération d'un IV/nonce unique par mode
    if mode == 'CTR':
        iv_or_nonce = get_random_bytes(8)
    else:
        iv_or_nonce = get_random_bytes(16)

    # Chiffrement de l'image compressée
    encrypted, iv, padded_shape = aes_encrypt(compressed, key, mode, nonce=iv_or_nonce if mode == 'CTR' else None)
    # Déchiffrement
    decrypted = aes_decrypt(encrypted, key, iv, padded_shape, mode)
    decompressed = dwt_decompress(decrypted, coeff_slices, wavelet)
    elapsed = time.time() - start

    # 3. Évaluation de la qualité d’image après cryptage et décryptage
    # PSNR : qualité visuelle (dB)
    psnr, ssim = get_metrics(image, decompressed)
    # SSIM : similarité structurelle (0 à 1)
    # NPCR/UACI sur l'image déchiffrée (pour la qualité de reconstruction)
    norm_orig = normalize_image(image)
    norm_decomp = normalize_image(decompressed)
    # NPCR/UACI sur l'image déchiffrée (peu pertinent, mais inclus pour analyse)
    npcr_img, uaci_img = get_npcr_uaci(norm_orig, norm_decomp)
    # Entropie et corrélation pour l'analyse statistique
    entropy_original = get_entropy(norm_orig)
    corr_orig = get_correlation(norm_orig)
    corr_decrypted = get_correlation(norm_decomp)

    # Sauvegarde des images déchiffrées et décompressées
    plt.imsave(f"{main_dir}/images_chiffrées/{base_name}_{mode}_encrypted.png", np.zeros_like(norm_orig), cmap='gray')
    with open(f"{main_dir}/images_chiffrées/{base_name}_{mode}_encrypted_with_key.bin", "wb") as f:
        f.write(key)
        f.write(iv)
        f.write(encrypted)
    plt.imsave(f"{main_dir}/images_dechiffrees/{base_name}_{mode}_decrypted.png", norm_decomp, cmap='gray')
    decompressed_uint8 = normalize_image(decompressed)
    plt.imsave(f"{main_dir}/images_dechiffrees/{base_name}_{mode}_decompressed.png", decompressed_uint8, cmap='gray')
    plt.imsave(f"{main_dir}/images_decompressées/{base_name}_{mode}_decompressed.png", decompressed_uint8, cmap='gray')

    # Histogrammes
    hist_labels = [
        ("original", norm_orig, "black"),
        ("compressed", compressed_uint8, "blue"),
        ("decrypted", norm_decomp, "green"),
        ("decompressed", decompressed_uint8, "orange"),
        ("encrypted", np.frombuffer(encrypted, dtype=np.uint8), "red"),
    ]
    for label, data, color in hist_labels:
        plt.figure(figsize=(6, 4))
        plt.hist(data.ravel(), bins=256, color=color, alpha=0.7)
        plt.title(f"{label.capitalize()} - {base_name} [{mode}]")
        plt.xlabel("Pixel Value")
        plt.ylabel("Frequency")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"{main_dir}/histogrammes_comparés/{base_name}_{mode}_hist_{label}.png")
        plt.close()

    # Histogrammes de corrélation (scatter plot pixel vs pixel+1)
    corr_labels = [
        ("original", norm_orig, "black"),
        ("compressed", compressed_uint8, "blue"),
        ("decrypted", norm_decomp, "green"),
        ("decompressed", decompressed_uint8, "orange"),
        ("encrypted", np.frombuffer(encrypted, dtype=np.uint8), "red"),
    ]
    for label, data, color in corr_labels:
        flat = data.flatten()
        plt.figure(figsize=(5, 5))
        plt.scatter(flat[:-1], flat[1:], s=0.5, color=color, alpha=0.5)
        plt.title(f"Corrélation {label.capitalize()} - {base_name} [{mode}]")
        plt.xlabel("Pixel i")
        plt.ylabel("Pixel i+1")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"{main_dir}/histogrammes_comparés/{base_name}_{mode}_corr_{label}.png")
        plt.close()

    # NPCR/UACI sur données chiffrées (résistance aux attaques)
    compressed_uint8_for_enc = normalize_image(compressed)
    compressed_mod_uint8 = compressed_uint8_for_enc.copy()
    compressed_mod_uint8[0, 0] = np.uint8(compressed_mod_uint8[0, 0] + 10)

    if mode == 'CTR':
        shared_nonce = iv_or_nonce
        encrypted_orig, _, padded_shape = aes_encrypt(compressed_uint8_for_enc, key, mode, nonce=shared_nonce)
        encrypted_mod, _, _ = aes_encrypt(compressed_mod_uint8, key, mode, nonce=shared_nonce)
    else:
        shared_iv = iv_or_nonce
        encrypted_orig, _, padded_shape = aes_encrypt(compressed_uint8_for_enc, key, mode, nonce=None)
        encrypted_mod, _, _ = aes_encrypt(compressed_mod_uint8, key, mode, nonce=None)

    # NPCR : pourcentage de pixels modifiés entre deux images chiffrées (doit être proche de 99%)
    # UACI : variation moyenne d'intensité (doit être proche de 33%)
    npcr_enc, uaci_enc = get_npcr_uaci_encrypted(encrypted_orig, encrypted_mod)
    encrypted_bytes_uint8 = np.frombuffer(encrypted, dtype=np.uint8)
    entropy_encrypted = safe_entropy(encrypted_bytes_uint8)

    # 4. Ajout des résultats pour le tableau comparatif
    all_results.append({
        "Image": os.path.basename(image_path),
        "Mode": mode,
        "Time (s)": round(elapsed, 4),
        # PSNR : qualité visuelle (dB)
        "PSNR_Compression": round(psnr_comp, 2),
        "SSIM_Compression": round(ssim_comp, 4),
        "PSNR": round(psnr, 2),
        # SSIM : similarité structurelle (0 à 1)
        "SSIM": round(ssim, 4),
        # NPCR/UACI sur image déchiffrée (pour info)
        "NPCR_Image (%)": round(npcr_img, 2),
        "UACI_Image (%)": round(uaci_img, 2),
        # NPCR/UACI sur données chiffrées (critère de sécurité)
        "NPCR_Encrypted (%)": round(npcr_enc, 2),
        "UACI_Encrypted (%)": round(uaci_enc, 2),
        "Entropy_Original": round(entropy_original, 4),
        "Entropy_Encrypted": round(entropy_encrypted, 4) if np.isfinite(entropy_encrypted) else "N/A",
        "Corr_Orig": round(corr_orig, 4),
        "Corr_Decrypted": round(corr_decrypted, 4)
    })

# Génération du tableau comparatif final
results_df = pd.DataFrame(all_results)
column_order = [
    "Image", "Mode", "Time (s)",
    "PSNR_Compression", "SSIM_Compression",
    "PSNR", "SSIM",
    "NPCR_Image (%)", "UACI_Image (%)",
    "NPCR_Encrypted (%)", "UACI_Encrypted (%)",
    "Entropy_Original", "Entropy_Encrypted",
    "Corr_Orig", "Corr_Decrypted"
]
results_df = results_df[column_order]

# Sauvegarde du tableau comparatif
results_csv = os.path.join(main_dir, f"resultats_summary_{int(time.time())}.csv")
results_df.to_csv(results_csv, index=False)
print(f"\nTableau comparatif sauvegardé dans {results_csv}")

# Affichage du tableau comparatif
print("\n===== Tableau comparatif des modes AES =====")
print(results_df.to_string(index=False))

print("\nInterprétation des métriques :")
print("- PSNR (dB) : >30 dB = très bonne qualité visuelle (imagerie médicale)")
print("- SSIM (0-1) : proche de 1 = structure préservée")
print("- NPCR_Encrypted (%) : proche de 99% = chiffrement très sensible aux changements")
print("- UACI_Encrypted (%) : proche de 33% = chiffrement efficace (forte variation d'intensité)")
