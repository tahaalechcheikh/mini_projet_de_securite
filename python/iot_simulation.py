import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from PIL import Image, ImageTk
import numpy as np
import pydicom
import pywt
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
from Crypto.Util import Counter
import os
import paho.mqtt.client as mqtt
import threading
import pickle

# --- Utility functions (copied or adapted from compressage_etcyptage.py) ---


def load_dcm_image(path):
    ds = pydicom.dcmread(path)
    img = ds.pixel_array.astype(np.float32)
    img = 255 * (img - np.min(img)) / (np.max(img) - np.min(img))
    return img.astype(np.float32)


def dwt_compress(img, wavelet='haar', level=1, threshold=4, quant_step=10):
    coeffs = pywt.wavedec2(img, wavelet=wavelet, level=level)
    # coeffs[0] is cA, coeffs[1:] are (cH, cV, cD) tuples
    cA, details = coeffs[0], coeffs[1:]
    new_details = []
    for (cH, cV, cD) in details:
        cH = np.where(np.abs(cH) < threshold, 0, cH)
        cV = np.where(np.abs(cV) < threshold, 0, cV)
        cD = np.where(np.abs(cD) < threshold, 0, cD)
        new_details.append((cH, cV, cD))
    new_coeffs = [cA] + new_details
    arr, slices = pywt.coeffs_to_array(new_coeffs)
    # Quantification
    arr = np.round(arr / quant_step) * quant_step
    return arr, slices, wavelet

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
    return padded

def aes_encrypt(img, key, mode='CBC'):
    padded = pad(img)
    img_bytes = padded.tobytes()
    iv = get_random_bytes(16)
    if mode == 'CBC':
        cipher = AES.new(key, AES.MODE_CBC, iv)
    elif mode == 'CFB':
        cipher = AES.new(key, AES.MODE_CFB, iv)
    elif mode == 'OFB':
        cipher = AES.new(key, AES.MODE_OFB, iv)
    elif mode == 'CTR':
        ctr = Counter.new(128)
        cipher = AES.new(key, AES.MODE_CTR, counter=ctr)
        iv = b''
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
        ctr = Counter.new(128)
        cipher = AES.new(key, AES.MODE_CTR, counter=ctr)
    else:
        raise ValueError("Mode non supporté")
    decrypted = cipher.decrypt(encrypted)
    return np.frombuffer(decrypted, dtype=np.float32).reshape(padded_shape)

def normalize_image(img):
    img = np.nan_to_num(img, nan=0.0, posinf=0.0, neginf=0.0)
    img = img.astype(np.float32)
    min_val = img.min()
    max_val = img.max()
    if max_val - min_val < 1e-5:
        return np.zeros_like(img, dtype=np.uint8)
    norm = (img - min_val) / (max_val - min_val) * 255
    return np.clip(norm, 0, 255).astype(np.uint8)

def array_to_photo(img):
    img = normalize_image(img)  # Only here convert to uint8 for display
    pil_img = Image.fromarray(img)
    pil_img = pil_img.convert("L")
    pil_img = pil_img.resize((256, 256))
    return ImageTk.PhotoImage(pil_img)

# --- MQTT Receiver Thread ---

class MQTTReceiver(threading.Thread):
    def __init__(self, app, broker="localhost", topic="medical/image"):
        super().__init__(daemon=True)
        self.app = app
        self.broker = broker
        self.topic = topic
        self.client = mqtt.Client()
        self.client.on_message = self.on_message

    def run(self):
        self.client.connect(self.broker, 1883, 60)
        self.client.subscribe(self.topic)
        self.client.loop_forever()

    def on_message(self, client, userdata, msg):
        data = pickle.loads(msg.payload)
        # Decrypt
        decrypted_bytes = aes_decrypt(
            data['encrypted'], data['key'], data['iv'], data['padded_shape'], data['mode']
        )
        # Decompress
        decompressed = dwt_decompress(
            decrypted_bytes.astype(np.float32), data['coeff_slices'], data['wavelet']
        )
        # Update GUI (must use .after for thread safety)
        def update_gui():
            self.app.display_image(np.frombuffer(data['encrypted'], dtype=np.float32).reshape(data['padded_shape']), 2)
            self.app.display_image(decrypted_bytes, 3)
            self.app.display_image(decompressed, 4)
            messagebox.showinfo("Receiver", "Image received, decrypted, and decompressed via MQTT!")
        self.app.root.after(0, update_gui)

# --- GUI Application ---

class IoTSimulationApp:
    def __init__(self, root):
        self.root = root
        self.root.title("IoT DICOM Compression & Encryption Simulation (with MQTT)")

        # Variables
        self.image_path = None
        self.image = None
        self.compressed = None
        self.coeff_slices = None
        self.wavelet = None
        self.encrypted = None
        self.iv = None
        self.padded_shape = None
        self.key = None
        self.mode = tk.StringVar(value="CBC")
        self.encrypted_img = None
        self.decrypted_img = None
        self.decompressed_img = None

        # Layout
        frm_top = tk.Frame(root)
        frm_top.pack(pady=10)

        btn_select = tk.Button(frm_top, text="Select DICOM Image", command=self.select_image)
        btn_select.grid(row=0, column=0, padx=5)

        tk.Label(frm_top, text="Encryption Mode:").grid(row=0, column=1, padx=5)
        self.cmb_mode = ttk.Combobox(frm_top, textvariable=self.mode, values=["CBC", "CFB", "OFB", "CTR"], state="readonly", width=5)
        self.cmb_mode.grid(row=0, column=2, padx=5)

        btn_compress_encrypt = tk.Button(frm_top, text="Compress & Encrypt", command=self.compress_encrypt)
        btn_compress_encrypt.grid(row=0, column=3, padx=5)

        btn_send = tk.Button(frm_top, text="Send via MQTT", command=self.send_mqtt)
        btn_send.grid(row=0, column=4, padx=5)

        # Image panels
        frm_imgs = tk.Frame(root)
        frm_imgs.pack(pady=10)

        self.lbls = []
        self.img_panels = []
        # Arrange as:
        # Original      Compressed   Encrypted
        # Decrypted     Decompressed
        layout = [
            ("Original",      0, 0),
            ("Compressed",    0, 1),
            ("Encrypted",     0, 2),
            ("Decrypted",     1, 0),
            ("Decompressed",  1, 1),
        ]
        for idx, (title, row, col) in enumerate(layout):
            lbl = tk.Label(frm_imgs, text=title)
            lbl.grid(row=row*2, column=col, pady=(10 if row > 0 else 0))
            self.lbls.append(lbl)
            panel = tk.Label(frm_imgs)
            panel.grid(row=row*2+1, column=col, padx=5)
            self.img_panels.append(panel)

        # Start MQTT receiver thread
        self.receiver = MQTTReceiver(self)
        self.receiver.start()

    def select_image(self):
        path = filedialog.askopenfilename(
            title="Select DICOM image",
            filetypes=[("DICOM files", "*.dcm"), ("All files", "*.*")]
        )
        if not path:
            return
        self.image_path = path

        # --- Display DICOM metadata ---
        ds = pydicom.dcmread(path)
        pixels = ds.pixel_array
        info = (
            f"Modality: {ds.get('Modality', 'Unknown')}\n"
            f"Photometric Interpretation: {ds.get('PhotometricInterpretation', 'Unknown')}\n"
            f"Bits Allocated: {ds.get('BitsAllocated', 'Unknown')}\n"
            f"Rows x Columns: {ds.Rows} x {ds.Columns}\n"
            f"Pixel min: {pixels.min()}\n"
            f"Pixel max: {pixels.max()}\n"
            f"Pixel dtype: {pixels.dtype}"
        )
        messagebox.showinfo("DICOM Info", info)

        # --- Load and display image as before ---
        self.image = load_dcm_image(path)
        self.display_image(self.image, 0)
        self.compressed = None
        self.encrypted = None
        self.decrypted_img = None
        self.decompressed_img = None
        for i in range(1, 5):
            self.img_panels[i].config(image='')

    def compress_encrypt(self):
        if self.image is None:
            messagebox.showerror("Error", "Please select a DICOM image first.")
            return
        # Compress
        self.compressed, self.coeff_slices, self.wavelet = dwt_compress(self.image)
        self.display_image(self.compressed, 1)
        # Encrypt
        self.key = get_random_bytes(16)
        mode = self.mode.get()
        self.encrypted, self.iv, self.padded_shape = aes_encrypt(self.compressed.astype(np.float32), self.key, mode)
        # Show encrypted as image (reshape and normalize)
        encrypted_array = np.frombuffer(self.encrypted, dtype=np.float32).reshape(self.padded_shape)
        self.encrypted_img = encrypted_array
        self.display_image(encrypted_array, 2)

    def send_mqtt(self):
        if self.encrypted is None or self.key is None or self.iv is None:
            messagebox.showerror("Error", "Please compress and encrypt the image first.")
            return
        mode = self.mode.get()
        # Prepare payload
        payload = pickle.dumps({
            'encrypted': self.encrypted,
            'key': self.key,
            'iv': self.iv,
            'padded_shape': self.padded_shape,
            'mode': mode,
            'coeff_slices': self.coeff_slices,
            'wavelet': self.wavelet
        })
        client = mqtt.Client()
        try:
            client.connect("localhost", 1883, 60)
            client.publish("medical/image", payload)
            client.disconnect()
            messagebox.showinfo("MQTT", "Encrypted image sent via MQTT!")
        except Exception as e:
            messagebox.showerror("MQTT Error", f"Could not send via MQTT: {e}")

    def display_image(self, img, idx):
        photo = array_to_photo(img)
        self.img_panels[idx].config(image=photo)
        self.img_panels[idx].image = photo

if __name__ == "__main__":
    root = tk.Tk()
    app = IoTSimulationApp(root)
    root.mainloop()