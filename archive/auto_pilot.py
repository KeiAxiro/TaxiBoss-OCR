# Simpan sebagai: 3_autopilot.py
import cv2
import numpy as np
import mss
import pydirectinput
import torch
import time

from archive.train_model import AutoRaceCNN

def main():
    # 1. Load Model yang sudah ditraining
    model = AutoRaceCNN()
    model.load_state_dict(torch.load('autorace_model.pth'))
    model.eval() # Mode prediksi

    sct = mss.mss()
    monitor = {"top": 0, "left": 0, "width": 1920, "height": 1080}
    
    print("Auto-pilot aktif dalam 3 detik...")
    time.sleep(3)

    while True:
        # Tangkap layar seperti saat merekam data
        screen = np.array(sct.grab(monitor))
        screen = cv2.cvtColor(screen, cv2.COLOR_BGRA2BGR)
        
        main_view = cv2.resize(screen[400:1200, 0:1920], (320, 160)) 
        minimap = cv2.resize(screen[50:350, 1500:1900], (160, 160))
        combined_image = np.hstack((main_view, minimap))
        
        # Persiapkan gambar untuk PyTorch (Convert ke Tensor, normalize)
        img_tensor = torch.FloatTensor(combined_image).permute(2, 0, 1).unsqueeze(0) / 255.0
        
        # Prediksi tombol dari Model CNN
        with torch.no_grad():
            prediction = model(img_tensor).numpy()[0]
        
        # Threshold: Jika AI yakin di atas 50%, tekan tombolnya
        w, a, s, d = prediction[0] > 0.5, prediction[1] > 0.5, prediction[2] > 0.5, prediction[3] > 0.5
        
        # Eksekusi dengan pydirectinput
        if w: pydirectinput.keyDown('w') 
        else: pydirectinput.keyUp('w')
            
        if a: pydirectinput.keyDown('a') 
        else: pydirectinput.keyUp('a')
            
        if d: pydirectinput.keyDown('d') 
        else: pydirectinput.keyUp('d')

        if cv2.waitKey(1) & 0xFF == ord('q'):
            pydirectinput.keyUp('w')
            pydirectinput.keyUp('a')
            pydirectinput.keyUp('d')
            break

if __name__ == "__main__":
    main()