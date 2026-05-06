# Simpan sebagai: 1_data_collector.py
import cv2
import numpy as np
import mss
import keyboard # pip install keyboard
import time
import os
import csv

# Buat folder dataset
if not os.path.exists("dataset"):
    os.makedirs("dataset")
    os.makedirs("dataset/images")

def get_key_state():
    # Menangkap kombinasi tombol yang sedang ditekan
    w = 1 if keyboard.is_pressed('w') else 0
    a = 1 if keyboard.is_pressed('a') else 0
    s = 1 if keyboard.is_pressed('s') else 0
    d = 1 if keyboard.is_pressed('d') else 0
    return [w, a, s, d]

def main():
    print("Merekam data dalam 3 detik... Setir dengan rapi!")
    time.sleep(3)
    
    sct = mss.MSS()
    # Sesuaikan dengan resolusi monitor/jendela game kamu (misal 1920x1200)
    monitor = {"top": 0, "left": 0, "width": 1920, "height": 1200}
    
    frame_count = 0
    csv_file = open('dataset/driving_log.csv', 'w', newline='')
    writer = csv.writer(csv_file)
    writer.writerow(["image_path", "W", "A", "S", "D"])

    try:
        while True:
            # 1. Tangkap Layar
            screen = np.array(sct.grab(monitor))
            screen = cv2.cvtColor(screen, cv2.COLOR_BGRA2BGR)
            
            # 2. Crop bagian penting (Main View & Minimap)
            # Main view: ambil bagian bawah layar (jalan)
            main_view = cv2.resize(screen[400:1200, 0:1920], (320, 160))
            
            # Minimap: crop pojok kanan atas berdasarkan gambarmu
            # Angka ini harus disesuaikan sedikit dengan letak minimap di layarmu
            # Contoh: jika minimap berada di pojok kanan atas, kita crop dari p1: x=1914 y=3 sampai p2: x=1607 y=309
            minimap = cv2.resize(screen[3:309, 1607:1914], (160, 160))
            # minimap = cv2.resize(screen[50:350, 1500:1900], (160, 160))
        
            # Gabungkan kedua gambar secara horizontal agar CNN bisa melihat keduanya
            combined_image = np.hstack((main_view, minimap))
            
            # 3. Tangkap Input Keyboard
            keys = get_key_state()
            
            # 4. Simpan Data (Hanya simpan jika mobil bergerak, hindari data diam)
            if keys[0] == 1 or keys[2] == 1: 
                img_name = f"dataset/images/frame_{frame_count}.jpg"
                cv2.imwrite(img_name, combined_image)
                writer.writerow([img_name] + keys)
                frame_count += 1
                
            time.sleep(0.05) # Rekam sekitar 20 FPS
            
            if keyboard.is_pressed('q'):
                print("Berhenti merekam data.")
                break
                
    finally:
        csv_file.close()
        print(f"Total frame terkumpul: {frame_count}")

if __name__ == "__main__":
    main()