import os
import numpy as np

def prepare_simulation_environment():
    """
    Menyiapkan direktori dan file data yang diperlukan untuk menjalankan simulasi utama.
    Fungsi ini memastikan lingkungan kerja yang bersih dan konsisten.
    """
    print("--- [Setup Simulation Environment] ---")
    
    # --- Definisi Variabel Konfigurasi ---
    scans_directory = 'scans'
    scan_filename = 'scan_001.bin'
    quantum_state_dimensions = 4096
    header_size = 1024
    
    # --- Membuat Direktori yang Diperlukan ---
    print(f"Memastikan direktori '{scans_directory}' ada...")
    os.makedirs(scans_directory, exist_ok=True)
    
    # --- Membuat File Pemindaian Biner Dummy ---
    file_path = os.path.join(scans_directory, scan_filename)
    print(f"Membuat file pemindaian simulasi di: {file_path}")
    
    try:
        with open(file_path, 'wb') as f:
            # Tulis header dummy (1KB)
            f.write(bytearray(header_size))
            
            # Tulis data vektor dummy (4096 * 8 byte untuk float64)
            dummy_vector_data = np.random.rand(quantum_state_dimensions).astype(np.float64)
            f.write(dummy_vector_data.tobytes())
            
        file_size = os.path.getsize(file_path)
        print(f"File '{scan_filename}' berhasil dibuat. Ukuran: {file_size} bytes.")
        print("--- [Setup Complete] ---\n")
        
    except IOError as e:
        print(f"[!!!] Gagal membuat file pemindaian: {e}")
        print("--- [Setup Failed] ---\n")

if __name__ == "__main__":
    prepare_simulation_environment()