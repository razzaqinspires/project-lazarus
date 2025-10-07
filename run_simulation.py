# File Baru: run_simulation.py
import time
from src.ingest.q_signature import QuantumSignatureIngest
from src.bridge.em_bridge import SimulatedMatrixBridge
from src.fidelity.core_analyzer import FidelityAnalyzer
from src.viz.renderer import VisualizationEngine

def run_full_simulation():
    """
    Mengorkestrasi simulasi end-to-end dari Project Lazarus.
    1. Menginisialisasi semua modul sistem.
    2. Memproses file pemindaian untuk membuat Tanda Tangan Kuantum asli.
    3. Menghubungkan ke matriks emulasi yang disimulasikan.
    4. Menjalankan loop analisis untuk memantau fidelitas dari waktu ke waktu.
    5. Menghasilkan visualisasi tren fidelitas.
    6. Memutuskan koneksi dengan bersih.
    """
    print("=============================================")
    print("===      PROJECT LAZARUS: SIMULATION      ===")
    print("=============================================\n")

    # --- INSIALISASI MODUL ---
    ingest_engine = QuantumSignatureIngest(data_source_path='scans/')
    bridge = SimulatedMatrixBridge(emulation_id="EM-Prime-01", endpoint="sim://localhost:9000")
    analyzer = FidelityAnalyzer(fidelity_threshold=0.95) # Ambang batas fidelitas 95%
    renderer = VisualizationEngine(output_dir='renders')
    
    reports = []
    
    try:
        # --- FASE 1: INGEST & KONEKSI ---
        print("\n--- [PHASE 1: INGEST & CONNECTION] ---\n")
        
        # Memuat tanda tangan kuantum dari file pemindaian
        original_signature = ingest_engine.process_scan(
            scan_filename="scan_001.bin", 
            signature_id="AR-Signature-Alpha"
        )
        print("\nOriginal Quantum Signature successfully ingested.\n")
        
        # Menghubungkan ke matriks emulasi
        bridge.connect()
        print("\nBridge connected to Emulation Matrix.\n")

        # --- FASE 2: LOOP ANALISIS REAL-TIME ---
        print("\n--- [PHASE 2: REAL-TIME ANALYSIS LOOP] ---\n")
        simulation_steps = 10
        for i in range(simulation_steps):
            print(f"--- [Analysis Step {i+1}/{simulation_steps}] ---")
            
            # Mendapatkan snapshot keadaan emulasi terbaru
            current_emulation_state = bridge.get_state_snapshot()
            
            # Menganalisis fidelitas
            report = analyzer.analyze(original_signature, current_emulation_state)
            reports.append(report)
            
            print(f"Fidelity Score: {1 - report.dissonance_score:.4f} | Threshold Met: {report.is_within_threshold}")
            time.sleep(1) # Jeda untuk mensimulasikan waktu yang berlalu
            print("-" * 25)

        # --- FASE 3: VISUALISASI & DISCONNECT ---
        print("\n--- [PHASE 3: VISUALIZATION & DISCONNECTION] ---\n")

        # Membuat plot dari laporan yang terkumpul
        renderer.plot_fidelity_trend(reports, "fidelity_trend_simulation_01.html")
        
        # Memutuskan koneksi dengan aman
        bridge.disconnect()

    except Exception as e:
        print(f"\n[!!!] SIMULATION HALTED DUE TO A CRITICAL ERROR: {e}")
    finally:
        print("\n=============================================")
        print("===           SIMULATION COMPLETE           ===")
        print("=============================================\n")

if __name__ == "__main__":
    run_full_simulation()