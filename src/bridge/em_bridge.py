import numpy as np
import time
from abc import ABC, abstractmethod
from src.core.data_structures import EmulationState, CONSTS, VectorDimensionError

# --- Peningkatan: Menambahkan kelas pengecualian kustom untuk modul bridge ---
class BridgeError(Exception):
    """Pengecualian dasar untuk kegagalan komunikasi dengan matriks emulasi."""
    pass

class ConnectionError(BridgeError):
    """Dipicu ketika koneksi ke matriks emulasi gagal dibuat atau terputus."""
    pass

class StateExtractionError(BridgeError):
    """Dipicu ketika snapshot keadaan gagal diekstrak dari emulasi."""
    pass


class AbstractEmulationBridge(ABC):
    """
    Peningkatan: Mendefinisikan Abstract Base Class untuk memastikan semua bridge
    memiliki antarmuka yang konsisten. Ini mempromosikan arsitektur yang superior dan modular.
    """
    @abstractmethod
    def connect(self):
        pass

    @abstractmethod
    def disconnect(self):
        pass

    @abstractmethod
    def get_status(self) -> dict:
        pass

    @abstractmethod
    def get_state_snapshot(self) -> EmulationState:
        pass


class SimulatedMatrixBridge(AbstractEmulationBridge):
    """
    Peningkatan Superior:
    - Implementasi konkret dari Abstract Bridge.
    - Mensimulasikan koneksi ke matriks emulasi (misalnya, proses TensorFlow atau PyTorch).
    - Logika stateful (terhubung/terputus) dengan penanganan kesalahan.
    - Simulasi dinamika emulasi (keadaan berubah seiring waktu).
    """
    def __init__(self, emulation_id: str, endpoint: str):
        self.emulation_id = emulation_id
        self.endpoint = endpoint
        self._is_connected = False
        self._start_time = 0.0
        # --- Peningkatan: Vektor internal yang ber-evolusi untuk simulasi yang lebih baik ---
        self._internal_vector = np.random.randn(CONSTS.QUANTUM_STATE_DIMENSIONS).astype(np.float64)
        self._internal_vector /= np.linalg.norm(self._internal_vector)

    def connect(self):
        if self._is_connected:
            print(f"Bridge to '{self.emulation_id}' is already connected.")
            return

        print(f"Attempting to connect to emulation matrix at {self.endpoint}...")
        time.sleep(0.5) # Simulasi latensi jaringan
        self._is_connected = True
        self._start_time = time.time()
        print("Connection successful.")

    def disconnect(self):
        if not self._is_connected:
            print(f"Bridge to '{self.emulation_id}' is already disconnected.")
            return

        print("Disconnecting from emulation matrix...")
        time.sleep(0.2)
        self._is_connected = False
        print("Disconnection successful.")

    def get_status(self) -> dict:
        if not self._is_connected:
            raise ConnectionError("Not connected to the emulation matrix.")
        
        return {
            "emulation_id": self.emulation_id,
            "connected": self._is_connected,
            "uptime": time.time() - self._start_time,
            "endpoint": self.endpoint
        }

    def _simulate_evolution(self):
        """Peningkatan: Mensimulasikan perubahan keadaan emulasi dari waktu ke waktu."""
        # Menambahkan noise acak kecil untuk mensimulasikan pemikiran/proses
        noise = np.random.normal(0, 0.001, CONSTS.QUANTUM_STATE_DIMENSIONS)
        self._internal_vector += noise
        # Normalisasi ulang untuk menjaga agar tetap sebagai vektor unit
        self._internal_vector /= np.linalg.norm(self._internal_vector)

    def get_state_snapshot(self) -> EmulationState:
        if not self._is_connected:
            raise ConnectionError("Not connected to the emulation matrix.")
        
        print("Extracting state snapshot from emulation...")
        try:
            # --- Peningkatan: Mensimulasikan evolusi sebelum setiap ekstraksi ---
            self._simulate_evolution()
            snapshot_vector = self._internal_vector.copy()
            
            # Memastikan tidak ada masalah dimensi sebelum membuat objek
            if snapshot_vector.shape != (CONSTS.QUANTUM_STATE_DIMENSIONS,):
                raise VectorDimensionError("Extracted vector has incorrect dimensions.")

            return EmulationState(
                emulation_id=self.emulation_id,
                vector_snapshot=snapshot_vector
            )
        except Exception as e:
            raise StateExtractionError(f"Failed to extract state: {e}")