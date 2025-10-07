import numpy as np
import hashlib
import json
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass, field, asdict

# --- Peningkatan: Menambahkan kelas pengecualian kustom untuk validasi data yang ketat ---
class IntegrityError(Exception):
    """Pengecualian dasar untuk pelanggaran integritas data dalam struktur inti."""
    pass

class VectorDimensionError(IntegrityError):
    """Dipicu ketika dimensi vektor tidak sesuai dengan konstanta sistem."""
    pass

class ChecksumMismatchError(IntegrityError):
    """Dipicu ketika checksum data yang dihitung tidak cocok dengan checksum yang tersimpan."""
    pass


# --- Peningkatan: Mengupgrade konstanta menjadi konfigurasi yang lebih terstruktur ---
@dataclass(frozen=True)
class SystemConstants:
    """Konfigurasi konstanta fundamental sistem yang tidak dapat diubah."""
    QUANTUM_STATE_DIMENSIONS: int = 4096
    RAZZAQ_CONSTANT_HBAR_PRIME: float = 1.054571817e-34
    SIGNATURE_ALGORITHM: str = 'sha256'
    EMULATION_HISTORY_BUFFER_SIZE: int = 100

CONSTS = SystemConstants()


@dataclass(frozen=True)
class QuantumSignature:
    """
    Peningkatan Superior:
    - Menggunakan dataclass yang di-freeze untuk immutability sejati.
    - Checksum SHA-256 otomatis untuk validasi integritas data vektor.
    - Validasi dimensi yang ketat saat inisialisasi.
    - Metode serialisasi/deserialisasi bawaan ke format JSON yang divalidasi.
    """
    signature_id: str
    source_timestamp: float
    state_vector: np.ndarray = field(repr=False)
    metadata: Dict[str, Any]
    checksum: str = field(init=False)

    def __post_init__(self):
        # --- Peningkatan: Validasi dan pembuatan checksum setelah objek dibuat ---
        if self.state_vector.shape != (CONSTS.QUANTUM_STATE_DIMENSIONS,):
            raise VectorDimensionError(f"State vector shape {self.state_vector.shape} is invalid.")
        
        # --- Peningkatan: Penggunaan hashlib untuk checksum integritas ---
        hasher = hashlib.new(CONSTS.SIGNATURE_ALGORITHM)
        hasher.update(self.state_vector.tobytes())
        # Menggunakan object.__setattr__ karena dataclass di-freeze
        object.__setattr__(self, 'checksum', hasher.hexdigest())

    def to_json(self) -> str:
        """Serialisasi objek ke string JSON dengan konversi NumPy array."""
        data = asdict(self)
        data['state_vector'] = self.state_vector.tolist() # Konversi ndarray ke list
        return json.dumps(data, indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> 'QuantumSignature':
        """Deserialisasi objek dari string JSON dan memvalidasi checksum."""
        data = json.loads(json_str)
        state_vector = np.array(data.pop('state_vector'), dtype=np.float64)
        data['state_vector'] = state_vector
        
        instance = cls(**data)
        
        # --- Peningkatan: Validasi checksum saat memuat ---
        if instance.checksum != data['checksum']:
             raise ChecksumMismatchError("Checksum mismatch during deserialization.")
        
        return instance


@dataclass
class FidelityReport:
    """
    Struktur Data Baru: Menyimpan hasil analisis fidelitas yang komprehensif.
    """
    signature_id: str
    emulation_id: str
    analysis_timestamp: float
    cosine_similarity: float
    euclidean_distance: float
    kullback_leibler_divergence: float
    dissonance_score: float # Metrik gabungan yang dihitung
    is_within_threshold: bool


class EmulationState:
    """
    Peningkatan Superior:
    - Menambahkan buffer riwayat untuk melacak N keadaan terakhir.
    - Metrik yang diperluas: synaptic_flux dan coherence_decay.
    - Validasi tipe dan dimensi yang lebih kuat.
    - Metode untuk menghitung delta keadaan internal.
    """
    def __init__(self, emulation_id: str, vector_snapshot: np.ndarray):
        if not isinstance(vector_snapshot, np.ndarray) or vector_snapshot.shape != (CONSTS.QUANTUM_STATE_DIMENSIONS,):
            raise VectorDimensionError(f"Initial vector snapshot shape {vector_snapshot.shape} is invalid.")

        self.emulation_id: str = emulation_id
        self._history: List[Tuple[float, np.ndarray]] = [] # Buffer untuk (timestamp, vector)
        self.update_state(vector_snapshot)

    def update_state(self, new_snapshot: np.ndarray):
        """Memperbarui keadaan saat ini dan mengelola buffer riwayat."""
        import time
        
        if new_snapshot.shape != (CONSTS.QUANTUM_STATE_DIMENSIONS,):
            raise VectorDimensionError(f"New snapshot shape {new_snapshot.shape} is invalid.")
        
        current_time = time.time()
        self._history.append((current_time, new_snapshot))
        
        # --- Peningkatan: Menjaga ukuran buffer riwayat ---
        if len(self._history) > CONSTS.EMULATION_HISTORY_BUFFER_SIZE:
            self._history.pop(0)

    @property
    def latest_state(self) -> Tuple[float, np.ndarray]:
        """Mengembalikan keadaan paling baru (timestamp, vector)."""
        return self._history[-1]

    def calculate_synaptic_flux(self) -> float:
        """
        Peningkatan: Menghitung perubahan (flux) antara dua keadaan terakhir.
        Metrik untuk volatilitas emulasi.
        """
        if len(self._history) < 2:
            return 0.0
        
        prev_vector = self._history[-2][1]
        latest_vector = self._history[-1][1]
        
        # Menggunakan L1 norm untuk mengukur total perubahan
        flux = np.linalg.norm(latest_vector - prev_vector, ord=1)
        return float(flux)

    def __repr__(self) -> str:
        ts, _ = self.latest_state
        return f"<EmulationState id='{self.emulation_id}' history_size='{len(self._history)}' last_update='{ts}'>"