import numpy as np
import time
from scipy.spatial.distance import cosine
from scipy.stats import entropy
from src.core.data_structures import (
    QuantumSignature, EmulationState, FidelityReport, IntegrityError, ChecksumMismatchError
)

# --- Peningkatan: Menambahkan kelas pengecualian kustom untuk modul analisis ---
class AnalysisError(Exception):
    """Pengecualian dasar untuk kegagalan selama proses analisis fidelitas."""
    pass

class IncompatibleStatesError(AnalysisError):
    """Dipicu ketika Signature dan State tidak kompatibel untuk perbandingan."""
    pass


class FidelityAnalyzer:
    """
    Peningkatan Superior:
    - Analisis multi-metrik: Cosine Similarity, Euclidean Distance, dan KL Divergence.
    - Skor disonansi gabungan yang dapat dikonfigurasi.
    - Validasi integritas QuantumSignature sebelum analisis.
    - Ambang batas yang dapat disesuaikan untuk menentukan keberhasilan/kegagalan fidelitas.
    """
    def __init__(self, dissonance_weights: dict = None, fidelity_threshold: float = 0.99):
        if dissonance_weights is None:
            # --- Peningkatan: Bobot yang dapat dikonfigurasi untuk setiap metrik ---
            self.weights = {'cosine': 0.5, 'euclidean': 0.3, 'kl_div': 0.2}
        else:
            self.weights = dissonance_weights
        
        self.fidelity_threshold = fidelity_threshold
        print(f"Fidelity Analyzer initialized. Threshold: {self.fidelity_threshold}, Weights: {self.weights}")

    def _validate_signature(self, signature: QuantumSignature):
        """Peningkatan: Memverifikasi checksum tanda tangan sebelum digunakan."""
        try:
            signature_rehasher = np.frombuffer(signature.state_vector.tobytes(), dtype=signature.state_vector.dtype)
            current_checksum = hashlib.sha256(signature_rehasher).hexdigest()
            if current_checksum != signature.checksum:
                raise ChecksumMismatchError("QuantumSignature data is corrupted; checksum does not match.")
        except Exception as e:
            raise IntegrityError(f"Integrity check failed for signature '{signature.signature_id}': {e}")

    def analyze(self, signature: QuantumSignature, state: EmulationState) -> FidelityReport:
        """
        Peningkatan: Menjalankan pipeline analisis fidelitas penuh.
        """
        print(f"Starting fidelity analysis between Signature '{signature.signature_id}' and Emulation '{state.emulation_id}'...")
        
        # Langkah 1: Validasi Integritas
        self._validate_signature(signature)
        print("-> Signature integrity validated.")
        
        source_vector = signature.state_vector
        emulated_vector = state.latest_state[1]

        # Langkah 2: Perhitungan Metrik Individual
        # Cosine Similarity: 1.0 untuk identik, -1.0 untuk berlawanan. Kita ubah jadi 0-1.
        cos_sim = 1 - cosine(source_vector, emulated_vector)
        print(f"-> Cosine Similarity: {cos_sim:.6f}")

        # Euclidean Distance: Jarak L2. Lebih kecil lebih baik.
        euc_dist = np.linalg.norm(source_vector - emulated_vector)
        print(f"-> Euclidean Distance: {euc_dist:.6f}")

        # Kullback-Leibler Divergence: Mengukur seberapa jauh satu distribusi probabilitas dari yang lain.
        # Memerlukan nilai positif, jadi kita geser dan normalisasi ulang (simplifikasi).
        source_prob = (source_vector - np.min(source_vector)) + 1e-9
        source_prob /= np.sum(source_prob)
        emulated_prob = (emulated_vector - np.min(emulated_vector)) + 1e-9
        emulated_prob /= np.sum(emulated_prob)
        kl_div = entropy(source_prob, emulated_prob)
        print(f"-> KL Divergence: {kl_div:.6f}")

        # Langkah 3: Perhitungan Skor Disonansi Gabungan
        # Mengubah metrik menjadi skala 0-1 di mana 0 adalah yang terbaik.
        cosine_dissonance = 1 - cos_sim
        euclidean_dissonance = 1 - np.exp(-euc_dist) # Normalisasi eksponensial
        kl_dissonance = 1 - np.exp(-kl_div)
        
        dissonance_score = (
            self.weights['cosine'] * cosine_dissonance +
            self.weights['euclidean'] * euclidean_dissonance +
            self.weights['kl_div'] * kl_dissonance
        )
        fidelity_score = 1 - dissonance_score
        print(f"-> Final Fidelity Score: {fidelity_score:.6f}")

        # Langkah 4: Membuat Laporan
        report = FidelityReport(
            signature_id=signature.signature_id,
            emulation_id=state.emulation_id,
            analysis_timestamp=time.time(),
            cosine_similarity=float(cos_sim),
            euclidean_distance=float(euc_dist),
            kullback_leibler_divergence=float(kl_div),
            dissonance_score=float(dissonance_score),
            is_within_threshold=(fidelity_score >= self.fidelity_threshold)
        )
        print(f"-> Analysis complete. Fidelity threshold met: {report.is_within_threshold}")
        return report