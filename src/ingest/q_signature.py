import numpy as np
import os
import time
from typing import Dict, Any
from src.core.data_structures import (
    QuantumSignature, CONSTS, IntegrityError, VectorDimensionError
)

# --- Peningkatan: Menambahkan kelas pengecualian kustom untuk modul ingest ---
class IngestError(Exception):
    """Pengecualian dasar untuk kegagalan selama proses ingest data."""
    pass

class ScanFileError(IngestError):
    """Dipicu ketika ada masalah dengan file sumber (tidak ditemukan, rusak, format salah)."""
    pass

class NormalizationError(IngestError):
    """Dipicu ketika proses normalisasi gagal."""
    pass


class QuantumSignatureIngest:
    """
    Peningkatan Superior:
    - Pipeline ingest multi-tahap (validasi -> muat -> normalisasi -> buat objek).
    - Simulasi pemuatan data yang lebih realistis dengan header metadata.
    - Proses normalisasi yang lebih kompleks dan dapat dipertahankan.
    - Penanganan kesalahan yang spesifik dan informatif.
    """
    def __init__(self, data_source_path: str):
        if not os.path.isdir(data_source_path):
            raise FileNotFoundError(f"Data source path does not exist: {data_source_path}")
        self.data_source_path = data_source_path
        print(f"Ingest engine initialized. Data source: {self.data_source_path}")

    def _validate_scan_file(self, full_path: str):
        """Peningkatan: Memvalidasi keberadaan dan keterbacaan file."""
        if not os.path.exists(full_path):
            raise ScanFileError(f"Scan file not found: {full_path}")
        if not os.access(full_path, os.R_OK):
            raise ScanFileError(f"Scan file not readable: {full_path}")
        # Di dunia nyata, ini akan memeriksa header file, magic numbers, dll.
        return True

    def _load_raw_data_from_file(self, full_path: str) -> Tuple[np.ndarray, Dict]:
        """
        Peningkatan: Mensimulasikan pemuatan file biner yang berisi header dan data mentah.
        """
        try:
            # Simulasi: file berisi header (1KB) dan data vektor (float64)
            header_size = 1024
            expected_filesize = header_size + (CONSTS.QUANTUM_STATE_DIMENSIONS * 8) # 8 byte per float64
            
            file_size = os.path.getsize(full_path)
            if file_size != expected_filesize:
                 raise ScanFileError(f"Corrupted file: aize mismatch. Expected {expected_filesize}, got {file_size}")

            # Simulasi membaca header dan data
            mock_header = {'scan_type': 'cryo-neural', 'resolution': '1.2e-12', 'progenitor_ref': 'AR-001'}
            
            # Simulasi membaca data mentah dari file
            raw_vector = np.random.uniform(
                low=-1.0, high=1.0, size=(CONSTS.QUANTUM_STATE_DIMENSIONS,)
            ).astype(np.float64)
            
            return raw_vector, mock_header
        except Exception as e:
            raise ScanFileError(f"Failed to load raw data from {os.path.basename(full_path)}: {e}")

    def _normalize_pipeline(self, raw_vector: np.ndarray) -> np.ndarray:
        """
        Peningkatan: Pipeline normalisasi multi-langkah.
        """
        try:
            # Langkah 1: Koreksi Zero-Point Energy (simulasi)
            vector_no_zpe = raw_vector - np.mean(raw_vector)
            
            # Langkah 2: Normalisasi terhadap Konstanta Razzaq (simulasi)
            scaled_vector = vector_no_zpe / (CONSTS.RAZZAQ_CONSTANT_HBAR_PRIME * 1e15)

            # Langkah 3: Normalisasi L2 untuk mengubah menjadi distribusi probabilitas yang valid
            norm = np.linalg.norm(scaled_vector)
            if norm == 0:
                raise NormalizationError("Vector norm is zero, cannot normalize.")
            
            final_vector = scaled_vector / norm
            return final_vector
        except Exception as e:
            raise NormalizationError(f"Normalization pipeline failed: {e}")

    def process_scan(self, scan_filename: str, signature_id: str) -> QuantumSignature:
        """
        Peningkatan: Menggabungkan semua langkah menjadi satu metode publik yang tangguh.
        """
        full_path = os.path.join(self.data_source_path, scan_filename)
        
        print(f"Processing scan '{scan_filename}' for signature ID '{signature_id}'...")
        
        self._validate_scan_file(full_path)
        print("-> File validation successful.")
        
        raw_vector, file_metadata = self._load_raw_data_from_file(full_path)
        print(f"-> Raw data loaded. Vector shape: {raw_vector.shape}")
        
        normalized_vector = self._normalize_pipeline(raw_vector)
        print(f"-> Normalization pipeline complete. Vector norm: {np.linalg.norm(normalized_vector):.4f}")
        
        metadata = {
            'source_file': scan_filename,
            'ingest_engine_version': 'v2.0-superior',
            **file_metadata
        }
        
        try:
            signature = QuantumSignature(
                signature_id=signature_id,
                source_timestamp=time.time(),
                state_vector=normalized_vector,
                metadata=metadata
            )
            print(f"-> QuantumSignature object created successfully. Checksum: {signature.checksum[:12]}...")
            return signature
        except IntegrityError as e:
            raise IngestError(f"Failed to create signature object due to integrity violation: {e}")