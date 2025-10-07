import plotly.graph_objects as go
import numpy as np
import os
from typing import List
from src.core.data_structures import FidelityReport

# --- Peningkatan: Menambahkan kelas pengecualian kustom untuk modul visualisasi ---
class RenderError(Exception):
    """Pengecualian dasar untuk kegagalan selama proses rendering visualisasi."""
    pass


class VisualizationEngine:
    """
    Peningkatan Superior:
    - Menggunakan Plotly untuk visualisasi interaktif berkualitas tinggi.
    - Metode rendering yang berbeda untuk berbagai jenis analisis.
    - Menyimpan output sebagai file HTML yang dapat di-host atau dianalisis secara lokal.
    - Penanganan direktori output dan penamaan file yang logis.
    """
    def __init__(self, output_dir: str = 'renders'):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            print(f"Created output directory for visualizations: {self.output_dir}")

    def plot_fidelity_trend(self, reports: List[FidelityReport], filename: str):
        """
        Peningkatan: Merender tren skor fidelitas dari waktu ke waktu.
        """
        if not reports:
            raise RenderError("Cannot plot trend with an empty list of reports.")

        timestamps = [r.analysis_timestamp for r in reports]
        scores = [1 - r.dissonance_score for r in reports]
        thresholds = [self.fidelity_threshold for _ in reports] # Garis ambang batas

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=timestamps, y=scores, mode='lines+markers', name='Fidelity Score'
        ))
        fig.add_trace(go.Scatter(
            x=timestamps, y=thresholds, mode='lines', name='Fidelity Threshold', line={'dash': 'dash', 'color': 'red'}
        ))

        fig.update_layout(
            title=f"Fidelity Score Trend for Emulation '{reports[0].emulation_id}'",
            xaxis_title="Timestamp",
            yaxis_title="Fidelity Score",
            yaxis_range=[0, 1.1]
        )
        
        output_path = os.path.join(self.output_dir, filename)
        fig.write_html(output_path)
        print(f"Fidelity trend plot saved to: {output_path}")

    def plot_dissonance_components(self, report: FidelityReport, filename: str):
        """
        Peningkatan: Merender diagram radar untuk membandingkan komponen disonansi.
        """
        components = {
            'Cosine Dissonance': 1 - report.cosine_similarity,
            'Euclidean Dissonance': 1 - np.exp(-report.euclidean_distance),
            'KL Divergence Dissonance': 1 - np.exp(-report.kullback_leibler_divergence)
        }

        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(
            r=list(components.values()),
            theta=list(components.keys()),
            fill='toself',
            name='Dissonance Profile'
        ))

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            title=f"Dissonance Component Analysis for '{report.signature_id}'"
        )

        output_path = os.path.join(self.output_dir, filename)
        fig.write_html(output_path)
        print(f"Dissonance component plot saved to: {output_path}")