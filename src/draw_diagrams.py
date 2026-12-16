"""Generate clean 300-DPI research pipeline and system architecture diagrams."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw_flow_diagram(title: str, boxes: list[tuple[str, str]], out_path: Path, horizontal: bool = True):
    n = len(boxes)
    fig_w = 14.0 if horizontal else 8.5
    fig_h = 3.6 if horizontal else 8.0
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    if horizontal:
        ax.set_xlim(0, n * 2.3)
        ax.set_ylim(0, 2.5)
        for i, (heading, sub) in enumerate(boxes):
            x = i * 2.3 + 0.12
            y = 0.55
            w, h = 1.88, 1.35
            patch = FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.06,rounding_size=0.12",
                facecolor="#EEF4FA" if i % 2 == 0 else "#E3ECF7",
                edgecolor="#1B365D",
                linewidth=1.6,
            )
            ax.add_patch(patch)
            ax.text(x + w / 2, y + h * 0.70, heading, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1B365D")
            ax.text(x + w / 2, y + h * 0.32, sub, ha="center", va="center", fontsize=8.0, color="#222222")
            if i < n - 1:
                ax.annotate(
                    "", xy=(x + w + 0.38, y + h / 2), xytext=(x + w + 0.04, y + h / 2),
                    arrowprops=dict(arrowstyle="->", lw=2.0, color="#1B365D"),
                )
    ax.set_title(title, fontsize=12.5, fontweight="bold", color="#1B365D", pad=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    out_dir = Path("outputs/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    draw_flow_diagram(
        "Figure 1.1: End-to-End Research Methodology Pipeline for Vision-Based Traffic Congestion Detection",
        [
            ("1. Data Ingestion", "CCTV Video Streams\nUCSD Benchmark & City\nClear, Rain, Night (1,110 frames)"),
            ("2. Preprocessing", "Highway Road Polygon ROI\nTemporal Frame Pairs (t-1, t)\nNormalization & Augmentation"),
            ("3. Spatio-Temporal Eng.", "Spatial: ResNet-18 (128-d)\nMotion: Optical Flow (16-d)\nDensity & Edge Occupancy (8-d)"),
            ("4. Fusion & Training", "Feature Concatenation (152-d)\nCatBoost / GBDT Optimization\nCross-Entropy / Loss Tuning"),
            ("5. Benchmark & Tests", "Ablation: Spatial vs Motion vs Fusion\nConfusion Matrix & Metrics\nEnvironmental Robustness"),
            ("6. Web Decision System", "Streamlit Dashboard\nLive Video & Vector Flow\nAdaptive Traffic Light Control"),
        ],
        out_dir / "fig_1_1_research_pipeline.png",
    )

    draw_flow_diagram(
        "Figure 5.1: Real-Time Traffic Congestion Detection & Adaptive Traffic Light Architecture",
        [
            ("Camera Stream Layer", "RTSP / CCTV Video Feed\nFrame Buffer (15-25 FPS)\nPolygon Road ROI Cropping"),
            ("Dual Feature Engine", "Spatial: ResNet-18 Backbone\nTemporal: Farneback Optical Flow\nVelocity & Density Extraction"),
            ("Inference & Decision", "Spatio-Temporal Fusion Core\nMulti-Class Predictor\nLight / Medium / Heavy"),
            ("Interactive Web UI", "Streamlit Dashboard\nLive Visual Vector Flow\nCongestion Time Series & Alerts"),
            ("ITS Control Actuator", "Adaptive Green Light Adjuster\nDynamic Signal Cycle (20s-50s)\nOperational Event Logging"),
        ],
        out_dir / "fig_5_1_system_architecture.png",
    )
    print("Research diagrams generated successfully.")
