"""Streamlit Multi-Tab Dashboard for Real-Time Driver Drowsiness Detection.

Designed for CBSE Class 12 Artificial Intelligence (Subject Code 843) Practical Exam.
Supports both local execution and Streamlit Community Cloud via WebRTC.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
import threading
import time

PROJECT_ROOT = Path(__file__).resolve().parent
_mpl_dir = PROJECT_ROOT / ".cache" / "matplotlib"
_mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))

import av
import cv2
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

from alarm import DEFAULT_ALARM_PATH, OfflineAlarmPlayer
from detector import FaceMeshDrowsinessDetector
from evaluation import (
    SKLEARN_AVAILABLE,
    SKLEARN_LOAD_ERROR,
    evaluate_classifier,
    export_evaluation_plots,
    figure_to_png_bytes,
    plot_confusion_matrix_figure,
    plot_roc_curve_figure,
)

st.set_page_config(
    page_title="Driver Drowsiness Detection | CBSE AI 843",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.status-banner {
    padding: 1rem 1.25rem;
    border-radius: 0.75rem;
    text-align: center;
    font-weight: 700;
    font-size: 1.25rem;
    letter-spacing: 0.03em;
    margin-bottom: 1rem;
    color: #ffffff;
}
.status-safe {
    background: linear-gradient(135deg, #16a34a, #15803d);
    border: 2px solid #22c55e;
}
.status-drowsy {
    background: linear-gradient(135deg, #dc2626, #991b1b);
    border: 2px solid #f87171;
}
.status-standby {
    background: linear-gradient(135deg, #334155, #1e293b);
    border: 2px solid #64748b;
}
.offline-pill {
    display: inline-block;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
    background-color: #dcfce7;
    color: #166534;
    font-weight: 600;
    font-size: 0.8rem;
    border: 1px solid #86efac;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def play_browser_alarm(wav_path: Path) -> None:
    """Trigger non-blocking HTML5 audio playback in the user's browser."""
    if not wav_path.exists():
        return
    b64 = base64.b64encode(wav_path.read_bytes()).decode("utf-8")
    st.markdown(
        f'<audio autoplay><source src="data:audio/wav;base64,{b64}" type="audio/wav"></audio>',
        unsafe_allow_html=True,
    )


class DrowsinessVideoProcessor(VideoProcessorBase):
    """WebRTC frame processor wrapping FaceMeshDrowsinessDetector."""

    def __init__(self) -> None:
        self.detector = FaceMeshDrowsinessDetector()
        self.lock = threading.Lock()
        self.ear_threshold = 0.23
        self.time_threshold_sec = 2.0
        self.mar_threshold = 0.60
        self.latest_metrics = {
            "ear": 0.0,
            "mar": 0.0,
            "blink_count": 0,
            "yawn_count": 0,
            "drowsy_sec": 0.0,
            "consecutive_frames": 0,
            "is_drowsy": False,
            "face_detected": False,
            "ear_history": [],
        }

    def update_thresholds(self, ear: float, time_sec: float, mar: float) -> None:
        with self.lock:
            self.ear_threshold = ear
            self.time_threshold_sec = time_sec
            self.mar_threshold = mar

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img_bgr = frame.to_ndarray(format="bgr24")
        img_bgr = cv2.flip(img_bgr, 1)

        with self.lock:
            ear_t = self.ear_threshold
            time_t = self.time_threshold_sec
            mar_t = self.mar_threshold

        result = self.detector.process_frame(
            frame_bgr=img_bgr,
            ear_threshold=ear_t,
            time_threshold_sec=time_t,
            mar_threshold=mar_t,
        )

        with self.lock:
            self.latest_metrics = {
                "ear": result.ear,
                "mar": result.mar,
                "blink_count": result.blink_count,
                "yawn_count": result.yawn_count,
                "drowsy_sec": result.drowsy_duration_sec,
                "consecutive_frames": result.consecutive_drowsy_frames,
                "is_drowsy": result.is_drowsy,
                "face_detected": result.face_detected,
                "ear_history": list(result.ear_history),
            }

        out_bgr = cv2.cvtColor(result.annotated_frame_rgb, cv2.COLOR_RGB2BGR)
        return av.VideoFrame.from_ndarray(out_bgr, format="bgr24")


def render_status_banner(container, status: str, detail: str = "") -> None:
    if status == "drowsy":
        html = f'<div class="status-banner status-drowsy">DROWSINESS DETECTED!<div style="font-size:0.85rem;font-weight:500;margin-top:4px;">{detail}</div></div>'
    elif status == "safe":
        html = f'<div class="status-banner status-safe">ALERT - SAFE<div style="font-size:0.85rem;font-weight:500;margin-top:4px;">{detail}</div></div>'
    else:
        html = f'<div class="status-banner status-standby">STANDBY - CAMERA OFF<div style="font-size:0.85rem;font-weight:500;margin-top:4px;">{detail}</div></div>'
    container.markdown(html, unsafe_allow_html=True)


def render_ear_chart(container, history: list[float], ear_threshold: float) -> None:
    if not history:
        container.info("Click START on the webcam widget to stream live EAR readings (last 100 frames).")
        return

    chart_df = pd.DataFrame(
        {
            "EAR": history,
            "EAR Threshold": [ear_threshold] * len(history),
        }
    )
    container.line_chart(chart_df, height=230, use_container_width=True)


def main() -> None:
    alarm_player = OfflineAlarmPlayer(DEFAULT_ALARM_PATH)

    with st.sidebar:
        st.markdown('<span class="offline-pill">CLOUD & OFFLINE READY</span>', unsafe_allow_html=True)
        st.title("Detection Settings")
        st.caption("CBSE Class 12 AI (Code 843) Practical Project")

        ear_threshold = st.slider(
            "EAR Threshold (Eye Closure)",
            min_value=0.15,
            max_value=0.35,
            value=0.23,
            step=0.01,
        )
        time_threshold_sec = st.slider(
            "Drowsiness Time Threshold (seconds)",
            min_value=0.5,
            max_value=5.0,
            value=2.0,
            step=0.5,
        )
        mar_threshold = st.slider(
            "MAR Yawn Threshold",
            min_value=0.40,
            max_value=0.85,
            value=0.60,
            step=0.02,
        )

        st.divider()
        enable_alarm = st.checkbox("Enable Audio Alarm", value=True)
        if st.button("Test WAV Alarm", use_container_width=True):
            play_browser_alarm(DEFAULT_ALARM_PATH)
            if DEFAULT_ALARM_PATH.exists():
                st.audio(str(DEFAULT_ALARM_PATH), format="audio/wav")

    st.title("Real-Time Driver Drowsiness Detection System")
    st.caption(
        "Computer Vision Dashboard using MediaPipe Face Mesh, OpenCV, Scikit-Learn & Streamlit"
    )

    tab_live, tab_eval, tab_viva = st.tabs(
        [
            "1. Live Drowsiness Monitor",
            "2. Model Evaluation & Metrics",
            "3. AI Project Cycle & Viva Notes",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: LIVE DROWSINESS MONITOR (WebRTC for Cloud & Local Browsers)
    # ------------------------------------------------------------------
    with tab_live:
        st.info(
            f"Active Thresholds — **EAR < {ear_threshold:.2f}** | "
            f"**Duration >= {time_threshold_sec:.1f}s** | **MAR > {mar_threshold:.2f}**"
        )

        left_col, right_col = st.columns([1.45, 1.0])
        with left_col:
            ctx = webrtc_streamer(
                key="drowsiness-detector",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=DrowsinessVideoProcessor,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
                rtc_configuration={
                    "iceServers": [
                        {"urls": ["stun:stun.l.google.com:19302"]},
                        {"urls": ["stun:stun1.l.google.com:19302"]},
                        {
                            "urls": [
                                "turn:openrelay.metered.ca:80",
                                "turn:openrelay.metered.ca:443",
                                "turn:openrelay.metered.ca:443?transport=tcp",
                            ],
                            "username": "openrelayproject",
                            "credential": "openrelayproject",
                        },
                    ]
                },
               
            )

        with right_col:
            banner_slot = st.empty()
            metrics_slot = st.empty()
            alarm_slot = st.empty()

        st.subheader("Live EAR Trend (Last 100 Frames)")
        chart_slot = st.empty()

        if ctx.video_processor:
            ctx.video_processor.update_thresholds(
                ear_threshold, time_threshold_sec, mar_threshold
            )
            while ctx.state.playing:
                with ctx.video_processor.lock:
                    m = dict(ctx.video_processor.latest_metrics)

                if not m["face_detected"]:
                    render_status_banner(
                        banner_slot,
                        "standby",
                        "Position your face clearly in front of the camera.",
                    )
                elif m["is_drowsy"]:
                    render_status_banner(
                        banner_slot,
                        "drowsy",
                        f"Sustained closure/yawn: {m['drowsy_sec']:.1f}s ({m['consecutive_frames']} frames)",
                    )
                    if enable_alarm:
                        with alarm_slot:
                            play_browser_alarm(DEFAULT_ALARM_PATH)
                else:
                    render_status_banner(
                        banner_slot,
                        "safe",
                        "Driver is attentive and alert.",
                    )
                    alarm_slot.empty()

                with metrics_slot.container():
                    c1, c2 = st.columns(2)
                    c1.metric("Current EAR", f"{m['ear']:.3f}", delta=f"Thresh {ear_threshold:.2f}")
                    c2.metric("Current MAR", f"{m['mar']:.3f}", delta=f"Thresh {mar_threshold:.2f}")
                    c3, c4 = st.columns(2)
                    c3.metric("Blink Counter", f"{m['blink_count']}")
                    c4.metric("Yawn Counter", f"{m['yawn_count']}")
                    st.caption(
                        f"Drowsy Timer: **{m['drowsy_sec']:.2f}s / {time_threshold_sec:.1f}s** | "
                        f"Consecutive Drowsy Frames: **{m['consecutive_frames']}**"
                    )

                render_ear_chart(chart_slot, m["ear_history"], ear_threshold)
                time.sleep(0.15)
        else:
            render_status_banner(
                banner_slot,
                "standby",
                "Click START on the video feed to monitor driver alertness.",
            )
            with metrics_slot.container():
                c1, c2 = st.columns(2)
                c1.metric("Current EAR", "0.000")
                c2.metric("Current MAR", "0.000")
                c3, c4 = st.columns(2)
                c3.metric("Blink Counter", "0")
                c4.metric("Yawn Counter", "0")
            render_ear_chart(chart_slot, [], ear_threshold)

    # ------------------------------------------------------------------
    # TAB 2: MODEL EVALUATION & METRICS
    # ------------------------------------------------------------------
    with tab_eval:
        st.subheader("Offline Benchmark Evaluation (Open vs. Closed Eyes)")
        use_combined = st.checkbox(
            "Include MAR Yawn Rule in Evaluation",
            value=False,
        )

        eval_results = evaluate_classifier(
            ear_threshold=ear_threshold,
            mar_threshold=mar_threshold,
            use_combined_mar=use_combined,
        )

        if not SKLEARN_AVAILABLE:
            st.warning(
                f"scikit-learn fallback active ({SKLEARN_LOAD_ERROR}). Showing exact NumPy metrics."
            )
        else:
            st.success(
                f"Evaluated {len(eval_results.dataset)} benchmark feature vectors using `scikit-learn`."
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{eval_results.accuracy * 100:.2f}%")
        m2.metric("Precision", f"{eval_results.precision * 100:.2f}%")
        m3.metric("Recall (Sensitivity)", f"{eval_results.recall * 100:.2f}%")
        m4.metric("F1-Score", f"{eval_results.f1_score * 100:.2f}%")

        st.caption(
            f"**Confusion Matrix Breakdown** — "
            f"TP: **{eval_results.tp}** | TN: **{eval_results.tn}** | "
            f"FP: **{eval_results.fp}** | FN: **{eval_results.fn}** | "
            f"ROC-AUC: **{eval_results.roc_auc:.4f}**"
        )

        cm_fig = plot_confusion_matrix_figure(eval_results)
        roc_fig = plot_roc_curve_figure(eval_results)

        plot_col1, plot_col2 = st.columns(2)
        with plot_col1:
            st.pyplot(cm_fig, use_container_width=True)
        with plot_col2:
            st.pyplot(roc_fig, use_container_width=True)

        cm_png = figure_to_png_bytes(cm_fig, dpi=300)
        roc_png = figure_to_png_bytes(roc_fig, dpi=300)
        plt.close(cm_fig)
        plt.close(roc_fig)

        st.divider()
        st.subheader("Export High-Resolution Plots for CBSE Project File")
        exp_c1, exp_c2, exp_c3 = st.columns(3)
        with exp_c1:
            if st.button("Export Plots (300 DPI PNG) to Project Folder", type="primary", use_container_width=True):
                paths = export_evaluation_plots(eval_results, dpi=300)
                st.success(
                    f"Saved to `{paths['confusion_matrix'].name}` and `{paths['roc_curve'].name}` inside `exports/`."
                )
        with exp_c2:
            st.download_button(
                label="Download Confusion Matrix PNG",
                data=cm_png,
                file_name="confusion_matrix_300dpi.png",
                mime="image/png",
                use_container_width=True,
            )
        with exp_c3:
            st.download_button(
                label="Download ROC Curve PNG",
                data=roc_png,
                file_name="roc_curve_300dpi.png",
                mime="image/png",
                use_container_width=True,
            )

        with st.expander("Preview Local Benchmark Dataset (`data/eye_state_benchmark.csv`)"):
            st.dataframe(eval_results.dataset.head(20), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: AI PROJECT CYCLE & VIVA NOTES
    # ------------------------------------------------------------------
    with tab_viva:
        st.subheader("CBSE Class 12 AI (Code 843) — 5 Stages of the AI Project Cycle")
        st.markdown(
            """
| Stage | Application in Driver Drowsiness Detection |
| :--- | :--- |
| **1. Problem Scoping** | **UN SDG 3 (Good Health & Well-being — Target 3.6: Road Safety).** Fatigue causes thousands of preventable highway accidents. We scope an offline real-time vision alert system using the **4Ws Problem Canvas** below. |
| **2. Data Acquisition** | Live webcam video stream (OpenCV) + 468/478 facial landmarks extracted locally by MediaPipe Face Mesh, alongside a local 1,000-sample benchmark dataset (`data/eye_state_benchmark.csv`). |
| **3. Data Exploration** | Computing geometric ratios (**EAR** and **MAR**) to distinguish open/alert eye states (`EAR ~ 0.30`) from closed/drowsy eye states (`EAR < 0.23`) and yawning (`MAR > 0.60`). |
| **4. Modelling** | Real-time Computer Vision landmark pipeline + temporal threshold classifier (`DrowsinessTracker`) that triggers a `.wav` alarm only after sustained drowsiness (default `2.0s`) to avoid false alarms on normal blinks. |
| **5. Evaluation** | Validated on labeled Open vs. Closed eye feature vectors using **Confusion Matrix** (TP, FP, TN, FN), **Accuracy**, **Precision**, **Recall**, **F1-Score**, and **ROC-AUC Curve**. |
            """
        )

        st.subheader("4Ws Problem Canvas")
        w1, w2 = st.columns(2)
        with w1:
            st.info("**WHO?** Commercial & private vehicle drivers operating on long-distance or night routes.")
            st.info("**WHAT?** Microsleep (sustained eye closure) and yawning often go unnoticed until a crash occurs.")
        with w2:
            st.info("**WHERE?** Inside vehicle cabins with zero guaranteed cellular/internet connectivity.")
            st.info("**WHY?** Providing an immediate audio-visual alert saves lives and supports **UN SDG 3**.")

        st.subheader("Mathematical Formulas (EAR & MAR)")
        f1, f2 = st.columns(2)
        with f1:
            st.markdown("**Eye Aspect Ratio (EAR — Soukupová & Čech, 2016):**")
            st.latex(
                r"\text{EAR} = \frac{\|p_2 - p_6\| + \|p_3 - p_5\|}{2 \, \|p_1 - p_4\|}"
            )
            st.caption(
                "Left eye MediaPipe indices: `[33, 160, 158, 133, 153, 144]` | "
                "Right eye indices: `[362, 385, 387, 263, 373, 380]`. "
                "Averaged as `(EAR_left + EAR_right) / 2`."
            )
        with f2:
            st.markdown("**Mouth Aspect Ratio (MAR):**")
            st.latex(
                r"\text{MAR} = \frac{\|p_{81} - p_{178}\| + \|p_{13} - p_{14}\| + \|p_{311} - p_{402}\|}{3 \, \|p_{78} - p_{308}\|}"
            )
            st.caption(
                "Uses inner-lip vertical opening across 3 pairs divided by inner-mouth corner width `[78, 308]`. "
                "Spikes above `0.60` during yawning."
            )

        with st.expander("Quick Viva Voce Questions & Model Answers"):
            st.markdown(
                """
1. **Why use EAR instead of raw pixel intensity for eye closure?**  
   EAR is scale-invariant and lighting-resilient because it normalizes vertical eyelid distance by horizontal eye width.
2. **Why wait for 2.0 seconds of low EAR instead of alarming on 1 frame?**  
   A normal human blink lasts `100–300 ms`; requiring sustained closure prevents false positives on regular blinks.
3. **Why is Recall especially critical in drowsiness detection?**  
   A **False Negative** (missing an actual drowsy driver) is life-threatening, whereas a **False Positive** is only a minor beep.
4. **How is this project 100% offline?**  
   MediaPipe runs inference locally on the CPU using bundled/local weights, Scikit-Learn evaluates locally, and the `.wav` alarm is synthesized using Python's built-in `wave` and `math` modules.
                """
            )


if __name__ == "__main__":
    main()
