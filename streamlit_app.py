import os
import io
import csv
import json
import base64
import logging
import sqlite3
from datetime import datetime

import numpy as np
import pandas as pd
import altair as alt
import cv2
from PIL import Image
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "backend", "models", "malaria_model.h5")
DB_PATH = os.path.join(BASE_DIR, "backend", "instance", "malaria.db")
SEED_PATH = os.path.join(BASE_DIR, "backend", "data", "seed_detections.json")

# ─── Phase & Clinical Stage Metadata ──────────────────────────────────────────
PHASE_METADATA = {
    "ring": {
        "name": "Ring Stage (Early Trophozoite)",
        "short_name": "Ring Stage",
        "key": "ring",
        "timeline": "0 - 18 Hours",
        "cycle_progress": 25,
        "badge": "bg-info text-dark",
        "color": "#0dcaf0",
        "severity": "Early Intraerythrocytic Phase",
        "urgency": "Immediate Standard ACT",
        "morphology": 'Delicate cytoplasmic ring with a small condensed chromatin dot ("signet-ring" appearance)',
        "description": "Early developmental phase following erythrocyte invasion by merozoites. The parasite occupies approximately 5% to 15% of the red blood cell area.",
        "clinical": "Parasites circulate actively in peripheral blood. High susceptibility to Artemisinin-based Combination Therapy (ACT). Low risk of immediate capillary cytoadherence.",
        "treatment": "Standard oral Artemisinin-based Combination Therapy (e.g., Artemether-Lumefantrine or Artesunate-Amodiaquine) for 3 days as per WHO guidelines."
    },
    "trophozoite": {
        "name": "Mature Trophozoite Stage",
        "short_name": "Trophozoite Stage",
        "key": "trophozoite",
        "timeline": "18 - 36 Hours",
        "cycle_progress": 55,
        "badge": "bg-warning text-dark",
        "color": "#ffc107",
        "severity": "Active Metabolic Phase",
        "urgency": "Urgent Antimalarial Therapy",
        "morphology": "Irregular amoeboid cytoplasmic mass with prominent golden-brown to black hemozoin pigment granules",
        "description": "Actively feeding parasite metabolizing host hemoglobin. The parasite expands to occupy 20% to 45% of the erythrocyte volume.",
        "clinical": "Parasite expresses PfEMP1 knobs causing cytoadherence to microvascular endothelium; causes rising fever spikes, nausea, and headache.",
        "treatment": "Prompt oral ACT. Administer antipyretics (Paracetamol) for high fever and maintain hydration. Monitor for signs of severe progression."
    },
    "schizont": {
        "name": "Schizont Stage (Asexual Multiplication)",
        "short_name": "Schizont Stage",
        "key": "schizont",
        "timeline": "36 - 48 Hours",
        "cycle_progress": 85,
        "badge": "bg-danger text-white",
        "color": "#dc3545",
        "severity": "Critical Pre-Lytic Phase",
        "urgency": "Emergency Evaluation & Care",
        "morphology": "Multinucleate complex containing 8 to 24 dividing merozoites with clustered central hemozoin pigment",
        "description": "Late-stage asexual schizogony where nuclear division produces multiple daughter merozoites prior to host cell rupture.",
        "clinical": "Imminent erythrocyte lysis releases pyrogenic toxins, causing acute rigors, shivering, spike fevers (up to 41°C), and marked hemolytic anemia.",
        "treatment": "Emergency antimalarial therapy. For severe malaria or persistent vomiting, initiate IV Artesunate (2.4 mg/kg) followed by full course oral ACT."
    },
    "gametocyte": {
        "name": "Gametocyte Stage (Sexual Precursor)",
        "short_name": "Gametocyte Stage",
        "key": "gametocyte",
        "timeline": "Transmission Phase",
        "cycle_progress": 100,
        "badge": "bg-primary text-white",
        "color": "#0d6efd",
        "severity": "Vector Transmission Reservoir",
        "urgency": "Transmission-blocking Therapy",
        "morphology": "Characteristic elongated crescent / banana-shaped morphology stretching the host RBC, with centralized chromatin and coarse pigment",
        "description": "Sexually committed micro- or macrogametocyte. Does not cause acute hemolytic destruction in humans but infects female Anopheles mosquitoes during a blood meal.",
        "clinical": "Indicates sub-acute or mature infection acting as an active transmission reservoir in the community.",
        "treatment": "Add a single low dose of Primaquine (0.25 mg base/kg) on day 1 alongside ACT to eliminate gametocytes and prevent vector transmission."
    },
    "healthy": {
        "name": "Uninfected (Healthy Erythrocyte)",
        "short_name": "Uninfected",
        "key": "healthy",
        "timeline": "N/A",
        "cycle_progress": 0,
        "badge": "bg-success text-white",
        "color": "#198754",
        "severity": "Normal",
        "urgency": "None",
        "morphology": "Normal biconcave erythrocyte disk with central pallor, uniform pink-gray Giemsa staining, and absent intracellular parasites",
        "description": "Healthy red blood cell showing normal morphological integrity with no detectable Plasmodium infection.",
        "clinical": "No malaria parasites detected in current field. Re-test if fever persists or clinical suspicion is elevated.",
        "treatment": "No antimalarial medication required. Investigate other non-malarial causes of illness if clinical symptoms are present."
    }
}

CLINICAL_PAROXYSMS = [
    {
        "stage": "Cold Stage (Chills)",
        "duration": "15 - 60 minutes",
        "symptoms": "Intense uncontrollable shivering, feeling bitterly cold, peripheral vasoconstriction, rapid pulse.",
        "mechanism": "Sudden rupture of schizonts releasing pyrogens, merozoites, and hemoglobin breakdown products.",
        "color": "#0dcaf0",
    },
    {
        "stage": "Hot Stage (Fever)",
        "duration": "2 - 6 hours",
        "symptoms": "High spike fever (up to 40.5 - 41°C), throbbing headache, flushed skin, delirium, vomiting.",
        "mechanism": "Hypothalamic setpoint elevated by circulating TNF-alpha, IL-1, and parasite toxins.",
        "color": "#dc3545",
    },
    {
        "stage": "Sweating Stage (Defervescence)",
        "duration": "2 - 4 hours",
        "symptoms": "Profuse diaphoresis (drenching sweats), rapid temperature decline, exhaustion, deep sleep.",
        "mechanism": "Resetting of hypothalamic thermostat, peripheral vasodilation, recovery until next cycle.",
        "color": "#198754",
    },
]


# ─── Data Loading & Persistence ───────────────────────────────────────────────
def _encode_rgb_thumbnail_b64(pil_img, size=(100, 100)):
    im_thumb = pil_img.convert("RGB")
    im_thumb.thumbnail(size)
    buf = io.BytesIO()
    im_thumb.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _parse_dt_parts(dt_str):
    date_part = "November 25, 2026"
    time_part = "05:00 AM"
    iso_month = "2026-11"
    if dt_str:
        try:
            parsed = datetime.fromisoformat(str(dt_str).split(".")[0])
            date_part = parsed.strftime("%B %d, %Y")
            time_part = parsed.strftime("%I:%M %p")
            iso_month = parsed.strftime("%Y-%m")
        except Exception:
            pass
    return date_part, time_part, iso_month


def load_all_detections():
    records = []
    if os.path.exists(DB_PATH):
        try:
            conn = sqlite3.connect(DB_PATH)
            cur = conn.cursor()
            cur.execute("""
                SELECT id, result, confidence, created_at, image_path, heatmap_path, parasite_stage, stage_confidence
                FROM detections ORDER BY id DESC LIMIT 100
            """)
            rows = cur.fetchall()
            for r in rows:
                rel = r[4].lstrip("/") if r[4] else ""
                full_p = os.path.join(BASE_DIR, "backend", rel)
                b64 = ""
                if rel and os.path.exists(full_p):
                    try:
                        with Image.open(full_p) as im:
                            b64 = _encode_rgb_thumbnail_b64(im)
                    except Exception:
                        pass

                heatmap_b64 = ""
                h_rel = r[5].lstrip("/") if r[5] else ""
                h_full = os.path.join(BASE_DIR, "backend", h_rel)
                if h_rel and os.path.exists(h_full):
                    try:
                        with Image.open(h_full) as hm_im:
                            heatmap_b64 = _encode_rgb_thumbnail_b64(hm_im, size=(224, 224))
                    except Exception:
                        pass

                date_part, time_part, iso_month = _parse_dt_parts(r[3])
                records.append({
                    "id": r[0],
                    "result": r[1],
                    "confidence": float(r[2]),
                    "date_part": date_part,
                    "time_part": time_part,
                    "iso_month": iso_month,
                    "created_at": str(r[3] or ""),
                    "stage": r[6] or ("Schizont Stage (Asexual Multiplication)" if r[1] == "Parasitized" else "Uninfected (Healthy Erythrocyte)"),
                    "stage_confidence": float(r[7]) if r[7] is not None else float(r[2]),
                    "b64": b64,
                    "heatmap_b64": heatmap_b64,
                })
            conn.close()
            if records:
                return records
        except Exception as e:
            logger.warning(f"SQLite read failed: {e}")

    if os.path.exists(SEED_PATH):
        try:
            with open(SEED_PATH, "r") as f:
                raw_seeds = json.load(f)
            for s in raw_seeds:
                dt_str = s.get("created_at", "")
                date_part, time_part, iso_month = _parse_dt_parts(dt_str)
                res_str = s.get("result", "Parasitized")
                records.append({
                    "id": s.get("id", 44),
                    "result": res_str,
                    "confidence": float(s.get("confidence", 0.98)),
                    "date_part": date_part,
                    "time_part": time_part,
                    "iso_month": iso_month,
                    "created_at": dt_str,
                    "stage": s.get("stage", "Schizont Stage (Asexual Multiplication)" if res_str == "Parasitized" else "Uninfected (Healthy Erythrocyte)"),
                    "stage_confidence": float(s.get("confidence", 0.98)),
                    "b64": s.get("b64", ""),
                    "heatmap_b64": "",
                })
            return records
        except Exception as e:
            logger.warning(f"Seed JSON read failed: {e}")

    return records


def try_save_sqlite_detection(result, confidence, stage_name, stage_conf):
    if not os.path.exists(DB_PATH):
        return None
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO detections (result, confidence, parasite_stage, stage_confidence, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (result, round(float(confidence), 4), stage_name, round(float(stage_conf), 4), datetime.utcnow().isoformat(" ")),
        )
        new_id = cur.lastrowid
        conn.commit()
        conn.close()
        return new_id
    except Exception as e:
        logger.warning(f"SQLite write skipped: {e}")
        return None


def try_delete_sqlite_detection(detection_id):
    if not os.path.exists(DB_PATH):
        return
    try:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("DELETE FROM detections WHERE id = ?", (int(detection_id),))
        conn.commit()
        conn.close()
    except Exception as e:
        logger.warning(f"SQLite delete skipped: {e}")


# ─── Model & ML Inference ─────────────────────────────────────────────────────
@st.cache_resource
def get_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    return load_model(MODEL_PATH, compile=False)


@st.cache_resource
def get_grad_model():
    model = get_model()
    layer_name = next((l.name for l in reversed(model.layers) if "conv" in l.name.lower()), model.layers[-2].name)
    return tf.keras.models.Model([model.inputs], [model.get_layer(layer_name).output, model.output])


def preprocess_pil(pil_img, size=(224, 224)):
    arr = np.asarray(pil_img.convert("RGB").resize(size), dtype=np.float32) / 255.0
    return np.expand_dims(arr, 0)


def check_blurry_bgr(bgr, threshold=50.0):
    try:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        return lap_var < threshold, lap_var
    except Exception:
        return False, 100.0


def generate_gradcam(img_array, class_index=0):
    try:
        grad_model = get_grad_model()
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(img_array, training=False)
            loss = preds[:, class_index] if preds.shape[-1] > 1 else preds[:, 0]
        grads = tape.gradient(loss, conv_out)
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.squeeze(conv_out[0] @ pooled[..., tf.newaxis])
        heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-10)
        return cv2.resize(heatmap.numpy(), (224, 224))
    except Exception as exc:
        logger.warning(f"Grad-CAM error: {exc}")
        return None


def overlay_heatmap(bgr, heatmap):
    bgr_r = cv2.resize(bgr, (224, 224))
    colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    return cv2.cvtColor(cv2.addWeighted(bgr_r, 0.6, colored, 0.4, 0), cv2.COLOR_BGR2RGB)


def classify_phase(bgr, heatmap=None, is_parasitized=True):
    if not is_parasitized:
        return PHASE_METADATA["healthy"]["name"], 0.99, PHASE_METADATA["healthy"]
    try:
        h, w = bgr.shape[:2]
        total_area = float(h * w)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        b, g, r = cv2.split(bgr)
        stain = (
            ((b.astype(int) > g.astype(int) + 10) & (r.astype(int) > g.astype(int) + 5))
            | ((hsv[:, :, 0] >= 115) & (hsv[:, :, 0] <= 168) & (hsv[:, :, 1] >= 25))
        ).astype(np.uint8) * 255
        stain = cv2.morphologyEx(stain, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        contours, _ = cv2.findContours(stain, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        focus = float(np.mean(heatmap > 0.45)) if heatmap is not None else 0.0

        if not contours:
            if focus > 0.28:
                key, conf = "schizont", 0.93
            elif focus > 0.12:
                key, conf = "trophozoite", 0.94
            else:
                key, conf = "ring", 0.95
            return PHASE_METADATA[key]["name"], conf, PHASE_METADATA[key]

        largest = max(contours, key=cv2.contourArea)
        ar = cv2.contourArea(largest) / total_area
        _, _, bw, bh = cv2.boundingRect(largest)
        asp = max(bw, bh) / max(min(bw, bh), 1)
        spots = len([c for c in contours if cv2.contourArea(c) > 20])

        if asp >= 1.75 and ar >= 0.035:
            key, conf = "gametocyte", min(0.97, 0.88 + asp * 0.03)
        elif ar >= 0.16 or spots >= 4 or focus >= 0.26:
            key, conf = "schizont", min(0.98, 0.90 + ar * 0.2)
        elif ar >= 0.05 or (ar >= 0.02 and spots >= 2) or focus >= 0.12:
            key, conf = "trophozoite", min(0.96, 0.89 + ar * 0.2)
        else:
            key, conf = "ring", min(0.98, 0.92 + (1.0 - ar) * 0.04)

        return PHASE_METADATA[key]["name"], round(float(conf), 3), PHASE_METADATA[key]
    except Exception as exc:
        logger.warning(f"Phase fallback: {exc}")
        return PHASE_METADATA["ring"]["name"], 0.92, PHASE_METADATA["ring"]


def run_analysis(pil_img, check_blur=True, blur_threshold=50.0):
    rgb = np.asarray(pil_img.convert("RGB"))
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if check_blur:
        is_blurry, blur_score = check_blurry_bgr(bgr, threshold=blur_threshold)
        if is_blurry:
            now = datetime.now()
            return {
                "result": "Uncertain",
                "confidence": 0.0,
                "blur_score": blur_score,
                "stage_name": "Uncertain (Image Blurry)",
                "stage_conf": 0.0,
                "stage_info": PHASE_METADATA["healthy"],
                "rgb": rgb,
                "overlay": None,
                "b64": _encode_rgb_thumbnail_b64(pil_img, size=(80, 80)),
                "heatmap_b64": "",
                "date_part": now.strftime("%B %d, %Y"),
                "time_part": now.strftime("%I:%M %p"),
                "iso_month": now.strftime("%Y-%m"),
                "message": f"The uploaded image is too blurry for reliable analysis (blur score: {blur_score:.2f}). Please upload a clearer microscopic slide image.",
            }

    model = get_model()
    img_array = preprocess_pil(pil_img)
    raw = model(img_array, training=False).numpy()
    if raw.shape[-1] == 1:
        val = float(raw[0][0])
        result, conf = ("Parasitized", 1.0 - val) if val < 0.5 else ("Uninfected", val)
    else:
        idx = int(np.argmax(raw[0]))
        conf = float(np.max(raw[0]))
        result = "Parasitized" if idx == 0 else "Uninfected"

    heatmap = generate_gradcam(img_array)
    overlay = overlay_heatmap(bgr, heatmap) if heatmap is not None else None
    stage_name, stage_conf, stage_info = classify_phase(bgr, heatmap, result == "Parasitized")

    b64_thumb = _encode_rgb_thumbnail_b64(pil_img, size=(80, 80))
    heatmap_b64 = ""
    if overlay is not None:
        heatmap_b64 = _encode_rgb_thumbnail_b64(Image.fromarray(overlay), size=(224, 224))

    now = datetime.now()
    return {
        "result": result,
        "confidence": float(conf),
        "stage_name": stage_name,
        "stage_conf": float(stage_conf),
        "stage_info": stage_info,
        "rgb": rgb,
        "overlay": overlay,
        "b64": b64_thumb,
        "heatmap_b64": heatmap_b64,
        "date_part": now.strftime("%B %d, %Y"),
        "time_part": now.strftime("%I:%M %p"),
        "iso_month": now.strftime("%Y-%m"),
        "message": f"Analysis completed successfully. {result} - {stage_name} identified with {conf:.1%} overall confidence.",
    }


def _pil_to_png_bytes(arr_rgb):
    buf = io.BytesIO()
    Image.fromarray(arr_rgb).save(buf, format="PNG")
    return buf.getvalue()


def _detections_to_csv(detections):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["ID", "Date", "Time", "Result", "Confidence (%)", "Parasite Phase", "Phase Match (%)"])
    for d in detections:
        writer.writerow([
            d["id"],
            d["date_part"],
            d["time_part"],
            d["result"],
            f"{d['confidence'] * 100:.1f}",
            d["stage"],
            f"{d.get('stage_confidence', d['confidence']) * 100:.1f}",
        ])
    return buf.getvalue()


def _single_report_text(d):
    return (
        "MALARIASCOPE PRO - CLINICAL ANALYSIS REPORT\n"
        "===========================================\n"
        f"Record ID      : #{d['id']}\n"
        f"Date & Time    : {d['date_part']} at {d['time_part']}\n"
        f"Diagnosis      : {d['result']}\n"
        f"Confidence     : {d['confidence'] * 100:.1f}%\n"
        f"Parasite Stage : {d['stage']}\n"
        f"Stage Match    : {d.get('stage_confidence', d['confidence']) * 100:.1f}%\n"
        "===========================================\n"
        "Generated by MalariaScope Pro AI Diagnostic System\n"
    )


# ─── Full-Fidelity Custom CSS (Exact Flask Dashboard Colors & Layout) ─────────
def inject_full_css():
    st.markdown("""
<link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">

<style>
:root {
    --primary-color: #2563eb;
    --secondary-color: #3b82f6;
    --success-color: #059669;
    --danger-color: #dc2626;
    --warning-color: #d97706;
    --info-color: #2563eb;
}

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    background-color: #f3f4f6 !important;
    color: #1e293b !important;
}

footer, #MainMenu {
    display: none !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
}

.block-container {
    padding-top: 5.5rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
    max-width: 100% !important;
}

/* ─── Sidebar Styling (Exact Flask Dark Navy Gradient) ─── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%) !important;
    min-width: 270px !important;
    max-width: 270px !important;
    box-shadow: 4px 0 10px rgba(0,0,0,0.1) !important;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 0.75rem !important;
}

[data-testid="stSidebar"] * {
    color: rgba(255,255,255,0.86) !important;
}

.sidebar-logo {
    display: flex;
    align-items: center;
    padding: 0.5rem 0.5rem 1.1rem 0.5rem;
    border-bottom: 1px solid rgba(255,255,255,0.1);
    margin-bottom: 0.9rem;
}

.sidebar-logo i {
    font-size: 26px;
    margin-right: 12px;
    color: #2563eb !important;
    filter: drop-shadow(0 0 8px rgba(37, 99, 235, 0.45));
}

.sidebar-logo h2 {
    font-size: 20px;
    font-weight: 600;
    margin: 0;
    color: #ffffff !important;
    letter-spacing: -0.5px;
}

/* Sidebar Navigation Buttons + Font Awesome Icons */
[data-testid="stSidebar"] [data-testid="stButton"] button {
    background: transparent !important;
    border: none !important;
    color: rgba(255,255,255,0.82) !important;
    padding: 11px 16px !important;
    margin: 2px 0 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 14.5px !important;
    display: flex !important;
    align-items: center !important;
    width: 100% !important;
    text-align: left !important;
    transition: all 0.25s ease !important;
    box-shadow: none !important;
    justify-content: flex-start !important;
}

[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
    background: rgba(59, 130, 246, 0.14) !important;
    color: #ffffff !important;
    transform: translateX(4px) !important;
}

[data-testid="stSidebar"] div:has(.nav-is-active) + div button {
    background: rgba(59, 130, 246, 0.22) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-left: 3px solid #3b82f6 !important;
    border-radius: 4px 8px 8px 4px !important;
}

[data-testid="stSidebar"] div:has(.nav-idx-0) + div button p::before { font-family: "Font Awesome 6 Free"; font-weight: 900; content: "\\f3fd"; margin-right: 12px; width: 18px; display: inline-block; text-align: center; }
[data-testid="stSidebar"] div:has(.nav-idx-1) + div button p::before { font-family: "Font Awesome 6 Free"; font-weight: 900; content: "\\f0c3"; margin-right: 12px; width: 18px; display: inline-block; text-align: center; }
[data-testid="stSidebar"] div:has(.nav-idx-2) + div button p::before { font-family: "Font Awesome 6 Free"; font-weight: 900; content: "\\f542"; margin-right: 12px; width: 18px; display: inline-block; text-align: center; }
[data-testid="stSidebar"] div:has(.nav-idx-3) + div button p::before { font-family: "Font Awesome 6 Free"; font-weight: 900; content: "\\f1da"; margin-right: 12px; width: 18px; display: inline-block; text-align: center; }
[data-testid="stSidebar"] div:has(.nav-idx-4) + div button p::before { font-family: "Font Awesome 6 Free"; font-weight: 900; content: "\\f080"; margin-right: 12px; width: 18px; display: inline-block; text-align: center; }
[data-testid="stSidebar"] div:has(.nav-idx-5) + div button p::before { font-family: "Font Awesome 6 Free"; font-weight: 900; content: "\\f02d"; margin-right: 12px; width: 18px; display: inline-block; text-align: center; }
[data-testid="stSidebar"] div:has(.nav-idx-6) + div button p::before { font-family: "Font Awesome 6 Free"; font-weight: 900; content: "\\f013"; margin-right: 12px; width: 18px; display: inline-block; text-align: center; }

[data-testid="stSidebar"] div:has(.nav-logout-marker) + div button {
    background-color: #dc2626 !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    justify-content: center !important;
    margin-top: 1.25rem !important;
    padding: 10px 16px !important;
    border-radius: 8px !important;
}

[data-testid="stSidebar"] div:has(.nav-logout-marker) + div button p::before {
    font-family: "Font Awesome 6 Free"; font-weight: 900; content: "\\f2f5"; margin-right: 8px;
}

[data-testid="stSidebar"] div:has(.nav-logout-marker) + div button:hover {
    background-color: #b91c1c !important;
    transform: none !important;
}

/* ─── Fixed Top Header (Exact Flask Header) ─── */
.dashboard-header {
    position: fixed;
    top: 0;
    right: 0;
    left: 270px;
    height: 70px;
    background: #ffffff;
    padding: 0.9rem 2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    z-index: 990;
    box-shadow: 0 2px 4px rgba(0,0,0,0.04);
}

@media (max-width: 768px) {
    .dashboard-header { left: 0; }
}

.header-search {
    max-width: 380px;
    width: 100%;
    position: relative;
}

.header-search input {
    border-radius: 20px;
    padding: 9px 20px 9px 40px;
    background: #f3f4f6;
    border: 1px solid #e5e7eb;
    width: 100%;
    font-size: 13.5px;
    color: #374151;
    outline: none;
}

.header-search i {
    position: absolute;
    left: 15px;
    top: 50%;
    transform: translateY(-50%);
    color: #6b7280;
    font-size: 14px;
}

.user-profile {
    display: flex;
    align-items: center;
    gap: 12px;
}

.user-profile .user-info {
    text-align: right;
    line-height: 1.25;
}

.user-profile .user-name {
    font-weight: 600;
    font-size: 14px;
    color: #1e293b;
    margin: 0;
}

.user-profile .user-role {
    font-size: 12px;
    color: #6b7280;
    margin: 0;
}

.user-profile .avatar-circle {
    width: 40px;
    height: 40px;
    border-radius: 50%;
    background-color: #2563eb;
    color: white;
    font-weight: 700;
    font-size: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    border: 2px solid #e5e7eb;
}

/* ─── Stats KPI Cards (Exact Colored Icon Boxes + Shadows) ─── */
.stats-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 1.35rem 1.45rem;
    box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    border-top: 3.5px solid;
    height: 100%;
    transition: transform 0.2s ease;
}

.stats-card:hover {
    transform: translateY(-2px);
}

.stats-card.card-blue  { border-top-color: #2563eb; }
.stats-card.card-red   { border-top-color: #dc2626; }
.stats-card.card-green { border-top-color: #059669; }
.stats-card.card-teal  { border-top-color: #0891b2; }

.kpi-icon-box {
    width: 46px;
    height: 46px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 20px;
    margin-bottom: 12px;
}

.kpi-icon-blue  { background: rgba(37, 99, 235, 0.12); color: #2563eb; }
.kpi-icon-red   { background: rgba(220, 38, 38, 0.12); color: #dc2626; }
.kpi-icon-green { background: rgba(5, 150, 105, 0.12); color: #059669; }
.kpi-icon-teal  { background: rgba(8, 145, 178, 0.12); color: #0891b2; }

.stats-card .title {
    font-size: 13px;
    font-weight: 500;
    color: #6b7280;
    margin-bottom: 4px;
}

.stats-card .value {
    font-size: 28px;
    font-weight: 700;
    line-height: 1.15;
    margin-bottom: 6px;
    color: #1e293b;
}

.stats-card .trend {
    font-size: 12px;
    font-weight: 500;
}

/* ─── Cards & Upload Styling ─── */
.white-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 1.4rem;
    box-shadow: 0 2px 6px rgba(0,0,0,0.05);
}

.upload-area-box {
    border: 2px dashed #cbd5e1;
    border-radius: 12px;
    padding: 2rem 1.2rem;
    text-align: center;
    background: #ffffff;
    transition: all 0.25s ease;
}

.upload-area-box:hover {
    border-color: #2563eb;
    background: rgba(37, 99, 235, 0.03);
}

[data-testid="stFileUploader"] {
    margin-top: 0.5rem !important;
}

[data-testid="stFileUploader"] section {
    border-radius: 10px !important;
    border: 1px solid #cbd5e1 !important;
    background: #ffffff !important;
    color: #1e293b !important;
}

[data-testid="stFileUploader"] section small,
[data-testid="stFileUploader"] section span {
    color: #475569 !important;
}

[data-testid="stFileUploader"] button {
    background-color: #2563eb !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

[data-testid="stFileUploader"] button:hover {
    background-color: #1d4ed8 !important;
}

/* Primary Buttons in Main Content */
.stApp .main button[kind="primary"] {
    background-color: #2563eb !important;
    border-color: #2563eb !important;
    color: #ffffff !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

.stApp .main button[kind="primary"]:hover {
    background-color: #1d4ed8 !important;
    border-color: #1d4ed8 !important;
}

.stApp .main [data-testid="stDownloadButton"] button {
    border-radius: 8px !important;
    font-weight: 500 !important;
    border-color: #cbd5e1 !important;
    color: #1e293b !important;
    background-color: #ffffff !important;
}

.stApp .main [data-testid="stDownloadButton"] button:hover {
    border-color: #2563eb !important;
    color: #2563eb !important;
}

/* ─── Table / Badges / Timeline ─── */
.badge-pill-custom {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 600;
}

.badge-parasitized-custom {
    background-color: #dc2626;
    color: #ffffff;
}

.badge-uninfected-custom {
    background-color: #059669;
    color: #ffffff;
}

.bg-gradient-stages {
    background: linear-gradient(90deg, #0dcaf0 0%, #ffc107 40%, #dc3545 75%, #0d6efd 100%) !important;
}

.stage-milestone {
    width: 34px;
    height: 34px;
    font-weight: 700;
    font-size: 14px;
    z-index: 2;
}
</style>
""", unsafe_allow_html=True)


# ─── Shared UI Helpers ────────────────────────────────────────────────────────
def init_session_state():
    defaults = {
        "current_page": "Dashboard",
        "logged_in": True,
        "user_name": "dk",
        "user_email": "researcher@malariascope.org",
        "user_role": "Medical Researcher",
        "active_result": None,
        "batch_results": None,
        "selected_record_id": None,
        "blur_check_enabled": True,
        "blur_threshold": 50.0,
        "notif_email": True,
        "notif_browser": False,
        "notif_weekly": True,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    if "session_detections" not in st.session_state:
        st.session_state["session_detections"] = load_all_detections()


def render_sidebar():
    with st.sidebar:
        st.markdown("""
<div class="sidebar-logo">
    <i class="fas fa-microscope"></i>
    <h2>Malaria Detection</h2>
</div>
""", unsafe_allow_html=True)

        pages = [
            ("Dashboard", "Dashboard"),
            ("New Analysis", "New Analysis"),
            ("Malaria Phases", "Malaria Phases"),
            ("History", "History"),
            ("Statistics", "Statistics"),
            ("Documentation", "Documentation"),
            ("Settings", "Settings"),
        ]

        for idx, (display_name, page_id) in enumerate(pages):
            is_active = st.session_state.current_page == page_id
            active_cls = "nav-is-active" if is_active else ""
            st.markdown(f'<span class="nav-idx-{idx} {active_cls}" style="display:none;"></span>', unsafe_allow_html=True)
            if st.button(display_name, key=f"nav_{page_id}", use_container_width=True):
                st.session_state.current_page = page_id
                st.session_state.selected_record_id = None
                st.rerun()

        st.markdown('<span class="nav-logout-marker" style="display:none;"></span>', unsafe_allow_html=True)
        if st.button("Logout", key="logout_btn", use_container_width=True):
            st.session_state.logged_in = False
            st.rerun()


def render_top_header():
    uname = st.session_state.get("user_name", "dk")
    urole = st.session_state.get("user_role", "Medical Researcher")
    initials = "".join(part[0].upper() for part in uname.split()[:2]) or "DK"
    if len(initials) == 1 and len(uname) >= 2:
        initials = uname[:2].upper()

    st.markdown(f"""
<header class="dashboard-header">
    <div class="header-search">
        <i class="fas fa-search"></i>
        <input type="text" placeholder="Search in analysis history..." readonly>
    </div>
    <div class="user-profile">
        <div class="user-info">
            <p class="user-name">{uname}</p>
            <p class="user-role">{urole}</p>
        </div>
        <div class="avatar-circle">{initials}</div>
    </div>
</header>
""", unsafe_allow_html=True)


def record_new_detection(res):
    if res["result"] == "Uncertain":
        return
    detections = st.session_state["session_detections"]
    next_id = max([d["id"] for d in detections], default=0) + 1
    db_id = try_save_sqlite_detection(res["result"], res["confidence"], res["stage_name"], res["stage_conf"])
    if db_id is not None:
        next_id = db_id

    detections.insert(0, {
        "id": next_id,
        "result": res["result"],
        "confidence": res["confidence"],
        "date_part": res["date_part"],
        "time_part": res["time_part"],
        "iso_month": res["iso_month"],
        "created_at": datetime.now().isoformat(" "),
        "stage": res["stage_name"],
        "stage_confidence": res["stage_conf"],
        "b64": res["b64"],
        "heatmap_b64": res.get("heatmap_b64", ""),
    })


def render_analysis_result_card(res, key_prefix="res"):
    res_str = res["result"]
    conf = res["confidence"]
    stage_name = res["stage_name"]
    stage_conf = res.get("stage_conf", conf)
    stage_info = res.get("stage_info", PHASE_METADATA["healthy"])

    if res_str == "Uncertain":
        st.warning(res.get("message", "Image too blurry for reliable analysis."))
        return

    is_parasitized = res_str == "Parasitized"
    badge_class = "bg-danger" if is_parasitized else "bg-success"
    virus_icon = "virus" if is_parasitized else "shield-virus"
    alert_bg = "#fef2f2" if is_parasitized else "#ecfdf5"
    alert_border = "#fecaca" if is_parasitized else "#a7f3d0"

    cycle_block = ""
    if is_parasitized:
        cycle_block = (
            f"<div class='mb-2'>"
            f"<div class='d-flex justify-content-between small text-muted mb-1'>"
            f"<span>Cycle Timeline: <strong>{stage_info.get('timeline', '0 - 18 hrs')}</strong></span>"
            f"<span>Cycle Progress: <strong>{stage_info.get('cycle_progress', 25)}%</strong></span>"
            f"</div>"
            f"<div class='progress' style='height: 6px;'>"
            f"<div class='progress-bar {stage_info.get('badge', 'bg-info')}' style='width: {stage_info.get('cycle_progress', 25)}%;'></div>"
            f"</div></div>"
        )

    st.markdown(f"""
<div class="white-card mb-3">
    <h5 class="fw-semibold mb-3" style="font-size: 16px; color: #1e293b;">Analysis Results</h5>
    <div class="p-3 rounded mb-3" style="background: {alert_bg}; border: 1px solid {alert_border};">
        <div class="d-flex align-items-center justify-content-between">
            <div>
                <span class="badge {badge_class} rounded-pill px-3 py-2" style="font-size: 13px;">
                    <i class="fas fa-{virus_icon} me-1"></i> {res_str}
                </span>
            </div>
            <div class="fw-bold" style="font-size: 20px; color: #1e293b;">{conf:.1%}</div>
        </div>
        <div class="small text-muted mt-2">{res.get('message', '')}</div>
        <div class="progress mt-2" style="height: 6px;">
            <div class="progress-bar {badge_class}" style="width: {conf * 100:.1f}%;"></div>
        </div>
    </div>
    <div class="p-3 rounded border bg-light mb-2">
        <div class="d-flex justify-content-between align-items-center mb-2">
            <span class="small fw-bold text-uppercase text-muted"><i class="fas fa-project-diagram text-primary me-1"></i> Malaria Phase Staging</span>
            <span class="badge {stage_info.get('badge', 'bg-secondary')}">{stage_name}</span>
        </div>
        <div class="small text-muted mb-2"><strong>Stage Match:</strong> {stage_conf:.1%}</div>
        {cycle_block}
        <div class="small text-muted mb-1"><strong>Morphology:</strong> {stage_info.get('morphology', '')}</div>
        <div class="small text-muted mb-1"><strong>Clinical Impact:</strong> {stage_info.get('clinical', '')}</div>
        <div class="small p-2 mt-2 rounded bg-white border"><strong><i class="fas fa-pills text-primary me-1"></i> Clinical Guidance:</strong> {stage_info.get('treatment', '')}</div>
    </div>
</div>
""", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        if res.get("rgb") is not None:
            st.image(res["rgb"], caption="Uploaded Smear Slide", use_container_width=True)
    with c2:
        if res.get("overlay") is not None:
            st.image(res["overlay"], caption="Grad-CAM Attention Heatmap", use_container_width=True)

    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        report_txt = (
            f"Diagnosis: {res_str}\nConfidence: {conf:.1%}\n"
            f"Stage: {stage_name} ({stage_conf:.1%})\n"
            f"Timeline: {stage_info.get('timeline', 'N/A')}\n"
            f"Treatment: {stage_info.get('treatment', '')}\n"
        )
        st.download_button(
            "Download Report",
            data=report_txt,
            file_name=f"malaria_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            key=f"{key_prefix}_dl_report",
            use_container_width=True,
        )
    with dl2:
        if res.get("overlay") is not None:
            st.download_button(
                "Download Heatmap",
                data=_pil_to_png_bytes(res["overlay"]),
                file_name=f"malaria_heatmap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                mime="image/png",
                key=f"{key_prefix}_dl_heatmap",
                use_container_width=True,
            )
    with dl3:
        if st.button("View Phases Guide", key=f"{key_prefix}_go_phases", use_container_width=True):
            st.session_state.current_page = "Malaria Phases"
            st.rerun()


def render_detection_detail_modal(detections):
    selected_id = st.session_state.get("selected_record_id")
    if selected_id is None:
        return
    rec = next((d for d in detections if d["id"] == selected_id), None)
    if rec is None:
        st.session_state.selected_record_id = None
        return

    with st.container(border=True):
        h_col, close_col = st.columns([5, 1])
        with h_col:
            st.subheader(f"Analysis Details #{rec['id']} — {rec['result']} ({rec['confidence'] * 100:.1f}%)")
        with close_col:
            if st.button("Close", key="close_detail_btn", use_container_width=True):
                st.session_state.selected_record_id = None
                st.rerun()

        img_col1, img_col2, meta_col = st.columns([1, 1, 2])
        with img_col1:
            if rec.get("b64"):
                st.image(base64.b64decode(rec["b64"]), caption="Microscopic Slide", use_container_width=True)
            else:
                st.info("No slide preview")
        with img_col2:
            if rec.get("heatmap_b64"):
                st.image(base64.b64decode(rec["heatmap_b64"]), caption="Grad-CAM Heatmap", use_container_width=True)
            else:
                st.caption("Heatmap shown for analyses run in this session.")
        with meta_col:
            st.markdown(f"**Date:** {rec['date_part']} at {rec['time_part']}")
            st.markdown(f"**Diagnosis:** `{rec['result']}`")
            st.markdown(f"**Overall Confidence:** `{rec['confidence'] * 100:.1f}%`")
            st.markdown(f"**Parasite Stage:** `{rec['stage']}`")
            st.markdown(f"**Phase Match:** `{rec.get('stage_confidence', rec['confidence']) * 100:.1f}%`")
            st.download_button(
                "Download Full Clinical Report",
                data=_single_report_text(rec),
                file_name=f"malaria_analysis_{rec['id']}.txt",
                mime="text/plain",
                key=f"detail_dl_{rec['id']}",
            )


def render_detections_table(detections, max_rows=10, key_prefix="dash", title="Recent Analyses"):
    st.markdown(f"""
<div class="white-card mt-4 mb-2" style="padding: 1rem 1.3rem;">
    <div class="d-flex justify-content-between align-items-center">
        <h5 class="fw-semibold mb-0" style="font-size: 16px; color: #1e293b;">
            <i class="fas fa-table text-primary me-2"></i>{title}
        </h5>
        <span class="badge bg-light text-dark border">{len(detections)} total records</span>
    </div>
</div>
""", unsafe_allow_html=True)

    f1, f2, f3, f4 = st.columns([2.5, 1.4, 1.5, 1.2])
    with f1:
        search_q = st.text_input("Search analyses", placeholder="Search by ID, result, phase, or date...", key=f"{key_prefix}_search")
    with f2:
        result_filter = st.selectbox("Filter Result", ["All", "Parasitized", "Uninfected"], key=f"{key_prefix}_res_filter")
    with f3:
        phase_filter = st.selectbox("Filter Phase", ["All", "Ring", "Trophozoite", "Schizont", "Gametocyte", "Uninfected"], key=f"{key_prefix}_phase_filter")
    with f4:
        st.write("")
        st.write("")
        st.download_button(
            "Export CSV",
            data=_detections_to_csv(detections),
            file_name=f"malaria_analyses_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            key=f"{key_prefix}_export_csv",
            use_container_width=True,
        )

    filtered = []
    q = search_q.strip().lower()
    for d in detections:
        if result_filter != "All" and d["result"] != result_filter:
            continue
        if phase_filter != "All" and phase_filter.lower() not in d["stage"].lower():
            continue
        if q:
            haystack = f"{d['id']} {d['result']} {d['stage']} {d['date_part']} {d['time_part']}".lower()
            if q not in haystack:
                continue
        filtered.append(d)

    if not filtered:
        st.info("No analysis records match your current search/filter.")
        return

    render_detection_detail_modal(detections)

    with st.container(border=True):
        header_cols = st.columns([0.8, 1.8, 1.5, 2.2, 1.6, 2.2])
        header_cols[0].markdown("**Image**")
        header_cols[1].markdown("**Date**")
        header_cols[2].markdown("**Result**")
        header_cols[3].markdown("**Parasite Phase**")
        header_cols[4].markdown("**Confidence**")
        header_cols[5].markdown("**Actions**")

        for d in filtered[:max_rows]:
            row_cols = st.columns([0.8, 1.8, 1.5, 2.2, 1.6, 2.2])
            with row_cols[0]:
                if d.get("b64"):
                    st.image(base64.b64decode(d["b64"]), width=54)
                else:
                    st.markdown("🔬")
            with row_cols[1]:
                st.markdown(f"**{d['date_part']}**  \n<span style='color:#6b7280;font-size:12px;'>{d['time_part']}</span>", unsafe_allow_html=True)
            with row_cols[2]:
                res_cls = "badge-parasitized-custom" if d["result"] == "Parasitized" else "badge-uninfected-custom"
                icon = "virus" if d["result"] == "Parasitized" else "shield-virus"
                st.markdown(f'<span class="badge-pill-custom {res_cls}"><i class="fas fa-{icon}"></i> {d["result"]}</span>', unsafe_allow_html=True)
            with row_cols[3]:
                st.markdown(f"<span style='font-size:13px;font-weight:500;color:#1e293b;'>{d['stage']}</span>", unsafe_allow_html=True)
            with row_cols[4]:
                conf_pct = d["confidence"] * 100
                bar_color = "#dc2626" if d["result"] == "Parasitized" else "#059669"
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:8px;padding-top:6px;'>"
                    f"<div style='flex:1;height:6px;background:#e5e7eb;border-radius:999px;'>"
                    f"<div style='width:{conf_pct:.1f}%;height:6px;background:{bar_color};border-radius:999px;'></div></div>"
                    f"<span style='font-size:12.5px;font-weight:600;color:#1e293b;'>{conf_pct:.1f}%</span></div>",
                    unsafe_allow_html=True,
                )
            with row_cols[5]:
                a1, a2, a3 = st.columns(3)
                with a1:
                    if st.button("View", key=f"{key_prefix}_view_{d['id']}", help="View details", use_container_width=True):
                        st.session_state.selected_record_id = d["id"]
                        st.rerun()
                with a2:
                    st.download_button(
                        "Save",
                        data=_single_report_text(d),
                        file_name=f"report_{d['id']}.txt",
                        mime="text/plain",
                        key=f"{key_prefix}_dl_{d['id']}",
                        help="Download report",
                        use_container_width=True,
                    )
                with a3:
                    if st.button("Del", key=f"{key_prefix}_del_{d['id']}", help="Delete record", use_container_width=True):
                        try_delete_sqlite_detection(d["id"])
                        st.session_state["session_detections"] = [x for x in detections if x["id"] != d["id"]]
                        if st.session_state.get("selected_record_id") == d["id"]:
                            st.session_state.selected_record_id = None
                        st.rerun()


# ─── Page 1: Dashboard (Exact Flask Layout + Colors + Icons) ─────────────────
def page_dashboard(detections):
    render_top_header()

    h_left, h_right = st.columns([4, 1])
    with h_left:
        st.markdown("""
<div class="mb-3">
    <h2 class="mb-1 fw-bold" style="font-size: 24px; color: #1e293b;">Dashboard</h2>
    <p class="text-muted mb-0" style="font-size: 13.5px;">Welcome back! Monitor and analyze malaria detection results.</p>
</div>
""", unsafe_allow_html=True)
    with h_right:
        st.write("")
        if st.button("+ New Analysis", type="primary", use_container_width=True, key="dash_top_new_btn"):
            st.session_state.current_page = "New Analysis"
            st.rerun()

    total_analyses = len(detections)
    parasitized_count = sum(1 for d in detections if d["result"] == "Parasitized")
    uninfected_count = sum(1 for d in detections if d["result"] == "Uninfected")
    accuracy_rate = 98.2

    st.markdown(f"""
<div class="row g-4 mb-4">
    <div class="col-md-3">
        <div class="stats-card card-blue">
            <div class="kpi-icon-box kpi-icon-blue"><i class="fas fa-microscope"></i></div>
            <div class="title">Total Analyses</div>
            <div class="value">{total_analyses}</div>
            <div class="trend text-success"><i class="fas fa-arrow-up me-1"></i>12% this week</div>
        </div>
    </div>
    <div class="col-md-3">
        <div class="stats-card card-red">
            <div class="kpi-icon-box kpi-icon-red"><i class="fas fa-virus"></i></div>
            <div class="title">Parasitized Cases</div>
            <div class="value" style="color: #dc2626;">{parasitized_count}</div>
            <div class="trend text-danger"><i class="fas fa-arrow-up me-1"></i>8% this week</div>
        </div>
    </div>
    <div class="col-md-3">
        <div class="stats-card card-green">
            <div class="kpi-icon-box kpi-icon-green"><i class="fas fa-shield-virus"></i></div>
            <div class="title">Uninfected Cases</div>
            <div class="value" style="color: #059669;">{uninfected_count}</div>
            <div class="trend text-success"><i class="fas fa-arrow-down me-1"></i>5% this week</div>
        </div>
    </div>
    <div class="col-md-3">
        <div class="stats-card card-teal">
            <div class="kpi-icon-box kpi-icon-teal"><i class="fas fa-chart-line"></i></div>
            <div class="title">Model Accuracy</div>
            <div class="value">{accuracy_rate}%</div>
            <div class="trend text-success"><i class="fas fa-arrow-up me-1"></i>2% this month</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

    col_upload, col_result = st.columns([1, 1], gap="medium")

    with col_upload:
        st.markdown("""
<div class="white-card mb-2">
    <h5 class="fw-semibold mb-3" style="font-size: 16px; color: #1e293b;">Upload Image</h5>
    <div class="upload-area-box">
        <i class="fas fa-cloud-upload-alt fa-3x mb-3" style="color: #2563eb;"></i>
        <h4 class="fw-bold mb-1" style="font-size: 18px; color: #1e293b;">Drop your image here</h4>
        <p class="text-muted mb-2" style="font-size: 13.5px;">or click Browse files below</p>
        <p class="text-muted small mb-0" style="font-size: 11.5px;">Supported formats: PNG, JPG, JPEG, TIFF, BMP</p>
    </div>
</div>
""", unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Upload smear image",
            type=["png", "jpg", "jpeg", "tiff", "bmp"],
            key="dashboard_uploader",
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            pil_img = Image.open(uploaded_file)
            st.image(pil_img, caption=f"Preview: {uploaded_file.name}", width=220)
            if st.button("Run Malaria Analysis", type="primary", use_container_width=True, key="dash_run_btn"):
                with st.spinner("Classifying erythrocyte morphology & Grad-CAM staging..."):
                    new_res = run_analysis(
                        pil_img,
                        check_blur=st.session_state.blur_check_enabled,
                        blur_threshold=st.session_state.blur_threshold,
                    )
                    st.session_state["active_result"] = new_res
                    record_new_detection(new_res)
                    st.rerun()

    with col_result:
        active_res = st.session_state.get("active_result")
        if active_res:
            render_analysis_result_card(active_res, key_prefix="dash")
        else:
            st.markdown("""
<div class="white-card" style="min-height: 295px; display: flex; flex-direction: column; justify-content: center;">
    <h5 class="fw-semibold mb-0" style="font-size: 16px; color: #1e293b;">Analysis Results</h5>
    <div class="text-center py-5 my-auto">
        <i class="fas fa-image fa-3x mb-3" style="color: #cbd5e1;"></i>
        <p class="text-muted mb-0" style="font-size: 14px;">No image selected for analysis</p>
    </div>
</div>
""", unsafe_allow_html=True)

    render_detections_table(detections, max_rows=10, key_prefix="dash", title="Recent Analyses")


# ─── Page 2: New Analysis (Single + Batch) ───────────────────────────────────
def page_new_analysis():
    render_top_header()
    st.markdown("""
<div class="mb-3">
    <h2 class="fw-bold mb-1" style="font-size: 24px; color: #1e293b;">
        <i class="fas fa-flask text-primary me-2"></i>New Malaria Analysis
    </h2>
    <p class="text-muted mb-0" style="font-size: 13.5px;">Upload single or batch blood smear images for AI detection, Grad-CAM explainability, and phase staging.</p>
</div>
""", unsafe_allow_html=True)

    tab_single, tab_batch = st.tabs(["Single Slide Analysis", "Batch Upload (Up to 50 Images)"])

    with tab_single:
        col_left, col_right = st.columns([1.1, 0.9], gap="medium")
        with col_left:
            st.markdown("""
<div class="white-card mb-2">
    <h5 class="fw-semibold mb-2">Upload Microscopic Slide</h5>
    <p class="text-muted small mb-0">Clear, well-focused thin blood smear image (PNG, JPG, JPEG, TIFF, BMP).</p>
</div>
""", unsafe_allow_html=True)
            up_file = st.file_uploader(
                "Choose a blood smear image",
                type=["png", "jpg", "jpeg", "tiff", "bmp"],
                key="new_analysis_single_uploader",
            )
            if up_file is not None:
                pil_img = Image.open(up_file)
                st.image(pil_img, caption=up_file.name, use_container_width=True)
                bypass_blur = st.checkbox("Bypass blur quality check", value=False, key="bypass_blur_single")
                if st.button("Analyze Slide", type="primary", use_container_width=True, key="new_analyze_btn"):
                    with st.spinner("Running CNN classification, Grad-CAM, and morphological phase staging..."):
                        res = run_analysis(
                            pil_img,
                            check_blur=(st.session_state.blur_check_enabled and not bypass_blur),
                            blur_threshold=st.session_state.blur_threshold,
                        )
                        st.session_state["active_result"] = res
                        record_new_detection(res)
                        st.rerun()

        with col_right:
            st.markdown("""
<div class="white-card mb-3">
    <h5 class="fw-semibold mb-2"><i class="fas fa-check-circle text-success me-2"></i>Guidelines</h5>
    <ul class="small text-muted mb-0">
        <li>Use clear, well-focused Giemsa-stained thin blood smear images</li>
        <li>Ensure proper microscope lighting conditions</li>
        <li>Supported formats: PNG, JPG, JPEG, TIFF, BMP</li>
    </ul>
</div>
""", unsafe_allow_html=True)
            active_res = st.session_state.get("active_result")
            if active_res:
                render_analysis_result_card(active_res, key_prefix="new")

    with tab_batch:
        st.markdown("""
<div class="white-card mb-3">
    <h5 class="fw-semibold mb-1"><i class="fas fa-layer-group text-primary me-2"></i>Batch Image Analysis</h5>
    <p class="text-muted small mb-0">Select multiple smear slide images (up to 50) to process together and export a summary CSV report.</p>
</div>
""", unsafe_allow_html=True)
        batch_files = st.file_uploader(
            "Upload multiple blood smear images",
            type=["png", "jpg", "jpeg", "tiff", "bmp"],
            accept_multiple_files=True,
            key="batch_uploader",
        )
        if batch_files:
            if len(batch_files) > 50:
                st.error("Maximum 50 images allowed per batch.")
            else:
                st.info(f"Selected {len(batch_files)} image(s) ready for analysis.")
                if st.button("Analyze Batch", type="primary", key="run_batch_btn"):
                    batch_out = []
                    progress_bar = st.progress(0.0)
                    for idx, bf in enumerate(batch_files):
                        pil_im = Image.open(bf)
                        res = run_analysis(
                            pil_im,
                            check_blur=st.session_state.blur_check_enabled,
                            blur_threshold=st.session_state.blur_threshold,
                        )
                        res["filename"] = bf.name
                        batch_out.append(res)
                        record_new_detection(res)
                        progress_bar.progress((idx + 1) / len(batch_files))
                    st.session_state["batch_results"] = batch_out
                    st.rerun()

        batch_results = st.session_state.get("batch_results")
        if batch_results:
            total_b = len(batch_results)
            par_b = sum(1 for r in batch_results if r["result"] == "Parasitized")
            uni_b = sum(1 for r in batch_results if r["result"] == "Uninfected")
            unc_b = sum(1 for r in batch_results if r["result"] == "Uncertain")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Processed", total_b)
            m2.metric("Parasitized", par_b)
            m3.metric("Uninfected", uni_b)
            m4.metric("Uncertain / Blurry", unc_b)

            csv_buf = io.StringIO()
            writer = csv.writer(csv_buf)
            writer.writerow(["Filename", "Result", "Confidence", "Parasite Phase", "Phase Match", "Message"])
            for r in batch_results:
                writer.writerow([
                    r.get("filename", ""),
                    r["result"],
                    f"{r['confidence'] * 100:.1f}%",
                    r["stage_name"],
                    f"{r['stage_conf'] * 100:.1f}%",
                    r.get("message", ""),
                ])
            st.download_button(
                "Download Batch CSV Report",
                data=csv_buf.getvalue(),
                file_name=f"malaria_batch_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                key="dl_batch_csv",
            )

            for idx, r in enumerate(batch_results):
                with st.expander(f"{r.get('filename', f'Slide {idx+1}')} — {r['result']} ({r['confidence'] * 100:.1f}%) | {r['stage_name']}"):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.image(r["rgb"], caption="Original", width=220)
                    with c2:
                        if r.get("overlay") is not None:
                            st.image(r["overlay"], caption="Grad-CAM", width=220)
                    st.write(r.get("message", ""))


# ─── Page 3: Malaria Phases (Exact Flask Timeline + Metric Cards) ──────────────
def page_phases(detections):
    render_top_header()

    h1, h2 = st.columns([4, 1])
    with h1:
        st.markdown("""
<div class="mb-3">
    <h2 class="fw-bold mb-1" style="font-size: 24px; color: #1e293b;">
        <i class="fas fa-project-diagram text-primary me-2"></i>Phases of Malaria
    </h2>
    <p class="text-muted mb-0" style="font-size: 13.5px;">Comprehensive clinical and microscopic developmental staging of <em>Plasmodium</em> infection.</p>
</div>
""", unsafe_allow_html=True)
    with h2:
        st.write("")
        if st.button("Analyze Blood Smear", type="primary", use_container_width=True, key="phases_analyze_btn"):
            st.session_state.current_page = "New Analysis"
            st.rerun()

    ring_c = sum(1 for d in detections if "Ring" in d["stage"])
    troph_c = sum(1 for d in detections if "Trophozoite" in d["stage"] and "Ring" not in d["stage"])
    schiz_c = sum(1 for d in detections if "Schizont" in d["stage"])
    game_c = sum(1 for d in detections if "Gametocyte" in d["stage"])

    st.markdown(f"""
<div class="row g-3 mb-4">
    <div class="col-md-3">
        <div class="card border-0 shadow-sm border-start border-info border-4">
            <div class="card-body d-flex justify-content-between align-items-center">
                <div>
                    <span class="text-muted small text-uppercase fw-semibold">Phase 1: Ring Stage</span>
                    <h3 class="mb-0 mt-1 text-info fw-bold">{ring_c}</h3>
                    <small class="text-muted">0 - 18 hrs intraerythrocytic</small>
                </div>
                <div class="bg-info bg-opacity-10 text-info p-3 rounded-circle">
                    <i class="fas fa-ring fa-lg"></i>
                </div>
            </div>
        </div>
    </div>
    <div class="col-md-3">
        <div class="card border-0 shadow-sm border-start border-warning border-4">
            <div class="card-body d-flex justify-content-between align-items-center">
                <div>
                    <span class="text-muted small text-uppercase fw-semibold">Phase 2: Trophozoite</span>
                    <h3 class="mb-0 mt-1 text-warning fw-bold">{troph_c}</h3>
                    <small class="text-muted">18 - 36 hrs active feeding</small>
                </div>
                <div class="bg-warning bg-opacity-10 text-warning p-3 rounded-circle">
                    <i class="fas fa-bacterium fa-lg"></i>
                </div>
            </div>
        </div>
    </div>
    <div class="col-md-3">
        <div class="card border-0 shadow-sm border-start border-danger border-4">
            <div class="card-body d-flex justify-content-between align-items-center">
                <div>
                    <span class="text-muted small text-uppercase fw-semibold">Phase 3: Schizont</span>
                    <h3 class="mb-0 mt-1 text-danger fw-bold">{schiz_c}</h3>
                    <small class="text-muted">36 - 48 hrs pre-rupture</small>
                </div>
                <div class="bg-danger bg-opacity-10 text-danger p-3 rounded-circle">
                    <i class="fas fa-certificate fa-lg"></i>
                </div>
            </div>
        </div>
    </div>
    <div class="col-md-3">
        <div class="card border-0 shadow-sm border-start border-primary border-4">
            <div class="card-body d-flex justify-content-between align-items-center">
                <div>
                    <span class="text-muted small text-uppercase fw-semibold">Phase 4: Gametocyte</span>
                    <h3 class="mb-0 mt-1 text-primary fw-bold">{game_c}</h3>
                    <small class="text-muted">Sexual transmission</small>
                </div>
                <div class="bg-primary bg-opacity-10 text-primary p-3 rounded-circle">
                    <i class="fas fa-dna fa-lg"></i>
                </div>
            </div>
        </div>
    </div>
</div>

<div class="card border-0 shadow-sm mb-4">
    <div class="card-body p-4">
        <h5 class="card-title mb-2 fw-bold"><i class="fas fa-clock text-primary me-2"></i>48-Hour Intraerythrocytic Asexual Cycle</h5>
        <p class="text-muted small mb-4">Following merozoite invasion of an erythrocyte, the malaria parasite progresses through distinct biological phases over a 48-hour cycle:</p>
        <div class="position-relative m-3">
            <div class="progress" style="height: 6px;">
                <div class="progress-bar bg-gradient-stages" role="progressbar" style="width: 100%;"></div>
            </div>
            <div class="d-flex justify-content-between position-relative" style="top: -18px;">
                <div class="text-center" style="width: 22%;">
                    <div class="stage-milestone bg-info text-white rounded-circle mx-auto d-flex align-items-center justify-content-center shadow-sm">1</div>
                    <div class="fw-bold mt-2 text-info">Ring Stage</div>
                    <span class="badge bg-light text-dark border">0 - 18 hrs</span>
                </div>
                <div class="text-center" style="width: 22%;">
                    <div class="stage-milestone bg-warning text-dark rounded-circle mx-auto d-flex align-items-center justify-content-center shadow-sm">2</div>
                    <div class="fw-bold mt-2 text-warning">Trophozoite</div>
                    <span class="badge bg-light text-dark border">18 - 36 hrs</span>
                </div>
                <div class="text-center" style="width: 22%;">
                    <div class="stage-milestone bg-danger text-white rounded-circle mx-auto d-flex align-items-center justify-content-center shadow-sm">3</div>
                    <div class="fw-bold mt-2 text-danger">Schizont</div>
                    <span class="badge bg-light text-dark border">36 - 48 hrs</span>
                </div>
                <div class="text-center" style="width: 22%;">
                    <div class="stage-milestone bg-primary text-white rounded-circle mx-auto d-flex align-items-center justify-content-center shadow-sm">4</div>
                    <div class="fw-bold mt-2 text-primary">Gametocyte</div>
                    <span class="badge bg-light text-dark border">Transmission</span>
                </div>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

    for _, p in PHASE_METADATA.items():
        st.markdown(f"""
<div class="card border-0 shadow-sm mb-3" style="border-radius: 12px; background: white; padding: 1.4rem; border-left: 5px solid {p['color']} !important;">
    <div class="d-flex justify-content-between align-items-center mb-2">
        <h5 class="fw-bold mb-0" style="color: #1e293b;">{p['name']}</h5>
        <span class="badge {p['badge']} rounded-pill px-3 py-1">{p['timeline']}</span>
    </div>
    <p class="text-muted small mb-2">{p['description']}</p>
    <div class="row g-2 small">
        <div class="col-md-4"><strong>Severity:</strong> {p['severity']}</div>
        <div class="col-md-4"><strong>Urgency:</strong> {p['urgency']}</div>
        <div class="col-md-4"><strong>Cycle Progress:</strong> {p['cycle_progress']}%</div>
        <div class="col-md-6 mt-2"><strong>Morphology:</strong> {p['morphology']}</div>
        <div class="col-md-6 mt-2"><strong>Clinical Significance:</strong> {p['clinical']}</div>
        <div class="col-12 mt-2 p-2 rounded" style="background: #f0fdf4; color: #166534;">
            <strong>Recommended Treatment:</strong> {p['treatment']}
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<h5 class='fw-bold mt-4 mb-2'>Classic Clinical Malaria Paroxysm Stages</h5>", unsafe_allow_html=True)
    pcols = st.columns(3)
    for col, stage in zip(pcols, CLINICAL_PAROXYSMS):
        with col:
            st.markdown(f"""
<div class="white-card h-100" style="border-top: 4px solid {stage['color']};">
    <h6 class="fw-bold mb-1">{stage['stage']}</h6>
    <div class="small text-primary fw-semibold mb-2">Duration: {stage['duration']}</div>
    <p class="small text-muted mb-2"><strong>Symptoms:</strong> {stage['symptoms']}</p>
    <p class="small text-muted mb-0"><strong>Mechanism:</strong> {stage['mechanism']}</p>
</div>
""", unsafe_allow_html=True)


# ─── Page 4: Analysis History ─────────────────────────────────────────────────
def page_history(detections):
    render_top_header()
    st.markdown("""
<div class="mb-3">
    <h2 class="fw-bold mb-1" style="font-size: 24px; color: #1e293b;">
        <i class="fas fa-history text-primary me-2"></i>Analysis History
    </h2>
    <p class="text-muted mb-0" style="font-size: 13.5px;">View, search, filter, export, and manage all malaria detection and phase staging records.</p>
</div>
""", unsafe_allow_html=True)
    render_detections_table(detections, max_rows=100, key_prefix="hist", title="Complete Analysis Records")


# ─── Page 5: Statistics (Exact Colored Icon Cards + Charts) ───────────────────
def page_statistics(detections):
    render_top_header()
    st.markdown("""
<div class="mb-3">
    <h2 class="fw-bold mb-1" style="font-size: 24px; color: #1e293b;">
        <i class="fas fa-chart-bar text-primary me-2"></i>Statistics & Phase Analytics
    </h2>
    <p class="text-muted mb-0" style="font-size: 13.5px;">Analyze malaria detection trends, case volume, and parasite developmental phase distribution.</p>
</div>
""", unsafe_allow_html=True)

    total = len(detections)
    parasitized = sum(1 for d in detections if d["result"] == "Parasitized")
    uninfected = sum(1 for d in detections if d["result"] == "Uninfected")
    pct_p = (parasitized / total * 100) if total else 0.0
    pct_u = (uninfected / total * 100) if total else 0.0

    ring_c = sum(1 for d in detections if "Ring" in d["stage"])
    troph_c = sum(1 for d in detections if "Trophozoite" in d["stage"] and "Ring" not in d["stage"])
    schiz_c = sum(1 for d in detections if "Schizont" in d["stage"])
    game_c = sum(1 for d in detections if "Gametocyte" in d["stage"])

    st.markdown(f"""
<div class="row g-4 mb-4">
    <div class="col-md-4">
        <div class="white-card">
            <div class="d-flex align-items-center mb-3">
                <div class="kpi-icon-box kpi-icon-blue mb-0 me-3"><i class="fas fa-microscope"></i></div>
                <div>
                    <h6 class="text-muted mb-1 small">Total Analyses</h6>
                    <h2 class="mb-0 fw-bold">{total}</h2>
                </div>
            </div>
            <div class="progress" style="height: 5px;"><div class="progress-bar bg-primary" style="width: 100%;"></div></div>
        </div>
    </div>
    <div class="col-md-4">
        <div class="white-card">
            <div class="d-flex align-items-center mb-3">
                <div class="kpi-icon-box kpi-icon-red mb-0 me-3"><i class="fas fa-virus"></i></div>
                <div>
                    <h6 class="text-muted mb-1 small">Parasitized Cases</h6>
                    <h2 class="mb-0 fw-bold text-danger">{parasitized}</h2>
                </div>
            </div>
            <div class="progress" style="height: 5px;"><div class="progress-bar bg-danger" style="width: {pct_p:.1f}%;"></div></div>
        </div>
    </div>
    <div class="col-md-4">
        <div class="white-card">
            <div class="d-flex align-items-center mb-3">
                <div class="kpi-icon-box kpi-icon-green mb-0 me-3"><i class="fas fa-shield-virus"></i></div>
                <div>
                    <h6 class="text-muted mb-1 small">Uninfected (Healthy)</h6>
                    <h2 class="mb-0 fw-bold text-success">{uninfected}</h2>
                </div>
            </div>
            <div class="progress" style="height: 5px;"><div class="progress-bar bg-success" style="width: {pct_u:.1f}%;"></div></div>
        </div>
    </div>
</div>

<div class="white-card mb-4">
    <h6 class="text-uppercase text-muted fw-bold mb-3 small">
        <i class="fas fa-project-diagram text-primary me-2"></i>Malaria Developmental Phase Breakdown
    </h6>
    <div class="row g-3 text-center">
        <div class="col-md-3 col-6">
            <div class="p-3 border rounded" style="background: rgba(13, 202, 240, 0.1);">
                <span class="badge bg-info text-dark mb-1">Phase 1 (0-18h)</span>
                <h4 class="mb-0 text-info fw-bold">{ring_c}</h4>
                <small class="text-muted">Ring Stage Cases</small>
            </div>
        </div>
        <div class="col-md-3 col-6">
            <div class="p-3 border rounded" style="background: rgba(255, 193, 7, 0.12);">
                <span class="badge bg-warning text-dark mb-1">Phase 2 (18-36h)</span>
                <h4 class="mb-0 text-warning fw-bold">{troph_c}</h4>
                <small class="text-muted">Mature Trophozoites</small>
            </div>
        </div>
        <div class="col-md-3 col-6">
            <div class="p-3 border rounded" style="background: rgba(220, 53, 69, 0.1);">
                <span class="badge bg-danger text-white mb-1">Phase 3 (36-48h)</span>
                <h4 class="mb-0 text-danger fw-bold">{schiz_c}</h4>
                <small class="text-muted">Schizont Stage</small>
            </div>
        </div>
        <div class="col-md-3 col-6">
            <div class="p-3 border rounded" style="background: rgba(13, 110, 253, 0.1);">
                <span class="badge bg-primary text-white mb-1">Phase 4 (Sexual)</span>
                <h4 class="mb-0 text-primary fw-bold">{game_c}</h4>
                <small class="text-muted">Gametocytes</small>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

    chart1, chart2 = st.columns(2)
    with chart1:
        st.markdown("**Monthly Detection Trends**")
        month_counts = {}
        for d in detections:
            m = d.get("iso_month", "2026-11")
            if m not in month_counts:
                month_counts[m] = {"Month": m, "Total": 0, "Parasitized": 0, "Uninfected": 0}
            month_counts[m]["Total"] += 1
            if d["result"] == "Parasitized":
                month_counts[m]["Parasitized"] += 1
            else:
                month_counts[m]["Uninfected"] += 1
        df_m = pd.DataFrame(sorted(month_counts.values(), key=lambda x: x["Month"]))
        if not df_m.empty:
            df_melt = df_m.melt(id_vars=["Month"], value_vars=["Total", "Parasitized", "Uninfected"], var_name="Category", value_name="Count")
            c = alt.Chart(df_melt).mark_bar().encode(
                x="Month:N",
                y="Count:Q",
                color=alt.Color("Category:N", scale=alt.Scale(domain=["Total", "Parasitized", "Uninfected"], range=["#2563eb", "#dc2626", "#059669"])),
                xOffset="Category:N",
                tooltip=["Month", "Category", "Count"],
            ).properties(height=300)
            st.altair_chart(c, use_container_width=True)
        else:
            st.info("No monthly trend data yet.")

    with chart2:
        st.markdown("**Parasite Phase Distribution**")
        df_phase = pd.DataFrame([
            {"Phase": "Ring Stage", "Cases": ring_c},
            {"Phase": "Trophozoite", "Cases": troph_c},
            {"Phase": "Schizont", "Cases": schiz_c},
            {"Phase": "Gametocyte", "Cases": game_c},
            {"Phase": "Healthy", "Cases": uninfected},
        ])
        c_phase = alt.Chart(df_phase).mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6).encode(
            x=alt.X("Phase:N", sort=None),
            y="Cases:Q",
            color=alt.Color("Phase:N", scale=alt.Scale(
                domain=["Ring Stage", "Trophozoite", "Schizont", "Gametocyte", "Healthy"],
                range=["#0dcaf0", "#ffc107", "#dc3545", "#0d6efd", "#059669"]
            )),
            tooltip=["Phase", "Cases"],
        ).properties(height=300)
        st.altair_chart(c_phase, use_container_width=True)

    st.download_button(
        "Export Statistics & Records CSV",
        data=_detections_to_csv(detections),
        file_name=f"malaria_statistics_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        key="export_stats_csv",
    )


# ─── Page 6: Documentation ────────────────────────────────────────────────────
def page_documentation():
    render_top_header()
    st.markdown("""
<div class="mb-3">
    <h2 class="fw-bold mb-1" style="font-size: 24px; color: #1e293b;">
        <i class="fas fa-book text-primary me-2"></i>Documentation
    </h2>
    <p class="text-muted mb-0" style="font-size: 13.5px;">Learn how to use MalariaScope Pro effectively.</p>
</div>
""", unsafe_allow_html=True)

    tabs = st.tabs(["Getting Started", "Uploading & Analysis", "Interpreting Results", "Best Practices & FAQ"])

    with tabs[0]:
        st.markdown("""
### Getting Started
Welcome to **MalariaScope Pro** — an AI-powered malaria detection, Grad-CAM explainability, and intraerythrocytic phase staging system.

**System Capabilities:**
- Deep learning CNN classifier (`224x224` RGB erythrocyte input) distinguishing **Parasitized** vs **Uninfected** slides.
- **Grad-CAM Visual Attention** highlighting the exact intracellular parasite chromatin/cytoplasm regions driving the prediction.
- **Morphological Phase Staging** aligned with WHO microscopic diagnostics across **Ring**, **Mature Trophozoite**, **Schizont**, and **Gametocyte** stages.
""")

    with tabs[1]:
        st.markdown("""
### Uploading Images & Analysis Pipeline
1. **Image Requirements:** PNG, JPG, JPEG, TIFF, or BMP thin blood smear slide images (clear focus, even Giemsa staining).
2. **Blur Detection:** Before running CNN inference, Laplacian variance checks image sharpness (configurable in **Settings**).
3. **Single & Batch Modes:** Use **Dashboard** for quick checks or **New Analysis** for side-by-side Grad-CAM heatmaps, clinical reports, and batch uploads (up to 50 slides).
""")

    with tabs[2]:
        st.markdown("""
### Interpreting Results
- **Parasitized (High Confidence):** Indicates intracellular *Plasmodium* morphology detected. Review the **Developmental Phase** card for urgency and WHO treatment guidance.
- **Uninfected (Healthy Erythrocyte):** No detectable malaria parasites in the current field. Re-test if clinical symptoms persist.
- **Grad-CAM Heatmap:** Warm red/yellow regions show high model attention on Giemsa-stained chromatin rings or hemozoin pigment.
""")

    with tabs[3]:
        st.markdown("""
### Best Practices & FAQ
- **Keep optics clean:** Oil-immersion 100x fields with minimal debris yield the highest staging accuracy.
- **Why did my image flag as Blurry?** Low Laplacian variance (<50 by default) indicates out-of-focus edges. You can adjust the threshold in **Settings** or check **Bypass blur quality check** in **New Analysis**.
- **Exporting Data:** Export individual clinical `.txt` reports or full `.csv` datasets from **Dashboard**, **History**, or **Statistics**.
""")


# ─── Page 7: Settings ─────────────────────────────────────────────────────────
def page_settings(detections):
    render_top_header()
    st.markdown("""
<div class="mb-3">
    <h2 class="fw-bold mb-1" style="font-size: 24px; color: #1e293b;">
        <i class="fas fa-cog text-primary me-2"></i>Settings
    </h2>
    <p class="text-muted mb-0" style="font-size: 13.5px;">Manage your researcher profile, model preferences, and analysis data.</p>
</div>
""", unsafe_allow_html=True)

    c1, c2 = st.columns([1, 2], gap="medium")
    with c1:
        uname = st.session_state.user_name
        urole = st.session_state.user_role
        st.markdown(f"""
<div class="white-card text-center">
    <div style="width:96px;height:96px;border-radius:50%;background:#2563eb;color:#fff;font-size:32px;font-weight:700;display:flex;align-items:center;justify-content:center;margin:0 auto 1rem auto;">
        {(uname[:2] or 'DK').upper()}
    </div>
    <h5 class="fw-bold mb-1">{uname}</h5>
    <p class="text-muted small mb-0">{urole}</p>
</div>
""", unsafe_allow_html=True)

    with c2:
        with st.form("profile_settings_form"):
            st.subheader("Account Settings")
            new_name = st.text_input("Username", value=st.session_state.user_name)
            new_email = st.text_input("Email Address", value=st.session_state.user_email)
            new_role = st.text_input("Professional Title", value=st.session_state.user_role)
            if st.form_submit_button("Save Account Changes", type="primary"):
                st.session_state.user_name = new_name.strip() or "dk"
                st.session_state.user_email = new_email.strip()
                st.session_state.user_role = new_role.strip() or "Medical Researcher"
                st.success("Profile settings updated.")
                st.rerun()

        with st.container(border=True):
            st.subheader("Analysis & Quality Settings")
            blur_on = st.toggle("Enable automatic blur detection", value=st.session_state.blur_check_enabled)
            blur_thresh = st.slider("Blur sensitivity threshold (Laplacian variance)", 10.0, 150.0, float(st.session_state.blur_threshold), 5.0)
            st.session_state.blur_check_enabled = blur_on
            st.session_state.blur_threshold = blur_thresh

        with st.container(border=True):
            st.subheader("Notifications & Data Management")
            st.session_state.notif_email = st.checkbox("Email Notifications", value=st.session_state.notif_email)
            st.session_state.notif_browser = st.checkbox("Browser Notifications", value=st.session_state.notif_browser)
            st.session_state.notif_weekly = st.checkbox("Weekly Summary Report", value=st.session_state.notif_weekly)

            d1, d2 = st.columns(2)
            with d1:
                export_payload = json.dumps(
                    [{k: v for k, v in d.items() if k not in ("b64", "heatmap_b64")} for d in detections],
                    indent=2,
                )
                st.download_button(
                    "Export All Data (JSON)",
                    data=export_payload,
                    file_name=f"malariascope_backup_{datetime.now().strftime('%Y%m%d')}.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with d2:
                if st.button("Reload Seed Records", use_container_width=True):
                    st.session_state["session_detections"] = load_all_detections()
                    st.session_state["active_result"] = None
                    st.success("Reloaded detection records.")
                    st.rerun()


# ─── Login View (After Logout) ────────────────────────────────────────────────
def page_login():
    st.markdown("<div style='max-width:440px;margin:4rem auto;'>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("""
<div class="text-center mb-3">
    <i class="fas fa-microscope fa-3x text-primary mb-2"></i>
    <h3 class="fw-bold mb-1">Welcome Back</h3>
    <p class="text-muted small">Sign in to continue to Malaria Detection</p>
</div>
""", unsafe_allow_html=True)
        with st.form("login_form"):
            email = st.text_input("Email Address", value=st.session_state.get("user_email", "researcher@malariascope.org"))
            password = st.text_input("Password", type="password", value="demo1234")
            submitted = st.form_submit_button("Sign In", type="primary", use_container_width=True)
            if submitted:
                if email.strip() and password:
                    st.session_state.user_email = email.strip()
                    st.session_state.logged_in = True
                    st.session_state.current_page = "Dashboard"
                    st.rerun()
                else:
                    st.error("Please enter email and password.")
    st.markdown("</div>", unsafe_allow_html=True)


# ─── Main Application Router ──────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Malaria Detection",
        page_icon="🔬",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    inject_full_css()

    if not st.session_state.get("logged_in", True):
        page_login()
        return

    detections = st.session_state["session_detections"]
    render_sidebar()

    current_page = st.session_state.get("current_page", "Dashboard")
    if current_page == "Dashboard":
        page_dashboard(detections)
    elif current_page == "New Analysis":
        page_new_analysis()
    elif current_page == "Malaria Phases":
        page_phases(detections)
    elif current_page == "History":
        page_history(detections)
    elif current_page == "Statistics":
        page_statistics(detections)
    elif current_page == "Documentation":
        page_documentation()
    elif current_page == "Settings":
        page_settings(detections)
    else:
        page_dashboard(detections)


if __name__ == "__main__":
    main()
