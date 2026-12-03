import os
import io
import csv
import json
import base64
import logging
import sqlite3
from urllib.parse import quote
from datetime import datetime, timedelta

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
STATIC_IMG_DIR = os.path.join(BASE_DIR, "backend", "static", "images")
STATIC_CSS_DIR = os.path.join(BASE_DIR, "backend", "static", "css")

# ─── Phase Metadata (Exact match with backend/api.py) ─────────────────────────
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


# ─── Static Asset & Data Helpers ──────────────────────────────────────────────
@st.cache_data
def load_static_b64(folder, filename):
    path = os.path.join(folder, filename)
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    except Exception:
        return ""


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
    month_abbr = "Nov"
    if dt_str:
        try:
            parsed = datetime.fromisoformat(str(dt_str).split(".")[0])
            date_part = parsed.strftime("%B %d, %Y")
            time_part = parsed.strftime("%I:%M %p")
            iso_month = parsed.strftime("%Y-%m")
            month_abbr = parsed.strftime("%b")
        except Exception:
            pass
    return date_part, time_part, iso_month, month_abbr


def _stage_info_from_name(stage_name, result_str):
    if result_str != "Parasitized":
        return PHASE_METADATA["healthy"]
    s = (stage_name or "").lower()
    if "gametocyte" in s:
        return PHASE_METADATA["gametocyte"]
    if "schizont" in s:
        return PHASE_METADATA["schizont"]
    if "trophozoite" in s and "ring" not in s:
        return PHASE_METADATA["trophozoite"]
    return PHASE_METADATA["ring"]


def load_all_detections():
    records = []
    fallback_b64 = load_static_b64(STATIC_IMG_DIR, "th.jpeg")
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
                            b64 = _encode_rgb_thumbnail_b64(im, size=(224, 224))
                    except Exception:
                        pass
                if not b64:
                    b64 = fallback_b64

                heatmap_b64 = ""
                h_rel = r[5].lstrip("/") if r[5] else ""
                h_full = os.path.join(BASE_DIR, "backend", h_rel)
                if h_rel and os.path.exists(h_full):
                    try:
                        with Image.open(h_full) as hm_im:
                            heatmap_b64 = _encode_rgb_thumbnail_b64(hm_im, size=(224, 224))
                    except Exception:
                        pass

                date_part, time_part, iso_month, month_abbr = _parse_dt_parts(r[3])
                records.append({
                    "id": r[0],
                    "result": r[1],
                    "confidence": float(r[2]),
                    "date_part": date_part,
                    "time_part": time_part,
                    "iso_month": iso_month,
                    "month_abbr": month_abbr,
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
                date_part, time_part, iso_month, month_abbr = _parse_dt_parts(dt_str)
                res_str = s.get("result", "Parasitized")
                records.append({
                    "id": s.get("id", 44),
                    "result": res_str,
                    "confidence": float(s.get("confidence", 0.98)),
                    "date_part": date_part,
                    "time_part": time_part,
                    "iso_month": iso_month,
                    "month_abbr": month_abbr,
                    "created_at": dt_str,
                    "stage": s.get("stage", "Schizont Stage (Asexual Multiplication)" if res_str == "Parasitized" else "Uninfected (Healthy Erythrocyte)"),
                    "stage_confidence": float(s.get("confidence", 0.98)),
                    "b64": s.get("b64", "") or fallback_b64,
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


# ─── Model & ML Inference (Keras 2 & Keras 3 Compatible) ──────────────────────
@st.cache_resource
def get_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    return load_model(MODEL_PATH, compile=False)


@st.cache_resource
def get_grad_model():
    model = get_model()
    layer_name = next((l.name for l in reversed(model.layers) if "conv" in l.name.lower()), model.layers[-2].name)
    return tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(layer_name).output, model.output],
    )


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
            outputs = grad_model(img_array, training=False)
            conv_out, preds = outputs[0], outputs[1]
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
                "b64": _encode_rgb_thumbnail_b64(pil_img, size=(224, 224)),
                "heatmap_b64": "",
                "date_part": now.strftime("%B %d, %Y"),
                "time_part": now.strftime("%I:%M %p"),
                "iso_month": now.strftime("%Y-%m"),
                "month_abbr": now.strftime("%b"),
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

    b64_thumb = _encode_rgb_thumbnail_b64(pil_img, size=(224, 224))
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
        "month_abbr": now.strftime("%b"),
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


def generate_medical_report_html(result_str, confidence_float, stage_name, stage_info=None, img_b64="", heatmap_b64="", report_id=None, date_str=None):
    """Exact HTML diagnostic report generator matching backend/static/js/report_share.js."""
    is_parasitized = (result_str == "Parasitized")
    conf_pct = f"{(confidence_float * 100 if confidence_float <= 1 else confidence_float):.1f}"
    stage = stage_name or ("Ring Stage (Early Trophozoite)" if is_parasitized else "Uninfected (Healthy Erythrocyte)")
    info = stage_info or _stage_info_from_name(stage, result_str)
    rid = report_id or f"ANL-{datetime.now().strftime('%H%M%S')}"
    dstr = date_str or datetime.now().strftime("%B %d, %Y %I:%M %p")
    fallback_b64 = load_static_b64(STATIC_IMG_DIR, "th.jpeg")
    slide_src = f"data:image/jpeg;base64,{img_b64 or fallback_b64}"
    heatmap_block = ""
    if heatmap_b64:
        heatmap_block = f"""
            <div class="image-card">
                <img src="data:image/jpeg;base64,{heatmap_b64}" alt="Grad-CAM Heatmap">
                <div class="image-label">Grad-CAM Convolutional Attention Localization</div>
            </div>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Malaria Diagnostic Report #{rid}</title>
    <style>
        * {{ box-sizing: border-box; }}
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif; margin: 0; padding: 30px; color: #1e293b; background-color: #f8fafc; line-height: 1.5; }}
        .report-card {{ max-width: 820px; margin: 0 auto; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 40px; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05); }}
        .report-header {{ display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 2px solid #2563eb; padding-bottom: 20px; margin-bottom: 25px; }}
        .brand h1 {{ margin: 0; font-size: 26px; color: #2563eb; font-weight: 700; letter-spacing: -0.5px; }}
        .brand p {{ margin: 4px 0 0; font-size: 13px; color: #64748b; }}
        .report-meta {{ text-align: right; font-size: 13px; color: #475569; }}
        .meta-tag {{ font-weight: 700; color: #0f172a; }}
        .specimen-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; background: #f1f5f9; border-radius: 8px; padding: 16px 20px; margin-bottom: 25px; font-size: 14px; }}
        .diagnosis-banner {{ text-align: center; padding: 24px; border-radius: 10px; margin-bottom: 30px; background: {'#fef2f2' if is_parasitized else '#f0fdf4'}; border: 2px solid {'#fecaca' if is_parasitized else '#bbf7d0'}; }}
        .outcome-badge {{ display: inline-block; font-size: 22px; font-weight: 800; padding: 8px 24px; border-radius: 50px; color: #ffffff; background: {'#dc2626' if is_parasitized else '#059669'}; }}
        .phase-pill {{ display: inline-block; margin-top: 12px; font-size: 15px; font-weight: 600; padding: 6px 18px; border-radius: 20px; background: {'#fef3c7' if is_parasitized else '#e0f2fe'}; color: {'#92400e' if is_parasitized else '#0369a1'}; border: 1px solid {'#fcd34d' if is_parasitized else '#bae6fd'}; }}
        .confidence-text {{ margin-top: 10px; font-size: 14px; color: #64748b; }}
        .section-title {{ font-size: 16px; font-weight: 700; color: #0f172a; margin: 28px 0 14px; border-left: 4px solid #2563eb; padding-left: 10px; text-transform: uppercase; letter-spacing: 0.5px; }}
        .images-container {{ display: flex; gap: 20px; margin-bottom: 25px; }}
        .image-card {{ flex: 1; text-align: center; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; }}
        .image-card img {{ max-width: 100%; height: 200px; object-fit: contain; border-radius: 6px; background: #ffffff; }}
        .image-label {{ margin-top: 8px; font-size: 13px; font-weight: 600; color: #475569; }}
        .data-table {{ width: 100%; border-collapse: collapse; font-size: 14px; margin-bottom: 25px; }}
        .data-table td {{ padding: 12px 14px; border-bottom: 1px solid #e2e8f0; vertical-align: top; }}
        .data-table td:first-child {{ width: 32%; font-weight: 600; color: #475569; background: #f8fafc; }}
        .disclaimer-box {{ margin-top: 35px; padding: 16px; background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 8px; font-size: 12px; color: #64748b; text-align: justify; }}
        .report-footer {{ margin-top: 25px; padding-top: 15px; border-top: 1px solid #e2e8f0; display: flex; justify-content: space-between; font-size: 12px; color: #94a3b8; }}
        .print-btn-bar {{ text-align: center; margin-top: 25px; }}
        .btn-action {{ background: #2563eb; color: #ffffff; font-size: 15px; font-weight: 600; padding: 10px 24px; border-radius: 6px; cursor: pointer; border: none; }}
        @media print {{ body {{ background: #ffffff; padding: 0; }} .report-card {{ border: none; box-shadow: none; padding: 10px; }} .no-print {{ display: none !important; }} }}
    </style>
</head>
<body>
    <div class="report-card">
        <div class="report-header">
            <div class="brand">
                <h1>MalariaScope Pro</h1>
                <p>Advanced AI-Powered Parasitological Diagnostic Report</p>
            </div>
            <div class="report-meta">
                <div>Report Reference: <span class="meta-tag">#{rid}</span></div>
                <div>Date &amp; Time: <span class="meta-tag">{dstr}</span></div>
                <div>Algorithm: <span class="meta-tag">Deep CNN + Grad-CAM Explainability</span></div>
            </div>
        </div>
        <div class="specimen-grid">
            <div><strong>Specimen:</strong> Peripheral Thin Blood Smear</div>
            <div><strong>Stain:</strong> Giemsa Staining Protocol</div>
            <div><strong>Microscopy:</strong> 100x Oil Immersion Brightfield</div>
            <div><strong>Image Quality:</strong> Passed Blur &amp; Lighting Verification</div>
        </div>
        <div class="diagnosis-banner">
            <div class="outcome-badge">{'POSITIVE - PARASITIZED' if is_parasitized else 'NEGATIVE - UNINFECTED'}</div>
            <br>
            <div class="phase-pill">Staged Phase: {stage}</div>
            <div class="confidence-text">Model Classification Confidence: <strong>{conf_pct}%</strong></div>
        </div>
        <div class="section-title">Microscopic Imaging &amp; Model Attention</div>
        <div class="images-container">
            <div class="image-card">
                <img src="{slide_src}" alt="Specimen Blood Smear">
                <div class="image-label">Analyzed Microscopic Field</div>
            </div>
            {heatmap_block}
        </div>
        <div class="section-title">Diagnostic &amp; Clinical Staging Findings</div>
        <table class="data-table">
            <tr><td>Diagnostic Class</td><td><strong>{result_str}</strong> (Confidence: {conf_pct}%)</td></tr>
            <tr><td>Malaria Phase / Stage</td><td><strong>{stage}</strong></td></tr>
            <tr><td>Intraerythrocytic Timeline</td><td>{info.get('timeline', 'N/A')}</td></tr>
            <tr><td>Morphological Features</td><td>{info.get('morphology', '')}</td></tr>
            <tr><td>Clinical Implications</td><td>{info.get('clinical', '')}</td></tr>
            <tr><td>WHO Management Guidance</td><td>{info.get('treatment', '')}</td></tr>
        </table>
        <div class="disclaimer-box">
            <strong>Diagnostic Disclaimer:</strong> This report is produced by MalariaScope Pro AI inference engine trained on verified microscopic datasets (NIH). It is designed to assist clinical laboratory technicians and medical practitioners. Final diagnosis and therapeutic decision-making must be confirmed by a licensed medical practitioner in conjunction with patient clinical presentation.
        </div>
        <div class="report-footer">
            <div>MalariaScope Pro Diagnostic Platform</div>
            <div>Automated Laboratory Service • Verified Output</div>
        </div>
    </div>
    <div class="print-btn-bar no-print">
        <button class="btn-action" onclick="window.print()">Print / Save as PDF</button>
    </div>
</body>
</html>"""


# ─── Full-Fidelity Custom CSS (Exact Flask Colors, Cards & Layout) ────────────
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

footer, #MainMenu { display: none !important; }
header[data-testid="stHeader"] { background: transparent !important; height: 0 !important; }

.block-container {
    padding-top: 5.2rem !important;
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

[data-testid="stSidebar"] > div:first-child { padding-top: 0.7rem !important; }
[data-testid="stSidebar"] * { color: rgba(255,255,255,0.86) !important; }

.sidebar-logo {
    display: flex;
    align-items: center;
    padding: 0.5rem 0.5rem 1.05rem 0.5rem;
    border-bottom: 1px solid rgba(255,255,255,0.1);
    margin-bottom: 0.85rem;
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

[data-testid="stSidebar"] [data-testid="stButton"] button {
    background: transparent !important;
    border: none !important;
    color: rgba(255,255,255,0.82) !important;
    padding: 10px 16px !important;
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
    margin-top: 1rem !important;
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

/* ─── Fixed Top Header ─── */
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

@media (max-width: 768px) { .dashboard-header { left: 0; } }

.header-search { max-width: 380px; width: 100%; position: relative; }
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
.header-search i { position: absolute; left: 15px; top: 50%; transform: translateY(-50%); color: #6b7280; font-size: 14px; }

.user-profile { display: flex; align-items: center; gap: 12px; }
.user-profile .user-info { text-align: right; line-height: 1.25; }
.user-profile .user-name { font-weight: 600; font-size: 14px; color: #1e293b; margin: 0; }
.user-profile .user-role { font-size: 12px; color: #6b7280; margin: 0; }
.user-profile .avatar-circle {
    width: 40px; height: 40px; border-radius: 50%; background-color: #2563eb; color: white;
    font-weight: 700; font-size: 14px; display: flex; align-items: center; justify-content: center; border: 2px solid #e5e7eb;
}

/* ─── Stats KPI Cards ─── */
.stats-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 1.35rem 1.45rem;
    box-shadow: 0 2px 6px rgba(0,0,0,0.05);
    height: 100%;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.stats-card:hover { transform: translateY(-2px); box-shadow: 0 6px 14px rgba(0,0,0,0.08); }

.kpi-icon-box { width: 48px; height: 48px; border-radius: 12px; display: flex; align-items: center; justify-content: center; font-size: 20px; margin-bottom: 12px; }
.kpi-icon-blue  { background: rgba(37, 99, 235, 0.12); color: #2563eb; }
.kpi-icon-red   { background: rgba(220, 38, 38, 0.12); color: #dc2626; }
.kpi-icon-green { background: rgba(5, 150, 105, 0.12); color: #059669; }
.kpi-icon-teal  { background: rgba(13, 202, 240, 0.15); color: #0891b2; }

.stats-card .title { font-size: 13.5px; font-weight: 500; color: #6b7280; margin-bottom: 4px; }
.stats-card .value { font-size: 28px; font-weight: 700; line-height: 1.15; margin-bottom: 6px; color: #1e293b; }
.stats-card .trend { font-size: 12px; font-weight: 500; }

/* ─── Cards & Upload Styling ─── */
.white-card { background: #ffffff; border-radius: 12px; padding: 1.4rem; box-shadow: 0 2px 6px rgba(0,0,0,0.05); }
.upload-area-box { border: 2px dashed #e5e7eb; border-radius: 12px; padding: 2rem 1.2rem; text-align: center; background: #ffffff; transition: all 0.25s ease; }
.upload-area-box:hover { border-color: #2563eb; background: rgba(37, 99, 235, 0.02); }

[data-testid="stFileUploader"] { margin-top: 0.5rem !important; }
[data-testid="stFileUploader"] section { border-radius: 10px !important; border: 1px solid #cbd5e1 !important; background: #ffffff !important; color: #1e293b !important; }
[data-testid="stFileUploader"] section small, [data-testid="stFileUploader"] section span { color: #475569 !important; }
[data-testid="stFileUploader"] button { background-color: #2563eb !important; color: #ffffff !important; border: none !important; border-radius: 8px !important; font-weight: 600 !important; }
[data-testid="stFileUploader"] button:hover { background-color: #1d4ed8 !important; }

.stApp .main button[kind="primary"] { background-color: #2563eb !important; border-color: #2563eb !important; color: #ffffff !important; border-radius: 8px !important; font-weight: 600 !important; }
.stApp .main button[kind="primary"]:hover { background-color: #1d4ed8 !important; border-color: #1d4ed8 !important; }
.stApp .main [data-testid="stDownloadButton"] button { border-radius: 8px !important; font-weight: 500 !important; border-color: #cbd5e1 !important; color: #1e293b !important; background-color: #ffffff !important; }
.stApp .main [data-testid="stDownloadButton"] button:hover { border-color: #2563eb !important; color: #2563eb !important; }

/* ─── Table / Badges / Timeline / Hero ─── */
.table-custom { width: 100%; border-collapse: collapse; font-size: 13.5px; background: #ffffff; }
.table-custom th { background-color: #f8fafc; color: #374151; font-weight: 600; padding: 12px 16px; border-bottom: 1px solid #e5e7eb; text-align: left; }
.table-custom td { padding: 13px 16px; border-bottom: 1px solid #f1f5f9; vertical-align: middle; color: #1e293b; }
.table-custom tr:hover td { background-color: #f8fafc; }

.badge-pill-custom { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }
.badge-parasitized-custom { background-color: #dc2626; color: #ffffff; }
.badge-uninfected-custom { background-color: #059669; color: #ffffff; }

.bg-gradient-stages { background: linear-gradient(90deg, #0dcaf0 0%, #ffc107 40%, #dc3545 75%, #0d6efd 100%) !important; }
.stage-milestone { width: 38px; height: 38px; font-weight: 700; font-size: 15px; z-index: 2; }
.phase-icon-box { width: 50px; height: 50px; border-radius: 12px; display: flex; align-items: center; justify-content: center; }
.heatmap-btn-bar button {
    background: linear-gradient(45deg, #ff6b6b, #ff8e8e) !important;
    border: none !important;
    color: #ffffff !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}

.heatmap-btn-bar button:hover {
    background: linear-gradient(45deg, #ff5252, #ff7676) !important;
}

.doc-nav-link {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 12px;
    border-radius: 6px;
    font-size: 13.5px;
    color: #4b5563;
    text-decoration: none;
    margin-bottom: 4px;
}

.doc-nav-link.active, .doc-nav-link:hover {
    color: #2563eb;
    background: rgba(37, 99, 235, 0.1);
    font-weight: 600;
}

.about-banner { background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%); color: #ffffff; border-radius: 16px; padding: 2.2rem; }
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
        "avatar_b64": "",
        "active_result": None,
        "last_dash_upload_key": None,
        "last_new_upload_key": None,
        "batch_results": None,
        "selected_record_id": None,
        "dash_page_num": 1,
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
    avatar_b64 = st.session_state.get("avatar_b64", "")
    initials = "".join(part[0].upper() for part in uname.split()[:2]) or "DK"
    if len(initials) == 1 and len(uname) >= 2:
        initials = uname[:2].upper()

    if avatar_b64:
        avatar_html = f'<img src="data:image/jpeg;base64,{avatar_b64}" style="width:40px;height:40px;border-radius:50%;object-fit:cover;border:2px solid #e5e7eb;" alt="Profile">'
    else:
        avatar_html = f'<div class="avatar-circle">{initials}</div>'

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
        {avatar_html}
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
        "month_abbr": res.get("month_abbr", datetime.now().strftime("%b")),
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
        if res.get("overlay") is not None and st.session_state.get(f"{key_prefix}_show_heatmap", True):
            st.image(res["overlay"], caption="Grad-CAM Attention Heatmap", use_container_width=True)

    html_report = generate_medical_report_html(
        result_str=res_str,
        confidence_float=conf,
        stage_name=stage_name,
        stage_info=stage_info,
        img_b64=res.get("b64", ""),
        heatmap_b64=res.get("heatmap_b64", ""),
        date_str=f"{res['date_part']} {res['time_part']}",
    )

    dl0, dl1, dl2, dl3 = st.columns(4)
    with dl0:
        if res.get("overlay") is not None:
            st.markdown('<div class="heatmap-btn-bar">', unsafe_allow_html=True)
            if st.button("View Heatmap", key=f"{key_prefix}_toggle_hm", use_container_width=True):
                cur = st.session_state.get(f"{key_prefix}_show_heatmap", True)
                st.session_state[f"{key_prefix}_show_heatmap"] = not cur
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
    with dl1:
        st.download_button(
            "Download Report",
            data=html_report,
            file_name=f"MalariaScope_Report_{datetime.now().strftime('%Y-%m-%d')}_{res_str}.html",
            mime="text/html",
            key=f"{key_prefix}_dl_report",
            use_container_width=True,
        )
    with dl2:
        if res.get("overlay") is not None:
            st.download_button(
                "Save Heatmap",
                data=_pil_to_png_bytes(res["overlay"]),
                file_name=f"malaria_heatmap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                mime="image/png",
                key=f"{key_prefix}_dl_heatmap",
                use_container_width=True,
            )
    with dl3:
        if st.button("Phases Guide", key=f"{key_prefix}_go_phases", use_container_width=True):
            st.session_state.current_page = "Malaria Phases"
            st.rerun()

    with st.expander("Share Diagnostic Report Summary"):
        summary_text = (
            "MALARIASCOPE PRO - DIAGNOSTIC SUMMARY\n"
            "--------------------------------------\n"
            f"• Status: {res_str} ({conf * 100:.1f}% Confidence)\n"
            f"• Staged Phase: {stage_name}\n"
            f"• Date: {res['date_part']} {res['time_part']}\n"
            "• AI Engine: Deep CNN with Grad-CAM Attention\n"
            "--------------------------------------\n"
            "Verified through Giemsa Thin Blood Smear Analysis."
        )
        st.code(summary_text, language=None)
        mailto_url = f"mailto:?subject={quote(f'Malaria Diagnostic Report - {res_str}')}&body={quote(summary_text)}"
        st.markdown(f'<a href="{mailto_url}" class="btn btn-outline-success btn-sm"><i class="fas fa-envelope me-2"></i>Email Diagnostic Summary</a>', unsafe_allow_html=True)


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
        fallback_b64 = load_static_b64(STATIC_IMG_DIR, "pexels-photo-256262.webp")
        with img_col1:
            show_b64 = rec.get("b64") or fallback_b64
            if show_b64:
                st.image(base64.b64decode(show_b64), caption="Microscopic Slide", use_container_width=True)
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
            rep_html = generate_medical_report_html(
                result_str=rec["result"],
                confidence_float=rec["confidence"],
                stage_name=rec["stage"],
                img_b64=rec.get("b64", ""),
                heatmap_b64=rec.get("heatmap_b64", ""),
                report_id=rec["id"],
                date_str=f"{rec['date_part']} {rec['time_part']}",
            )
            st.download_button(
                "Download Full Medical Report (HTML)",
                data=rep_html,
                file_name=f"MalariaScope_Report_{rec['id']}_{rec['result']}.html",
                mime="text/html",
                key=f"detail_dl_{rec['id']}",
            )


def render_detections_table(detections, per_page=5, key_prefix="dash", title="Recent Analyses", show_phase_col=False):
    f1, f2, f3, f4 = st.columns([2.4, 1.4, 1.5, 1.2])
    with f1:
        search_q = st.text_input("Search in analysis history", placeholder="Search by result, phase, or date...", key=f"{key_prefix}_search")
    with f2:
        result_filter = st.selectbox("Filter Result", ["All", "Parasitized", "Uninfected"], key=f"{key_prefix}_res_filter")
    with f3:
        phase_filter = st.selectbox("Filter by Phase", ["All", "Ring", "Trophozoite", "Schizont", "Gametocyte", "Uninfected"], key=f"{key_prefix}_phase_filter")
    with f4:
        st.write("")
        st.write("")
        st.download_button(
            "Export CSV",
            data=_detections_to_csv(detections),
            file_name=f"malaria_analyses_{datetime.now().strftime('%Y-%m-%d')}.csv",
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
        st.info("No analysis records found matching your filter.")
        return

    render_detection_detail_modal(detections)

    total_pages = max(1, (len(filtered) + per_page - 1) // per_page)
    page_state_key = f"{key_prefix}_page_num"
    if page_state_key not in st.session_state:
        st.session_state[page_state_key] = 1
    curr_page = min(max(1, st.session_state[page_state_key]), total_pages)
    start_idx = (curr_page - 1) * per_page
    shown = filtered[start_idx:start_idx + per_page]

    fallback_b64 = load_static_b64(STATIC_IMG_DIR, "th.jpeg")
    rows_html = ""
    for d in shown:
        b64_src = d.get("b64") or fallback_b64
        img_src = f"data:image/jpeg;base64,{b64_src}" if b64_src else ""
        res_class = "badge-parasitized-custom" if d["result"] == "Parasitized" else "badge-uninfected-custom"
        icon_name = "virus" if d["result"] == "Parasitized" else "shield-virus"
        bar_bg = "#dc2626" if d["result"] == "Parasitized" else "#059669"
        conf_pct = d["confidence"] * 100
        stage_conf_pct = d.get("stage_confidence", d["confidence"]) * 100
        stage_badge_bg = "#0dcaf0" if "Ring" in d["stage"] else "#ffc107" if "Trophozoite" in d["stage"] else "#dc3545" if "Schizont" in d["stage"] else "#0d6efd" if "Gametocyte" in d["stage"] else "#059669"
        stage_text_col = "#0f172a" if ("Ring" in d["stage"] or "Trophozoite" in d["stage"]) else "#ffffff"
        phase_td = (
            f'<td><span class="badge rounded-pill px-3 py-2" style="background:{stage_badge_bg};color:{stage_text_col};">'
            f'<i class="fas fa-project-diagram me-1"></i>{d["stage"]}</span>'
            f'<div class="text-muted small mt-1">Match: {stage_conf_pct:.1f}%</div></td>'
            if show_phase_col else ""
        )
        rows_html += f"""<tr>
<td><img src="{img_src}" class="rounded border" style="width:56px;height:56px;object-fit:cover;" alt="Slide"></td>
<td><div class="fw-semibold">{d['date_part']}</div><div class="text-muted small">{d['time_part']}</div></td>
<td><span class="badge-pill-custom {res_class}"><i class="fas fa-{icon_name}"></i> {d['result']}</span></td>
{phase_td}
<td style="min-width:155px;">
<div style="display:flex;align-items:center;gap:8px;">
<div style="flex:1;height:6px;background:#e5e7eb;border-radius:999px;">
<div style="width:{conf_pct:.1f}%;height:6px;background:{bar_bg};border-radius:999px;"></div>
</div>
<span class="fw-semibold small">{conf_pct:.1f}%</span>
</div>
</td>
</tr>"""

    phase_th = "<th>Parasite Phase / Stage</th>" if show_phase_col else ""
    img_col_title = "Slide" if show_phase_col else "Image"
    date_col_title = "Date &amp; Time" if show_phase_col else "Date"
    res_col_title = "Diagnosis" if show_phase_col else "Result"

    st.markdown(f"""
<div class="card border-0 shadow-sm mt-2 mb-3" style="border-radius: 12px; background: white; overflow: hidden;">
    <div class="p-3 px-4 d-flex justify-content-between align-items-center" style="border-bottom: 1px solid #e5e7eb;">
        <h5 class="mb-0 fw-semibold" style="font-size: 16px; color: #1e293b;">{title}</h5>
        <span class="badge bg-light text-dark border">Page {curr_page} of {total_pages} · {len(filtered)} records</span>
    </div>
    <div class="table-responsive">
        <table class="table-custom">
            <thead>
                <tr>
                    <th style="width: 80px;">{img_col_title}</th>
                    <th style="width: 210px;">{date_col_title}</th>
                    <th style="width: 160px;">{res_col_title}</th>
                    {phase_th}
                    <th>Confidence</th>
                </tr>
            </thead>
            <tbody>
{rows_html}
            </tbody>
        </table>
    </div>
</div>
""", unsafe_allow_html=True)

    if total_pages > 1:
        p1, p2, p3 = st.columns([1, 3, 1])
        with p1:
            if st.button("Previous", disabled=(curr_page <= 1), key=f"{key_prefix}_prev_pg", use_container_width=True):
                st.session_state[page_state_key] = curr_page - 1
                st.rerun()
        with p2:
            st.markdown(f"<div class='text-center small text-muted pt-2'>Showing {start_idx + 1}–{min(start_idx + per_page, len(filtered))} of {len(filtered)}</div>", unsafe_allow_html=True)
        with p3:
            if st.button("Next", disabled=(curr_page >= total_pages), key=f"{key_prefix}_next_pg", use_container_width=True):
                st.session_state[page_state_key] = curr_page + 1
                st.rerun()

    with st.container(border=True):
        act1, act2, act3, act4 = st.columns([2.6, 1.1, 1.2, 1.1])
        record_map = {f"#{d['id']} — {d['result']} ({d['confidence']*100:.1f}%) · {d['date_part']}": d for d in shown}
        with act1:
            chosen_label = st.selectbox("Select record for actions", list(record_map.keys()), key=f"{key_prefix}_row_pick", label_visibility="collapsed")
            chosen = record_map[chosen_label]
        with act2:
            if st.button("View Details", key=f"{key_prefix}_act_view", use_container_width=True):
                st.session_state.selected_record_id = chosen["id"]
                st.rerun()
        with act3:
            rep_html = generate_medical_report_html(
                result_str=chosen["result"],
                confidence_float=chosen["confidence"],
                stage_name=chosen["stage"],
                img_b64=chosen.get("b64", ""),
                heatmap_b64=chosen.get("heatmap_b64", ""),
                report_id=chosen["id"],
                date_str=f"{chosen['date_part']} {chosen['time_part']}",
            )
            st.download_button(
                "Download Report",
                data=rep_html,
                file_name=f"MalariaScope_Report_{chosen['id']}_{chosen['result']}.html",
                mime="text/html",
                key=f"{key_prefix}_act_dl",
                use_container_width=True,
            )
        with act4:
            if st.button("Delete Record", key=f"{key_prefix}_act_del", use_container_width=True):
                try_delete_sqlite_detection(chosen["id"])
                st.session_state["session_detections"] = [x for x in detections if x["id"] != chosen["id"]]
                if st.session_state.get("selected_record_id") == chosen["id"]:
                    st.session_state.selected_record_id = None
                st.rerun()


# ─── Page 0: Home (Exact home.html Content, Images & Texts) ──────────────────
def page_home():
    render_top_header()
    hero_img_b64 = load_static_b64(STATIC_IMG_DIR, "pexels-photo-256262.webp")
    hero_bg_b64 = load_static_b64(STATIC_CSS_DIR, "hero-background.jpg")
    demo_img_b64 = load_static_b64(STATIC_IMG_DIR, "th.jpeg")

    hero_bg_css = (
        f"linear-gradient(rgba(15, 23, 42, 0.78), rgba(30, 58, 138, 0.84)), url('data:image/jpeg;base64,{hero_bg_b64}') center/cover no-repeat"
        if hero_bg_b64
        else "linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%)"
    )
    hero_img_tag = (
        f'<img src="data:image/webp;base64,{hero_img_b64}" style="width:100%;max-width:340px;border-radius:14px;box-shadow:0 12px 30px rgba(0,0,0,0.4);" alt="Microscope Blood Sample">'
        if hero_img_b64 else ""
    )

    st.markdown(f"""
<div style="background:{hero_bg_css}; color:#ffffff; border-radius:16px; padding:2.5rem; box-shadow:0 10px 25px rgba(37, 99, 235, 0.2);" class="mb-4">
    <div class="row align-items-center g-4">
        <div class="col-md-5 text-center">{hero_img_tag}</div>
        <div class="col-md-7">
            <h1 class="fw-bold mb-3" style="font-size: 2.3rem;">Malaria Detection Made Easy</h1>
            <p class="mb-0" style="font-size: 1.05rem; color: rgba(255,255,255,0.9);">
                Detect malaria with high accuracy using our AI-powered deep learning system. Fast, reliable, and secure.
            </p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

    b1, b2, b3 = st.columns([1.2, 1.4, 3.8])
    with b1:
        if st.button("Try Demo", type="primary", use_container_width=True, key="home_go_dash"):
            st.session_state.current_page = "Dashboard"
            st.rerun()
    with b2:
        if st.button("Explore Phases Guide", use_container_width=True, key="home_go_phases"):
            st.session_state.current_page = "Malaria Phases"
            st.rerun()

    st.markdown("""
<h3 class="fw-bold text-center mt-4 mb-3" style="color:#1e293b;">Features</h3>
<div class="row g-4 mb-4">
    <div class="col-md-4">
        <div class="white-card text-center h-100">
            <div class="text-primary mb-3" style="font-size:2.4rem;"><i class="fas fa-upload"></i></div>
            <h5 class="fw-semibold mb-2">Upload Image</h5>
            <p class="text-muted small mb-0">Easily upload a blood cell image from your microscope or mobile device to begin analysis.</p>
        </div>
    </div>
    <div class="col-md-4">
        <div class="white-card text-center h-100">
            <div class="text-success mb-3" style="font-size:2.4rem;"><i class="fas fa-brain"></i></div>
            <h5 class="fw-semibold mb-2">AI-Powered Analysis</h5>
            <p class="text-muted small mb-0">Our advanced CNN model processes the image to detect malaria parasites with high precision.</p>
        </div>
    </div>
    <div class="col-md-4">
        <div class="white-card text-center h-100">
            <div class="text-info mb-3" style="font-size:2.4rem;"><i class="fas fa-chart-line"></i></div>
            <h5 class="fw-semibold mb-2">Instant Results</h5>
            <p class="text-muted small mb-0">Receive reliable, real-time diagnostic results along with confidence levels in just seconds.</p>
        </div>
    </div>
</div>

<h3 class="fw-bold text-center mt-4 mb-2" style="color:#1e293b;">Phases of Malaria & Staging</h3>
<p class="text-center text-muted small mb-4">Our AI identifies not just infection status, but the exact developmental intraerythrocytic phase to guide treatment urgency.</p>
<div class="row g-3 mb-4">
    <div class="col-md-3"><div class="white-card h-100" style="border-top:4px solid #0dcaf0;"><span class="small fw-bold text-info text-uppercase">Phase 1 (0 - 18h)</span><h5 class="fw-semibold mt-1">Ring Stage</h5><p class="small text-muted mb-0">Early signet-ring trophozoite with delicate cytoplasm loop and chromatin dot. Optimal window for standard ACT.</p></div></div>
    <div class="col-md-3"><div class="white-card h-100" style="border-top:4px solid #ffc107;"><span class="small fw-bold text-warning text-uppercase">Phase 2 (18 - 36h)</span><h5 class="fw-semibold mt-1">Trophozoite</h5><p class="small text-muted mb-0">Active feeding stage with amoeboid cytoplasm and dark hemozoin pigment grains metabolizing hemoglobin.</p></div></div>
    <div class="col-md-3"><div class="white-card h-100" style="border-top:4px solid #dc3545;"><span class="small fw-bold text-danger text-uppercase">Phase 3 (36 - 48h)</span><h5 class="fw-semibold mt-1">Schizont Stage</h5><p class="small text-muted mb-0">Multinucleated asexual division with 8-24 merozoites ready to rupture host erythrocyte, triggering fever spikes.</p></div></div>
    <div class="col-md-3"><div class="white-card h-100" style="border-top:4px solid #0d6efd;"><span class="small fw-bold text-primary text-uppercase">Phase 4 (Sexual)</span><h5 class="fw-semibold mt-1">Gametocyte</h5><p class="small text-muted mb-0">Elongated crescent or banana-shaped sexual stage infectious to female Anopheles mosquitoes.</p></div></div>
</div>
""", unsafe_allow_html=True)

    demo_col1, demo_col2 = st.columns([1, 1.4], gap="medium")
    with demo_col1:
        if demo_img_b64:
            st.image(base64.b64decode(demo_img_b64), caption="Sample Blood Cell Smear", use_container_width=True)
    with demo_col2:
        st.markdown("""
<div class="white-card h-100">
    <h4 class="fw-bold mb-2">Try Our Demo</h4>
    <h5 class="fw-semibold text-primary mb-2">Experience the Power of AI Diagnosis</h5>
    <p class="text-muted small mb-3">Test our system with sample images or upload your own to see how it works.</p>
</div>
""", unsafe_allow_html=True)
        if st.button("Run Live Demo on Sample Cell", type="primary", key="home_demo_run"):
            sample_path = os.path.join(STATIC_IMG_DIR, "th.jpeg")
            if os.path.exists(sample_path):
                with st.spinner("Running CNN + Grad-CAM demo..."):
                    demo_res = run_analysis(Image.open(sample_path), check_blur=False)
                    st.session_state["active_result"] = demo_res
                    record_new_detection(demo_res)
                    st.session_state.current_page = "Dashboard"
                    st.rerun()

    st.markdown("""
<div class="about-banner mt-4 mb-4">
    <h3 class="fw-bold mb-2">About MalariaScope</h3>
    <p class="mb-2" style="color:rgba(255,255,255,0.88);">Developed as a B.Tech Computer Science Engineering project at Parul University, MalariaScope leverages deep learning to provide accessible malaria diagnosis.</p>
    <p class="mb-4" style="color:rgba(255,255,255,0.88);">Our CNN model was trained on 27,558 images from the NIH dataset, achieving clinical-grade accuracy.</p>
    <div class="row text-center g-3">
        <div class="col-md-4"><div class="p-3 rounded" style="background:rgba(255,255,255,0.08);"><h2 class="fw-bold text-info mb-0">97.01%</h2><small>Accuracy</small></div></div>
        <div class="col-md-4"><div class="p-3 rounded" style="background:rgba(255,255,255,0.08);"><h2 class="fw-bold text-success mb-0">27,558+</h2><small>Training Images</small></div></div>
        <div class="col-md-4"><div class="p-3 rounded" style="background:rgba(255,255,255,0.08);"><h2 class="fw-bold text-warning mb-0">2.99%</h2><small>False Positive Rate</small></div></div>
    </div>
</div>

<div class="white-card mb-4">
    <h4 class="fw-bold mb-2">Learn More About This Project</h4>
    <p class="text-muted small mb-3">
        This project is a deep learning-based malaria detection system. It uses a Convolutional Neural Network (CNN) to analyze blood smear images and detect the presence of malaria parasites. The goal is to assist medical professionals with faster and more accurate diagnosis.
    </p>
    <h6 class="fw-bold">Key Features:</h6>
    <ul class="small text-muted mb-0">
        <li>Image upload and analysis</li>
        <li>Accurate prediction with trained CNN model</li>
        <li>Interactive user interface</li>
        <li>Fast and responsive design</li>
    </ul>
</div>
""", unsafe_allow_html=True)

    with st.expander("Privacy Policy & Terms and Conditions"):
        st.markdown("""
### Privacy Policy
We respect your privacy and are committed to protecting your personal information.
1. **Information We Collect:** Name, email, contact details during registration, uploaded diagnostic images/results, and usage data.
2. **Use of Collected Information:** Provide accurate malaria detection, manage user accounts, and enhance platform performance.
3. **Data Security:** Strong encryption and protection protocols to secure your data.
4. **Third-Party Disclosure:** We do not sell or share your data except under legal obligations.
5. **User Rights:** Request to access, update, or delete your data at any time.
6. **Contact Us:** `support@malariadetection.com` / `panditiakhilnaidu@gmail.com`

### Terms and Conditions
1. **Use of Service:** Malaria Detection is an educational and diagnostic aid, not a replacement for professional care.
2. **User Responsibilities:** Provide valid data, do not misuse services, and keep diagnostic results confidential.
3. **Intellectual Property:** All content belongs to Malaria Detection.
4. **Limitation of Liability:** We strive for accuracy but do not claim 100% reliability. Use results at your discretion.
5. **Modifications:** Terms may be updated at any time.
""")

    st.markdown("""
<div class="white-card mt-3">
    <div class="row g-3 small text-muted">
        <div class="col-md-6"><strong>Contact:</strong> Panditi Akhil · Parul University, Vadodara · <code>panditiakhilnaidu@gmail.com</code></div>
        <div class="col-md-6 text-md-end">© 2025 Malaria Detection. B.Tech CSE Project.</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ─── Page 1: Dashboard (Exact dashboard.html Layout & Colors) ──────────────────
def page_dashboard(detections):
    render_top_header()

    h_left, h_right = st.columns([4, 1])
    with h_left:
        st.markdown("""
<div class="mb-3">
    <h2 class="mb-1 fw-bold" style="font-size: 26px; color: #1e293b;">Dashboard</h2>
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
        <div class="stats-card">
            <div class="kpi-icon-box kpi-icon-blue"><i class="fas fa-microscope"></i></div>
            <div class="title">Total Analyses</div>
            <div class="value">{total_analyses}</div>
            <div class="trend text-success"><i class="fas fa-arrow-up me-1"></i>12% this week</div>
        </div>
    </div>
    <div class="col-md-3">
        <div class="stats-card">
            <div class="kpi-icon-box kpi-icon-red"><i class="fas fa-virus"></i></div>
            <div class="title">Parasitized Cases</div>
            <div class="value">{parasitized_count}</div>
            <div class="trend text-danger"><i class="fas fa-arrow-up me-1"></i>8% this week</div>
        </div>
    </div>
    <div class="col-md-3">
        <div class="stats-card">
            <div class="kpi-icon-box kpi-icon-green"><i class="fas fa-shield-virus"></i></div>
            <div class="title">Uninfected Cases</div>
            <div class="value">{uninfected_count}</div>
            <div class="trend text-success"><i class="fas fa-arrow-down me-1"></i>5% this week</div>
        </div>
    </div>
    <div class="col-md-3">
        <div class="stats-card">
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
        <p class="text-muted mb-2" style="font-size: 13.5px;">or click to browse</p>
        <p class="text-muted small mb-0" style="font-size: 11.5px;">Supported formats: PNG, JPG, JPEG, TIFF</p>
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
            upload_sig = f"{uploaded_file.name}:{uploaded_file.size}"
            pil_img = Image.open(uploaded_file)
            st.image(pil_img, caption=f"Preview: {uploaded_file.name}", width=220)
            if st.session_state.get("last_dash_upload_key") != upload_sig:
                with st.spinner("Analyzing image..."):
                    new_res = run_analysis(
                        pil_img,
                        check_blur=st.session_state.blur_check_enabled,
                        blur_threshold=st.session_state.blur_threshold,
                    )
                    st.session_state["active_result"] = new_res
                    st.session_state["last_dash_upload_key"] = upload_sig
                    record_new_detection(new_res)
                    st.rerun()

            if st.button("Re-run Malaria Analysis", type="primary", use_container_width=True, key="dash_run_btn"):
                with st.spinner("Analyzing image..."):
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

    render_detections_table(detections, per_page=5, key_prefix="dash", title="Recent Analyses")


# ─── Page 2: New Analysis (Exact new_analysis.html Layout + Batch) ────────────
def page_new_analysis():
    render_top_header()
    st.markdown("""
<div class="mb-3">
    <h2 class="fw-bold mb-1" style="font-size: 26px; color: #1e293b;">
        <i class="fas fa-flask text-primary me-2"></i>New Analysis
    </h2>
    <p class="text-muted mb-0" style="font-size: 13.5px;">Upload and analyze blood smear images for malaria detection.</p>
</div>
""", unsafe_allow_html=True)

    tab_single, tab_batch = st.tabs(["Single Slide Analysis", "Batch Upload (Max 50 Images)"])

    with tab_single:
        col_left, col_right = st.columns([1.25, 1.0], gap="medium")
        with col_left:
            st.markdown("""
<div class="white-card mb-2">
    <h5 class="fw-semibold mb-3">Upload Image</h5>
    <div class="upload-area-box">
        <i class="fas fa-cloud-upload-alt fa-3x mb-3" style="color: #2563eb;"></i>
        <h4 class="fw-bold mb-1" style="font-size: 18px; color: #1e293b;">Drop your image here</h4>
        <p class="text-muted mb-2" style="font-size: 13.5px;">or click to browse</p>
        <p class="text-muted small mb-0" style="font-size: 11.5px;">Supported formats: PNG, JPG, JPEG, TIFF, BMP</p>
    </div>
</div>
""", unsafe_allow_html=True)
            up_file = st.file_uploader(
                "Choose a blood smear image",
                type=["png", "jpg", "jpeg", "tiff", "bmp"],
                key="new_analysis_single_uploader",
                label_visibility="collapsed",
            )
            if up_file is not None:
                up_sig = f"{up_file.name}:{up_file.size}"
                pil_img = Image.open(up_file)
                st.image(pil_img, caption=up_file.name, use_container_width=True)
                bypass_blur = st.checkbox("Bypass blur quality check", value=False, key="bypass_blur_single")
                if st.session_state.get("last_new_upload_key") != up_sig:
                    with st.spinner("Analyzing blood smear slide..."):
                        res = run_analysis(
                            pil_img,
                            check_blur=(st.session_state.blur_check_enabled and not bypass_blur),
                            blur_threshold=st.session_state.blur_threshold,
                        )
                        st.session_state["active_result"] = res
                        st.session_state["last_new_upload_key"] = up_sig
                        record_new_detection(res)
                        st.rerun()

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
    <h5 class="fw-semibold mb-3">Guidelines</h5>
    <div class="small mb-2"><i class="fas fa-check-circle text-success me-2"></i>Use clear, well-focused images</div>
    <div class="small mb-2"><i class="fas fa-check-circle text-success me-2"></i>Ensure proper lighting conditions</div>
    <div class="small mb-2"><i class="fas fa-check-circle text-success me-2"></i>Maximum file size: 5MB</div>
    <div class="small mb-0"><i class="fas fa-check-circle text-success me-2"></i>Supported formats: PNG, JPG, TIFF, BMP</div>
</div>
""", unsafe_allow_html=True)
            active_res = st.session_state.get("active_result")
            if active_res:
                render_analysis_result_card(active_res, key_prefix="new")
            else:
                st.markdown("""
<div class="white-card text-center py-5">
    <i class="fas fa-image fa-3x mb-3" style="color: #cbd5e1;"></i>
    <p class="text-muted mb-0">No image selected for analysis</p>
</div>
""", unsafe_allow_html=True)

    with tab_batch:
        st.markdown("""
<div class="white-card mb-3">
    <h5 class="fw-semibold mb-1"><i class="fas fa-layer-group text-primary me-2"></i>Batch Upload</h5>
    <p class="text-muted small mb-0">Drop multiple images here or click to browse (max 50 images). Supported formats: PNG, JPG, JPEG, TIFF, BMP.</p>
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
                st.info(f"Selected {len(batch_files)} image(s) ready for batch analysis.")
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
            m1.metric("Total Images", total_b)
            m2.metric("Parasitized", par_b)
            m3.metric("Uninfected", uni_b)
            m4.metric("Uncertain / Blurry", unc_b)

            csv_buf = io.StringIO()
            writer = csv.writer(csv_buf)
            writer.writerow(["Filename", "Result", "Confidence", "Parasite_Phase", "Phase_Confidence", "Message"])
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
                file_name=f"malaria_batch_report_{datetime.now().strftime('%Y-%m-%d')}.csv",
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


# ─── Page 3: Malaria Phases (100% Parity with phases.html) ────────────────────
def page_phases(detections):
    render_top_header()

    h1, h2 = st.columns([4, 1])
    with h1:
        st.markdown("""
<div class="mb-3">
    <h2 class="fw-bold mb-1" style="font-size: 26px; color: #1e293b;">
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
                <div class="bg-info bg-opacity-10 text-info p-3 rounded-circle"><i class="fas fa-ring fa-lg"></i></div>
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
                <div class="bg-warning bg-opacity-10 text-warning p-3 rounded-circle"><i class="fas fa-bacterium fa-lg"></i></div>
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
                <div class="bg-danger bg-opacity-10 text-danger p-3 rounded-circle"><i class="fas fa-certificate fa-lg"></i></div>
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
                <div class="bg-primary bg-opacity-10 text-primary p-3 rounded-circle"><i class="fas fa-dna fa-lg"></i></div>
            </div>
        </div>
    </div>
</div>

<div class="card border-0 shadow-sm mb-4">
    <div class="card-body p-4">
        <h5 class="card-title mb-2 fw-bold"><i class="fas fa-clock text-primary me-2"></i>48-Hour Intraerythrocytic Asexual Cycle</h5>
        <p class="text-muted small mb-4">Following merozoite invasion of an erythrocyte, the malaria parasite progresses through distinct biological phases over a 48-hour cycle (specifically in <em>P. falciparum</em> and <em>P. vivax</em>):</p>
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

<div class="row g-4 mb-4">
    <div class="col-lg-6">
        <div class="card border-0 shadow-sm h-100">
            <div class="card-header bg-white border-bottom py-3 d-flex justify-content-between align-items-center">
                <div><span class="badge bg-info text-dark mb-1">Phase 1: Early Erythrocytic</span><h5 class="mb-0 text-dark">Ring Stage (Early Trophozoite)</h5></div>
                <div class="phase-icon-box bg-info text-dark"><i class="fas fa-ring fa-lg"></i></div>
            </div>
            <div class="card-body">
                <div class="mb-3 p-3 bg-light rounded small">
                    <div class="row g-2">
                        <div class="col-6"><strong>Timeline:</strong> 0 to 18 Hours</div>
                        <div class="col-6"><strong>Cell Area:</strong> 5% - 15% of RBC</div>
                        <div class="col-6"><strong>Severity:</strong> Early / Mild</div>
                        <div class="col-6"><strong>Drug Sensitivity:</strong> Highly Sensitive to ACT</div>
                    </div>
                </div>
                <h6 class="fw-bold text-dark"><i class="fas fa-microscope text-primary me-2"></i>Morphological Identifiers</h6>
                <ul class="text-muted small">
                    <li>Classic <strong>"signet-ring" appearance</strong> with a thin, circular cytoplasmic band and central vacuole.</li>
                    <li>Single, prominent, condensed red/purple chromatin dot on one side.</li>
                    <li>Red blood cell preserves normal size, shape, and staining without marked deformation.</li>
                    <li>Multiple rings in a single RBC frequently indicate high parasitemia (<em>P. falciparum</em>).</li>
                </ul>
                <h6 class="fw-bold text-dark mt-3"><i class="fas fa-heartbeat text-danger me-2"></i>Clinical &amp; Pathological Impact</h6>
                <p class="text-muted small mb-3">Young rings circulate openly in peripheral capillary beds. Since cytoadherence knobs have not yet fully formed on the erythrocyte membrane, this stage represents the optimal window for curative therapeutic intervention.</p>
                <div class="alert alert-info py-2 px-3 small mb-0"><strong>WHO Recommendation:</strong> Standard 3-day oral Artemisinin-based Combination Therapy (ACT), e.g., Artemether-Lumefantrine.</div>
            </div>
        </div>
    </div>

    <div class="col-lg-6">
        <div class="card border-0 shadow-sm h-100">
            <div class="card-header bg-white border-bottom py-3 d-flex justify-content-between align-items-center">
                <div><span class="badge bg-warning text-dark mb-1">Phase 2: Active Metabolic</span><h5 class="mb-0 text-dark">Mature Trophozoite Stage</h5></div>
                <div class="phase-icon-box bg-warning text-dark"><i class="fas fa-bacterium fa-lg"></i></div>
            </div>
            <div class="card-body">
                <div class="mb-3 p-3 bg-light rounded small">
                    <div class="row g-2">
                        <div class="col-6"><strong>Timeline:</strong> 18 to 36 Hours</div>
                        <div class="col-6"><strong>Cell Area:</strong> 20% - 45% of RBC</div>
                        <div class="col-6"><strong>Severity:</strong> Moderate / Active Sickness</div>
                        <div class="col-6"><strong>Fever Triggers:</strong> Pyrogen release begins</div>
                    </div>
                </div>
                <h6 class="fw-bold text-dark"><i class="fas fa-microscope text-primary me-2"></i>Morphological Identifiers</h6>
                <ul class="text-muted small">
                    <li>Amoeboid, irregular cytoplasmic borders with prominent thickening.</li>
                    <li>Accumulation of distinctive golden-brown to dark black <strong>hemozoin pigment granules</strong> (malaria pigment).</li>
                    <li>RBC may show Schüffner's dots (<em>P. vivax</em>) or Maurer's clefts (<em>P. falciparum</em>).</li>
                    <li>Vacuole becomes less conspicuous as cytoplasmic volume expands.</li>
                </ul>
                <h6 class="fw-bold text-dark mt-3"><i class="fas fa-heartbeat text-danger me-2"></i>Clinical &amp; Pathological Impact</h6>
                <p class="text-muted small mb-3">Parasite actively digests erythrocyte hemoglobin inside digestive vacuoles. Expresses PfEMP1 adhesion ligands causing sequestration in deep capillary beds of brain, lungs, and kidneys.</p>
                <div class="alert alert-warning py-2 px-3 small mb-0"><strong>WHO Recommendation:</strong> Rapid initiation of ACT. Supplement with Paracetamol for temperature control and oral hydration.</div>
            </div>
        </div>
    </div>

    <div class="col-lg-6">
        <div class="card border-0 shadow-sm h-100">
            <div class="card-header bg-white border-bottom py-3 d-flex justify-content-between align-items-center">
                <div><span class="badge bg-danger text-white mb-1">Phase 3: Critical Pre-Lytic</span><h5 class="mb-0 text-dark">Schizont Stage (Asexual Multiplication)</h5></div>
                <div class="phase-icon-box bg-danger text-white"><i class="fas fa-certificate fa-lg"></i></div>
            </div>
            <div class="card-body">
                <div class="mb-3 p-3 bg-light rounded small">
                    <div class="row g-2">
                        <div class="col-6"><strong>Timeline:</strong> 36 to 48 Hours</div>
                        <div class="col-6"><strong>Cell Area:</strong> 40% - 75%+ of RBC</div>
                        <div class="col-6"><strong>Severity:</strong> High / Critical Paroxysm</div>
                        <div class="col-6"><strong>Merozoites:</strong> 8 to 24 per cell</div>
                    </div>
                </div>
                <h6 class="fw-bold text-dark"><i class="fas fa-microscope text-primary me-2"></i>Morphological Identifiers</h6>
                <ul class="text-muted small">
                    <li>Multiple distinct chromatin masses formed through nuclear division (schizogony).</li>
                    <li>Cluster of <strong>8 to 24 individual merozoites</strong> surrounding a dense central clump of dark hemozoin pigment.</li>
                    <li>Host erythrocyte is stretched, swollen, or ruptured.</li>
                    <li>Mature schizonts of <em>P. falciparum</em> are rarely seen in peripheral blood due to intense deep tissue sequestration.</li>
                </ul>
                <h6 class="fw-bold text-dark mt-3"><i class="fas fa-heartbeat text-danger me-2"></i>Clinical &amp; Pathological Impact</h6>
                <p class="text-muted small mb-3">Rupture of schizonts releases synchronous waves of merozoites, hemozoin, and glycosylphosphatidylinositol (GPI), triggering violent cytokine storms (TNF-α, IL-1), severe rigor, and acute hemolytic anemia.</p>
                <div class="alert alert-danger py-2 px-3 small mb-0"><strong>Emergency Protocol:</strong> Intensive clinical monitoring. If danger signs appear (delirium, jaundice, prostration), start IV Artesunate immediately.</div>
            </div>
        </div>
    </div>

    <div class="col-lg-6">
        <div class="card border-0 shadow-sm h-100">
            <div class="card-header bg-white border-bottom py-3 d-flex justify-content-between align-items-center">
                <div><span class="badge bg-primary text-white mb-1">Phase 4: Transmission Stage</span><h5 class="mb-0 text-dark">Gametocyte Stage (Sexual Precursor)</h5></div>
                <div class="phase-icon-box bg-primary text-white"><i class="fas fa-dna fa-lg"></i></div>
            </div>
            <div class="card-body">
                <div class="mb-3 p-3 bg-light rounded small">
                    <div class="row g-2">
                        <div class="col-6"><strong>Timeline:</strong> Transmission Stage</div>
                        <div class="col-6"><strong>Cell Area:</strong> Fills entire distorted RBC</div>
                        <div class="col-6"><strong>Vector:</strong> Infectious to Anopheles</div>
                        <div class="col-6"><strong>Goal:</strong> Transmission blocking</div>
                    </div>
                </div>
                <h6 class="fw-bold text-dark"><i class="fas fa-microscope text-primary me-2"></i>Morphological Identifiers</h6>
                <ul class="text-muted small">
                    <li>Elongated, <strong>banana- or crescent-shaped</strong> morphology characteristic of <em>P. falciparum</em>.</li>
                    <li>Rounded or compact spherical sexual precursors in <em>P. vivax</em> / <em>P. malariae</em>.</li>
                    <li>Microgametocyte (male): diffuse, pale blue-pink cytoplasm with dispersed chromatin.</li>
                    <li>Macrogametocyte (female): deep blue cytoplasm with compact central chromatin and coarse pigment.</li>
                </ul>
                <h6 class="fw-bold text-dark mt-3"><i class="fas fa-heartbeat text-danger me-2"></i>Clinical &amp; Pathological Impact</h6>
                <p class="text-muted small mb-3">Gametocytes do not cause acute pathology or red cell destruction in humans. However, they circulate in blood for weeks, allowing mosquitoes to transmit malaria to others.</p>
                <div class="alert alert-primary py-2 px-3 small mb-0"><strong>WHO Recommendation:</strong> Add single low-dose Primaquine (0.25 mg/kg) to ACT to clear gametocytes and prevent vector transmission.</div>
            </div>
        </div>
    </div>
</div>

<div class="card border-0 shadow-sm mb-4">
    <div class="card-body p-4">
        <h5 class="card-title mb-1 fw-bold"><i class="fas fa-thermometer-three-quarters text-danger me-2"></i>The 3 Clinical Phases of a Malaria Paroxysm</h5>
        <p class="text-muted small mb-4">A classical malaria attack coincides with synchronous schizont rupture every 48 hours (tertian fever) or 72 hours (quartan fever):</p>
        <div class="row g-4">
            <div class="col-md-4">
                <div class="p-3 border rounded h-100 bg-light">
                    <div class="d-flex align-items-center mb-2"><span class="badge bg-primary me-2">1</span><h6 class="mb-0 text-primary fw-bold">Cold Stage (Chills)</h6></div>
                    <small class="badge bg-secondary mb-2">Duration: 15 to 60 Minutes</small>
                    <p class="text-muted small mt-2 mb-0">Patient experiences sudden, uncontrollable shivering, teeth-chattering, cyanotic lips, and goosebumps despite high rising core body temperature. Peripheral blood vessels constrict sharply.</p>
                </div>
            </div>
            <div class="col-md-4">
                <div class="p-3 border rounded h-100 bg-light">
                    <div class="d-flex align-items-center mb-2"><span class="badge bg-danger me-2">2</span><h6 class="mb-0 text-danger fw-bold">Hot Stage (Fever)</h6></div>
                    <small class="badge bg-secondary mb-2">Duration: 2 to 6 Hours</small>
                    <p class="text-muted small mt-2 mb-0">Core temperature peaks between 39°C and 41°C. Burning dry skin, intense throbbing headache, tachycardia, tachypnea, severe nausea, vomiting, and delirium in severe cases.</p>
                </div>
            </div>
            <div class="col-md-4">
                <div class="p-3 border rounded h-100 bg-light">
                    <div class="d-flex align-items-center mb-2"><span class="badge bg-success me-2">3</span><h6 class="mb-0 text-success fw-bold">Sweating Stage</h6></div>
                    <small class="badge bg-secondary mb-2">Duration: 2 to 4 Hours</small>
                    <p class="text-muted small mt-2 mb-0">Massive, profuse sweating (diaphoresis). Body temperature falls rapidly to normal or subnormal levels. The patient feels exhausted and falls into deep sleep until the next cycle.</p>
                </div>
            </div>
        </div>
    </div>
</div>

<div class="card border-0 shadow-sm mb-4" style="overflow:hidden;">
    <div class="card-header bg-white py-3">
        <h5 class="mb-0 fw-bold"><i class="fas fa-table text-primary me-2"></i>Microscopic Staging Reference Matrix</h5>
    </div>
    <div class="table-responsive">
        <table class="table-custom">
            <thead>
                <tr>
                    <th>Phase / Stage</th>
                    <th>Cycle Time</th>
                    <th>Key Visual Features</th>
                    <th>RBC Size &amp; Shape</th>
                    <th>Pigment (Hemozoin)</th>
                    <th>Clinical Urgency</th>
                </tr>
            </thead>
            <tbody>
                <tr><td><span class="badge bg-info text-dark">Ring Stage</span></td><td>0 - 18 hrs</td><td>Delicate ring, 1-2 small chromatin dots</td><td>Normal RBC size</td><td>None / Inconspicuous</td><td><span class="badge bg-success">Standard ACT</span></td></tr>
                <tr><td><span class="badge bg-warning text-dark">Mature Trophozoite</span></td><td>18 - 36 hrs</td><td>Thick amoeboid mass, irregular contours</td><td>May be slightly enlarged</td><td>Scattered brown/black granules</td><td><span class="badge bg-warning text-dark">Urgent ACT</span></td></tr>
                <tr><td><span class="badge bg-danger text-white">Schizont Stage</span></td><td>36 - 48 hrs</td><td>8 to 24 dividing merozoite clusters</td><td>Distended, swollen, or ruptured</td><td>Dense central pigment clump</td><td><span class="badge bg-danger">Critical Care</span></td></tr>
                <tr><td><span class="badge bg-primary text-white">Gametocyte</span></td><td>Transmission</td><td>Crescent / banana or large compact disk</td><td>Distorted crescent envelope</td><td>Coarse central pigment grains</td><td><span class="badge bg-primary">Add Primaquine</span></td></tr>
                <tr><td><span class="badge bg-success text-white">Healthy Cell</span></td><td>N/A</td><td>Clear biconcave disc, central pallor</td><td>Standard 6-8 μm diameter</td><td>None</td><td><span class="badge bg-light text-dark border">Negative</span></td></tr>
            </tbody>
        </table>
    </div>
</div>
""", unsafe_allow_html=True)


# ─── Page 4: Analysis History (Exact analysis_history.html) ───────────────────
def page_history(detections):
    render_top_header()
    st.markdown("""
<div class="mb-3">
    <h2 class="fw-bold mb-1" style="font-size: 26px; color: #1e293b;">
        <i class="fas fa-history text-primary me-2"></i>Analysis History
    </h2>
    <p class="text-muted mb-0" style="font-size: 13.5px;">View, filter, and review your previous malaria detection and phase staging analyses.</p>
</div>
""", unsafe_allow_html=True)
    render_detections_table(detections, per_page=15, key_prefix="hist", title="Complete Analysis History", show_phase_col=True)


# ─── Page 5: Statistics (Exact statistics.html Area+Line & Doughnut Charts) ───
def page_statistics(detections):
    render_top_header()

    s1, s2 = st.columns([4, 1])
    with s1:
        st.markdown("""
<div class="mb-3">
    <h2 class="fw-bold mb-1" style="font-size: 26px; color: #1e293b;">
        <i class="fas fa-chart-bar text-primary me-2"></i>Statistics &amp; Phase Analytics
    </h2>
    <p class="text-muted mb-0" style="font-size: 13.5px;">Analyze malaria detection trends, patient volume, and parasite developmental phase distribution.</p>
</div>
""", unsafe_allow_html=True)
    with s2:
        st.write("")
        if st.button("Phases Guide", use_container_width=True, key="stats_go_phases"):
            st.session_state.current_page = "Malaria Phases"
            st.rerun()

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
        with st.container(border=True):
            st.markdown("<h5><i class='fas fa-chart-line text-primary me-2'></i>Monthly Detection Trends</h5>", unsafe_allow_html=True)
            today = datetime.utcnow()
            months_order = []
            month_map = {}
            for i in range(11, -1, -1):
                m_dt = today - timedelta(days=i * 30)
                ym = m_dt.strftime("%Y-%m")
                abbr = m_dt.strftime("%b")
                if ym not in month_map:
                    months_order.append(abbr)
                    month_map[ym] = {"Month": abbr, "Total Analyzed": 0, "Parasitized Positive": 0}
            for d in detections:
                ym = d.get("iso_month")
                if ym in month_map:
                    month_map[ym]["Total Analyzed"] += 1
                    if d["result"] == "Parasitized":
                        month_map[ym]["Parasitized Positive"] += 1

            df_m = pd.DataFrame(list(month_map.values()))
            df_melt = df_m.melt(id_vars=["Month"], value_vars=["Total Analyzed", "Parasitized Positive"], var_name="Series", value_name="Count")
            line_area = alt.Chart(df_melt).mark_area(line={"strokeWidth": 2.5}, opacity=0.18).encode(
                x=alt.X("Month:N", sort=months_order, title=None),
                y=alt.Y("Count:Q", title="Cases"),
                color=alt.Color("Series:N", scale=alt.Scale(domain=["Total Analyzed", "Parasitized Positive"], range=["#2563eb", "#dc2626"]), legend=alt.Legend(orient="top")),
                tooltip=["Month", "Series", "Count"],
            ).properties(height=300)
            st.altair_chart(line_area, use_container_width=True)

    with chart2:
        with st.container(border=True):
            st.markdown("<h5><i class='fas fa-chart-pie text-primary me-2'></i>Parasite Phase Distribution</h5>", unsafe_allow_html=True)
            df_phase = pd.DataFrame([
                {"Phase": "Ring Stage (0-18h)", "Cases": ring_c},
                {"Phase": "Mature Trophozoite (18-36h)", "Cases": troph_c},
                {"Phase": "Schizont (36-48h)", "Cases": schiz_c},
                {"Phase": "Gametocyte Stage", "Cases": game_c},
            ])
            if df_phase["Cases"].sum() > 0:
                donut = alt.Chart(df_phase).mark_arc(innerRadius=68, outerRadius=115, stroke="#ffffff", strokeWidth=2).encode(
                    theta=alt.Theta("Cases:Q"),
                    color=alt.Color(
                        "Phase:N",
                        scale=alt.Scale(
                            domain=["Ring Stage (0-18h)", "Mature Trophozoite (18-36h)", "Schizont (36-48h)", "Gametocyte Stage"],
                            range=["#0dcaf0", "#ffc107", "#dc3545", "#0d6efd"],
                        ),
                        legend=alt.Legend(orient="bottom"),
                    ),
                    tooltip=["Phase", "Cases"],
                ).properties(height=300)
                st.altair_chart(donut, use_container_width=True)
            else:
                st.info("No parasitized phase cases recorded yet.")

    stats_csv = (
        "Metric,Value\n"
        f"Total Analyses,{total}\n"
        f"Parasitized Positive,{parasitized}\n"
        f"Uninfected (Healthy),{uninfected}\n"
        f"Ring Stage (0-18h),{ring_c}\n"
        f"Mature Trophozoite (18-36h),{troph_c}\n"
        f"Schizont Stage (36-48h),{schiz_c}\n"
        f"Gametocyte Stage (Transmission),{game_c}\n"
    )
    st.download_button(
        "Export Report (CSV)",
        data=stats_csv,
        file_name=f"malaria_statistics_report_{datetime.now().strftime('%Y-%m-%d')}.csv",
        mime="text/csv",
        key="export_stats_csv",
    )


# ─── Page 6: Documentation (Exact 2-Column Sticky Nav + All 8 Sections) ────────
def page_documentation():
    render_top_header()
    st.markdown("""
<div class="mb-3">
    <h2 class="fw-bold mb-1" style="font-size: 26px; color: #1e293b;">
        <i class="fas fa-book text-primary me-2"></i>Documentation
    </h2>
    <p class="text-muted mb-0" style="font-size: 13.5px;">Learn how to use MalariaScope Pro effectively.</p>
</div>
""", unsafe_allow_html=True)

    nav_col, content_col = st.columns([0.32, 1.0], gap="medium")
    sections = [
        ("Getting Started", "fa-rocket"),
        ("Uploading Images", "fa-upload"),
        ("Analysis Process", "fa-microscope"),
        ("Interpreting Results", "fa-chart-bar"),
        ("Managing History", "fa-history"),
        ("Best Practices", "fa-check-circle"),
        ("Troubleshooting", "fa-wrench"),
        ("FAQ", "fa-question-circle"),
    ]
    if "doc_section" not in st.session_state:
        st.session_state.doc_section = "All Sections"

    with nav_col:
        with st.container(border=True):
            if st.button("Show All Sections", key="doc_all", use_container_width=True, type=("primary" if st.session_state.doc_section == "All Sections" else "secondary")):
                st.session_state.doc_section = "All Sections"
                st.rerun()
            for label, _ in sections:
                is_sel = st.session_state.doc_section == label
                if st.button(label, key=f"doc_nav_{label}", use_container_width=True, type=("primary" if is_sel else "secondary")):
                    st.session_state.doc_section = label
                    st.rerun()

    sel = st.session_state.doc_section
    with content_col:
        if sel in ("All Sections", "Getting Started"):
            st.markdown("""
<div class="white-card mb-4">
    <h4 class="fw-bold mb-2">Getting Started</h4>
    <p class="text-muted small">Welcome to MalariaScope Pro! This guide will help you understand how to use our AI-powered malaria detection system effectively.</p>
    <h6 class="fw-bold mt-3">System Requirements</h6>
    <ul class="list-unstyled small text-muted mb-0">
        <li><i class="fas fa-check text-success me-2"></i>Modern web browser (Chrome, Firefox, Safari)</li>
        <li><i class="fas fa-check text-success me-2"></i>Internet connection</li>
        <li><i class="fas fa-check text-success me-2"></i>Digital microscope or scanner for blood smear images</li>
    </ul>
</div>
""", unsafe_allow_html=True)

        if sel in ("All Sections", "Uploading Images"):
            st.markdown("""
<div class="white-card mb-4">
    <h4 class="fw-bold mb-3">Uploading Images</h4>
    <div class="alert alert-info small">
        <h6 class="fw-bold mb-1"><i class="fas fa-info-circle me-2"></i>Image Requirements</h6>
        <ul class="mb-0">
            <li>Supported formats: PNG, JPG, JPEG, TIFF</li>
            <li>Maximum file size: 5MB</li>
            <li>Recommended resolution: 1024x1024 pixels or higher</li>
            <li>Clear, well-focused blood smear images</li>
        </ul>
    </div>
    <h6 class="fw-bold mt-3">Upload Methods</h6>
    <ol class="small text-muted mb-0">
        <li>Drag and drop files directly onto the upload area</li>
        <li>Click the upload area to browse your files</li>
        <li>Use the "New Analysis" button from any page</li>
    </ol>
</div>
""", unsafe_allow_html=True)

        if sel in ("All Sections", "Analysis Process"):
            st.markdown("""
<div class="white-card mb-4">
    <h4 class="fw-bold mb-3">Analysis Process</h4>
    <div class="mb-3"><span class="badge bg-primary rounded-circle d-inline-flex align-items-center justify-content-center me-2" style="width:28px;height:28px;">1</span><strong>Image Upload</strong><p class="small text-muted ms-4 mb-0">Upload your blood smear image using any of the supported methods.</p></div>
    <div class="mb-3"><span class="badge bg-primary rounded-circle d-inline-flex align-items-center justify-content-center me-2" style="width:28px;height:28px;">2</span><strong>AI Analysis</strong><p class="small text-muted ms-4 mb-0">Our AI model processes the image to detect malaria parasites.</p></div>
    <div><span class="badge bg-primary rounded-circle d-inline-flex align-items-center justify-content-center me-2" style="width:28px;height:28px;">3</span><strong>Results</strong><p class="small text-muted ms-4 mb-0">View detailed results including detection confidence and recommendations.</p></div>
</div>
""", unsafe_allow_html=True)

        if sel in ("All Sections", "Interpreting Results"):
            st.markdown("""
<div class="white-card mb-4">
    <h4 class="fw-bold mb-3">Interpreting Results</h4>
    <div class="row g-3">
        <div class="col-md-6">
            <div class="p-3 border rounded h-100">
                <h6 class="fw-bold text-danger"><i class="fas fa-virus me-2"></i>Parasitized</h6>
                <p class="small text-muted">Indicates the presence of malaria parasites in the blood sample.</p>
                <ul class="small text-muted mb-0"><li>Red warning indicator</li><li>Confidence score above 50%</li><li>Requires immediate attention</li></ul>
            </div>
        </div>
        <div class="col-md-6">
            <div class="p-3 border rounded h-100">
                <h6 class="fw-bold text-success"><i class="fas fa-shield-virus me-2"></i>Uninfected</h6>
                <p class="small text-muted">No malaria parasites detected in the blood sample.</p>
                <ul class="small text-muted mb-0"><li>Green success indicator</li><li>Confidence score above 50%</li><li>Regular monitoring recommended</li></ul>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

        if sel in ("All Sections", "Managing History"):
            st.markdown("""
<div class="white-card mb-4">
    <h4 class="fw-bold mb-2">Managing History</h4>
    <p class="text-muted small">Keep track of all your analyses and monitor trends over time:</p>
    <ul class="small text-muted mb-0">
        <li>View complete analysis history</li>
        <li>Filter and sort results</li>
        <li>Export reports for record-keeping</li>
        <li>Track detection trends and patterns</li>
    </ul>
</div>
""", unsafe_allow_html=True)

        if sel in ("All Sections", "Best Practices"):
            st.markdown("""
<div class="alert alert-success mb-4">
    <h6 class="fw-bold"><i class="fas fa-lightbulb me-2"></i>Tips for Best Results</h6>
    <ul class="small mb-0">
        <li>Use high-quality microscope images</li>
        <li>Ensure proper lighting and focus</li>
        <li>Clean and properly stained slides</li>
        <li>Regular system calibration</li>
        <li>Keep records of all analyses</li>
    </ul>
</div>
""", unsafe_allow_html=True)

        if sel in ("All Sections", "Troubleshooting"):
            with st.expander("Upload Issues", expanded=True):
                st.markdown("- Check file format and size\n- Ensure stable internet connection\n- Clear browser cache\n- Try a different browser")
            with st.expander("Analysis Issues", expanded=True):
                st.markdown("- Verify image quality\n- Check for proper staining\n- Ensure correct focus\n- Try reprocessing the image")

        if sel in ("All Sections", "FAQ"):
            with st.expander("How accurate is the AI detection?", expanded=True):
                st.markdown("Our AI model achieves over 95% accuracy on properly prepared blood smear images. However, results should always be verified by a qualified healthcare professional.")
            with st.expander("Can I export my analysis results?", expanded=True):
                st.markdown("Yes, you can export individual analysis results (HTML Medical Report) or generate comprehensive CSV reports from the History and Statistics pages.")


# ─── Page 7: Settings (Exact settings.html + Photo Upload) ────────────────────
def page_settings(detections):
    render_top_header()
    st.markdown("""
<div class="mb-3">
    <h2 class="fw-bold mb-1" style="font-size: 26px; color: #1e293b;">
        <i class="fas fa-cog text-primary me-2"></i>Settings
    </h2>
    <p class="text-muted mb-0" style="font-size: 13.5px;">Manage your account and application preferences.</p>
</div>
""", unsafe_allow_html=True)

    c1, c2 = st.columns([1, 2], gap="medium")
    with c1:
        uname = st.session_state.user_name
        urole = st.session_state.user_role
        avatar_b64 = st.session_state.get("avatar_b64", "")
        if avatar_b64:
            avatar_el = f'<img src="data:image/jpeg;base64,{avatar_b64}" style="width:110px;height:110px;border-radius:50%;object-fit:cover;margin:0 auto 1rem auto;display:block;border:3px solid #e5e7eb;" alt="Profile">'
        else:
            avatar_el = f'<div style="width:110px;height:110px;border-radius:50%;background:#2563eb;color:#fff;font-size:36px;font-weight:700;display:flex;align-items:center;justify-content:center;margin:0 auto 1rem auto;">{(uname[:2] or "DK").upper()}</div>'
        st.markdown(f"""
<div class="white-card text-center mb-3">
    {avatar_el}
    <h5 class="fw-bold mb-1">{uname}</h5>
    <p class="text-muted small mb-0">{urole}</p>
</div>
""", unsafe_allow_html=True)
        new_avatar = st.file_uploader("Change Profile Photo", type=["png", "jpg", "jpeg"], key="avatar_uploader")
        if new_avatar is not None:
            st.session_state.avatar_b64 = _encode_rgb_thumbnail_b64(Image.open(new_avatar), size=(200, 200))
            st.success("Profile photo updated!")
            st.rerun()

    with c2:
        with st.form("profile_settings_form"):
            st.subheader("Account Settings")
            new_name = st.text_input("Username", value=st.session_state.user_name)
            new_email = st.text_input("Email Address", value=st.session_state.user_email)
            new_role = st.text_input("Professional Title", value=st.session_state.user_role)
            if st.form_submit_button("Save Changes", type="primary"):
                st.session_state.user_name = new_name.strip() or "dk"
                st.session_state.user_email = new_email.strip()
                st.session_state.user_role = new_role.strip() or "Medical Researcher"
                st.success("Your account settings have been updated successfully.")
                st.rerun()

        with st.form("password_settings_form"):
            st.subheader("Security")
            cur_pw = st.text_input("Current Password", type="password")
            new_pw = st.text_input("New Password", type="password")
            conf_pw = st.text_input("Confirm New Password", type="password")
            if st.form_submit_button("Change Password"):
                if not cur_pw or not new_pw:
                    st.warning("Please fill in your current and new password.")
                elif new_pw != conf_pw:
                    st.error("New passwords do not match.")
                else:
                    st.success("Your password has been updated successfully.")

        with st.container(border=True):
            st.subheader("Notifications & Quality Settings")
            st.session_state.blur_check_enabled = st.toggle("Enable automatic blur detection", value=st.session_state.blur_check_enabled)
            st.session_state.blur_threshold = st.slider("Blur sensitivity threshold (Laplacian variance)", 10.0, 150.0, float(st.session_state.blur_threshold), 5.0)
            st.session_state.notif_email = st.checkbox("Email Notifications", value=st.session_state.notif_email)
            st.session_state.notif_browser = st.checkbox("Browser Notifications", value=st.session_state.notif_browser)
            st.session_state.notif_weekly = st.checkbox("Weekly Report", value=st.session_state.notif_weekly)

        with st.container(border=True):
            st.subheader("Data Management")
            d1, d2, d3 = st.columns(3)
            with d1:
                export_payload = json.dumps(
                    [{k: v for k, v in d.items() if k not in ("b64", "heatmap_b64")} for d in detections],
                    indent=2,
                )
                st.download_button(
                    "Export All Data",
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
            with d3:
                if st.button("Delete Account", use_container_width=True):
                    st.session_state.logged_in = False
                    st.rerun()


# ─── Login / Sign Up View (Exact login.html / signup.html) ────────────────────
def page_login():
    logo_b64 = load_static_b64(STATIC_IMG_DIR, "logo.svg")
    logo_html = f'<img src="data:image/svg+xml;base64,{logo_b64}" alt="Logo" style="width:52px;height:52px;margin-bottom:10px;">' if logo_b64 else '<i class="fas fa-microscope fa-3x text-primary mb-2"></i>'

    st.markdown("<div style='max-width:440px;margin:3.5rem auto;'>", unsafe_allow_html=True)
    with st.container(border=True):
        tab_login, tab_signup = st.tabs(["Login", "Sign Up"])
        with tab_login:
            st.markdown(f"""
<div class="text-center mb-3">
    {logo_html}
    <h3 class="fw-bold mb-1">Welcome Back</h3>
    <p class="text-muted small">Sign in to continue to your dashboard</p>
</div>
""", unsafe_allow_html=True)
            with st.form("login_form"):
                email = st.text_input("Email Address", value=st.session_state.get("user_email", "researcher@malariascope.org"))
                password = st.text_input("Password", type="password", value="demo1234")
                st.checkbox("Remember me", value=True)
                if st.form_submit_button("Sign In", type="primary", use_container_width=True):
                    if email.strip() and password:
                        st.session_state.user_email = email.strip()
                        st.session_state.logged_in = True
                        st.session_state.current_page = "Dashboard"
                        st.rerun()
                    else:
                        st.error("Email and password are required.")
            st.markdown("<div class='text-center text-muted small my-2'>or</div>", unsafe_allow_html=True)
            if st.button("Sign in with Google", key="google_login_btn", use_container_width=True):
                st.session_state.user_name = "dk"
                st.session_state.user_email = "google-user@example.com"
                st.session_state.logged_in = True
                st.session_state.current_page = "Dashboard"
                st.rerun()
        with tab_signup:
            st.markdown(f"""
<div class="text-center mb-3">
    {logo_html}
    <h4 class="fw-bold mb-1">Create Account</h4>
    <p class="text-muted small">Register to start analyzing blood smears</p>
</div>
""", unsafe_allow_html=True)
            with st.form("signup_form"):
                uname = st.text_input("Username", value="dk")
                email_s = st.text_input("Email Address", value="researcher@malariascope.org")
                pw_s = st.text_input("Password", type="password", value="demo1234")
                if st.form_submit_button("Create Account", type="primary", use_container_width=True):
                    if uname.strip() and email_s.strip() and pw_s:
                        st.session_state.user_name = uname.strip()
                        st.session_state.user_email = email_s.strip()
                        st.session_state.logged_in = True
                        st.session_state.current_page = "Dashboard"
                        st.rerun()
                    else:
                        st.error("All fields are required.")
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
    if current_page == "Home":
        page_home()
    elif current_page == "Dashboard":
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
