import argparse
from collections import Counter, deque
from datetime import datetime
import json
import os
import time
import cv2
import numpy as np
import torch
from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights

from enhancement.enhance_and_upscale import (
    build_upscaler,
    enhance_low_light_frame,
)
from models.custom_activity_net import LowLightActivityNet
from clip_data import CLIP_LEN, FRAME_STRIDE, preprocess_frame, frames_to_tensor

NORMAL_LABEL = "Normal"


# ---------------------------------------------------------
# 1. Load Trained Custom Activity Model
# ---------------------------------------------------------
def load_activity_model(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    class_names = checkpoint.get(
        "class_names",
        ["Assault", "Fighting", "Kidnapping", "Normal", "Sudden_Running"],
    )
    model = LowLightActivityNet(num_classes=len(class_names), class_names=class_names)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names, checkpoint.get("config", {})


# ---------------------------------------------------------
# 2. Load Lightweight Person Detector (SSDLite320)
# ---------------------------------------------------------
def load_person_detector(device="cpu"):
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    detector = ssdlite320_mobilenet_v3_large(weights=weights).to(device)
    detector.eval()
    return detector


def detect_people_union_box(detector, frame_bgr, device="cpu", conf_thresh=0.45):
    """
    Finds all people in the frame and returns:
      - list of individual person boxes [(x1, y1, x2, y2), ...]
      - combined padded union box (used only with --use-roi / --use-espcn)
    """
    h, w, _ = frame_bgr.shape
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor_img = torch.from_numpy(rgb).float().permute(2, 0, 1).to(device) / 255.0

    with torch.no_grad():
        preds = detector([tensor_img])[0]

    person_boxes = []
    for box, label, score in zip(preds["boxes"], preds["labels"], preds["scores"]):
        # COCO class 1 = 'person'
        if int(label) == 1 and float(score) >= conf_thresh:
            x1, y1, x2, y2 = box.int().cpu().tolist()
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                person_boxes.append((x1, y1, x2, y2))

    if not person_boxes:
        return [], None

    ux1 = max(0, min(b[0] for b in person_boxes) - 20)
    uy1 = max(0, min(b[1] for b in person_boxes) - 20)
    ux2 = min(w, max(b[2] for b in person_boxes) + 20)
    uy2 = min(h, max(b[3] for b in person_boxes) + 20)
    return person_boxes, (ux1, uy1, ux2, uy2)


# ---------------------------------------------------------
# 3. OPTIONAL old path: ESPCN 2x on the person crop (NOT what the model was trained on)
# ---------------------------------------------------------
def upscale_roi_and_prepare(enhanced_bgr, union_box, upscaler, device="cpu", target_size=(112, 112)):
    if union_box is not None:
        x1, y1, x2, y2 = union_box
        roi = enhanced_bgr[y1:y2, x1:x2]
    else:
        roi = enhanced_bgr

    roi_small = cv2.resize(roi, (160, 160), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(roi_small, cv2.COLOR_BGR2RGB)
    tensor_in = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0).to(device) / 255.0

    with torch.no_grad():
        bicubic = torch.nn.functional.interpolate(
            tensor_in, scale_factor=2, mode="bicubic", align_corners=False
        )
        detail = upscaler(tensor_in)
        upscaled = torch.clamp(0.75 * bicubic + 0.25 * detail, 0.0, 1.0)

    up_rgb = (upscaled.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    return cv2.resize(up_rgb, target_size, interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------
# 4. Motion gate: static scenes can never raise an alert
# ---------------------------------------------------------
def clip_motion(frames_rgb):
    """Mean absolute frame-to-frame pixel change (0-255 scale) over the buffered clip."""
    arr = np.stack(frames_rgb).astype(np.float32)
    return float(np.abs(arr[1:] - arr[:-1]).mean())


# ---------------------------------------------------------
# 5. Save Alert Evidence (Snapshot + JSON Log)
# ---------------------------------------------------------
def log_suspicious_alert(frame_bgr, label, confidence, extra=None, alert_dir="alerts"):
    os.makedirs(alert_dir, exist_ok=True)
    now = datetime.now()
    ts = now.strftime("%Y%m%d_%H%M%S")
    img_path = os.path.join(alert_dir, f"alert_{label}_{ts}.jpg")
    json_path = os.path.join(alert_dir, f"alert_{label}_{ts}.json")

    cv2.imwrite(img_path, frame_bgr)
    record = {
        "timestamp": now.isoformat(),
        "predicted_activity": label,
        "confidence_percent": round(confidence * 100, 2),
        "evidence_image": img_path,
        "status": "Requires human security review",
    }
    if extra:
        record.update(extra)
    with open(json_path, "w") as f:
        json.dump(record, f, indent=2)
    print(f"[ALERT SAVED] {label} ({confidence*100:.1f}%) -> {json_path}")


# ---------------------------------------------------------
# 6. Main Live CCTV Loop
# ---------------------------------------------------------
def run_live_surveillance(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading models on {device.upper()}...")

    activity_model, class_names, cfg = load_activity_model(args.checkpoint, device=device)
    clip_len = cfg.get("clip_len", CLIP_LEN)
    stride = args.frame_stride or cfg.get("frame_stride", FRAME_STRIDE)
    person_detector = load_person_detector(device=device)

    upscaler = None
    if args.use_espcn:
        upscaler = build_upscaler(device=device)
        espcn_path = "models/checkpoints/espcn_2x.pt"
        if os.path.exists(espcn_path):
            upscaler.load_state_dict(torch.load(espcn_path, map_location=device))
            upscaler.eval()
            print(f"Loaded trained ESPCN weights from {espcn_path}")
        print("[note] --use-espcn feeds the model a different input than it was trained on.")

    # Open webcam (0), RTSP CCTV link, or recorded video file
    source = args.source
    if str(source).lower().startswith("rtsp") and args.rtsp_tcp:
        # TCP avoids the packet-loss blocking that UDP RTSP shows on busy networks
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    video_source = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"Error: Could not open video source '{source}'.")
        return

    writer = None
    if args.save:
        os.makedirs("outputs", exist_ok=True)
        out_path = f"outputs/annotated_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, 20.0, (960, 360))
        print(f"Recording annotated side-by-side output to: {out_path}")

    frame_buffer = deque(maxlen=clip_len)
    current_label = "Initializing..."
    current_conf = 0.0
    current_motion = 0.0
    streak_label = None      # class currently being accumulated
    streak = 0               # consecutive confident predictions of THAT class
    added = 0
    last_alert_time = 0.0
    frame_idx = 0
    cached_boxes = []
    cached_union = None
    infer_ms = []
    motion_log = []
    gated = 0
    label_counts = Counter()
    run_start = time.time()

    print(f"Live CCTV Surveillance running (conf>={args.conf_threshold}, persistence={args.persistence}, "
          f"frame-stride={stride}, motion gate<{args.motion_thresh}). Press 'C' in the window to quit.")

    while True:
        loop_start = time.time()
        ret, raw_frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        raw_resized = cv2.resize(raw_frame, (480, 360))

        # Display/detection view (same Denoise + LAB-CLAHE family as the model input)
        enhanced_frame = enhance_low_light_frame(raw_resized, clip_limit=1.8)

        # Detect people every 3rd frame (boxes for display; ROI only if requested)
        if frame_idx % 3 == 1:
            cached_boxes, cached_union = detect_people_union_box(
                person_detector, enhanced_frame, device=device
            )

        # Model input: SAME preprocessing and frame spacing as training
        if frame_idx % stride == 0:
            if args.use_espcn:
                model_rgb = upscale_roi_and_prepare(enhanced_frame, cached_union, upscaler, device=device)
            else:
                src = raw_resized
                if args.use_roi and cached_union is not None:
                    x1, y1, x2, y2 = cached_union
                    src = raw_resized[y1:y2, x1:x2]
                model_rgb = preprocess_frame(src)
            frame_buffer.append(model_rgb)
            added += 1

            if len(frame_buffer) == clip_len and added % args.infer_every == 0:
                t0 = time.time()
                current_motion = clip_motion(list(frame_buffer))
                motion_log.append(current_motion)
                suspicious_label, suspicious_conf = None, 0.0

                if current_motion < args.motion_thresh:
                    current_label, current_conf = f"{NORMAL_LABEL} (static)", 0.0
                    gated += 1
                else:
                    clip_tensor = frames_to_tensor(list(frame_buffer)).unsqueeze(0).to(device)
                    with torch.no_grad():
                        probs = torch.softmax(activity_model(clip_tensor), dim=1)[0]
                    pred_idx = int(torch.argmax(probs).item())
                    current_label = class_names[pred_idx]
                    current_conf = float(probs[pred_idx].item())
                    label_counts[f"{current_label}"] += 1
                    if current_label != NORMAL_LABEL and current_conf >= args.conf_threshold:
                        suspicious_label, suspicious_conf = current_label, current_conf

                # Class-aware persistence: only the SAME class accumulates
                if suspicious_label is not None:
                    if suspicious_label == streak_label:
                        streak += 1
                    else:
                        streak_label, streak = suspicious_label, 1
                else:
                    streak = max(0, streak - 1)
                    if streak == 0:
                        streak_label = None
                infer_ms.append((time.time() - t0) * 1000)

        is_alert = streak >= args.persistence and streak_label is not None
        alert_label = streak_label if is_alert else None

        # Draw bounding boxes & status overlay on enhanced view
        display_enhanced = enhanced_frame.copy()
        box_color = (0, 0, 255) if is_alert else (0, 255, 0)
        for (x1, y1, x2, y2) in cached_boxes:
            cv2.rectangle(display_enhanced, (x1, y1), (x2, y2), box_color, 2)

        fps = 1.0 / max(time.time() - loop_start, 1e-6)
        status_text = (
            f"ALERT: {alert_label.upper()} ({current_conf*100:.0f}%)"
            if is_alert
            else f"{current_label} ({current_conf*100:.0f}%) mot {current_motion:.1f}"
        )

        cv2.rectangle(display_enhanced, (0, 0), (480, 40), (0, 0, 180) if is_alert else (30, 30, 30), -1)
        cv2.putText(display_enhanced, status_text, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(display_enhanced, f"FPS:{fps:.0f}", (415, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        cv2.putText(raw_resized, "RAW CCTV INPUT", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2)

        combined_view = np.hstack((raw_resized, display_enhanced))

        # Save alert snapshot + JSON (10-second cooldown so disk doesn't flood)
        if is_alert and (time.time() - last_alert_time > 10.0):
            log_suspicious_alert(
                combined_view, alert_label, current_conf,
                extra={
                    "source": str(source),
                    "checkpoint": args.checkpoint,
                    "motion_score": round(current_motion, 2),
                    "conf_threshold": args.conf_threshold,
                    "persistence_required": args.persistence,
                },
            )
            last_alert_time = time.time()

        if writer is not None:
            writer.write(combined_view)

        cv2.imshow("Low-Light CCTV Suspicious Activity Detection", combined_view)
        if cv2.waitKey(1) & 0xFF in (ord("c"), ord("C")):
            break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    elapsed = max(time.time() - run_start, 1e-6)
    print(f"\nProcessed {frame_idx} frames in {elapsed:.1f}s -> average {frame_idx / elapsed:.1f} FPS on {device.upper()}")
    if motion_log:
        m = np.array(motion_log)
        print(f"Motion score over {len(m)} clips: min {m.min():.1f} | median {np.median(m):.1f} | max {m.max():.1f}")
        print(f"Clips blocked by the motion gate (< {args.motion_thresh}): {gated} of {len(m)}")
        print(f"Model predictions on the other clips: {dict(label_counts) or 'none'}")
    if infer_ms:
        print(f"Average model step (motion gate + inference): {np.mean(infer_ms):.0f} ms per clip, {len(infer_ms)} clips")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live Low-Light CCTV Suspicious Activity Detection")
    parser.add_argument("--source", type=str, default="0",
                        help="0 for webcam, RTSP URL for IP CCTV (use the MAIN stream, subtype=0), or a video file")
    parser.add_argument("--checkpoint", type=str, default="models/checkpoints/custom_activity_best.pt")
    parser.add_argument("--save", action="store_true", help="Save side-by-side annotated video to outputs/")
    parser.add_argument("--conf-threshold", type=float, default=0.75)
    parser.add_argument("--persistence", type=int, default=4,
                        help="consecutive confident predictions of the SAME class before an alert")
    parser.add_argument("--motion-thresh", type=float, default=0.3,
                        help="clips with less mean frame-to-frame change than this are forced to Normal. "
                             "Only meant to skip frozen/empty scenes: pixel motion does NOT separate Normal "
                             "from Fighting. Set 0 to disable.")
    parser.add_argument("--frame-stride", type=int, default=0,
                        help="use every Nth frame for the clip buffer (0 = value stored in the checkpoint)")
    parser.add_argument("--infer-every", type=int, default=2,
                        help="run the model every N buffered frames")
    parser.add_argument("--use-roi", action="store_true",
                        help="crop to detected people before the model (training used full frames)")
    parser.add_argument("--use-espcn", action="store_true",
                        help="old behaviour: ESPCN-upscaled person crop (not what the model was trained on)")
    parser.add_argument("--no-rtsp-tcp", dest="rtsp_tcp", action="store_false",
                        help="do not force TCP transport for rtsp:// sources")
    args = parser.parse_args()
    run_live_surveillance(args)