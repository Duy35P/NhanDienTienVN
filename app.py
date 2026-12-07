import sys
import threading
import av
import cv2
import numpy as np
from PIL import Image
import streamlit as st
from streamlit_webrtc import webrtc_streamer
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from ultralytics import YOLO

# ponytail: global inference lock since Ultralytics predictor mutates state; use per-session YOLO instances if multi-user concurrency matters
INFER_LOCK = threading.Lock()

DENOMINATION_VND = {
    "1k": 1_000, "2k": 2_000, "5k": 5_000,
    "10k": 10_000, "20k": 20_000, "50k": 50_000,
    "100k": 100_000, "200k": 200_000, "500k": 500_000,
    "1000": 1_000, "2000": 2_000, "5000": 5_000,
    "10000": 10_000, "20000": 20_000, "50000": 50_000,
    "100000": 100_000, "200000": 200_000, "500000": 500_000,
}
ALPHA = 0.4
COLORS_BGR = [
    (0, 200, 100), (0, 150, 255), (255, 100, 0),
    (200, 0, 200), (0, 200, 200), (255, 50, 50),
    (50, 200, 255), (255, 180, 0), (100, 255, 50),
]

crop_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.ca = ChannelAttention(channels)
        self.sa = SpatialAttention()

    def forward(self, x):
        x = x * self.ca(x)
        return x * self.sa(x)


class EfficientNetB0_CBAM(nn.Module):
    def __init__(self, num_classes=9, dropout=0.3):
        super().__init__()
        base = models.efficientnet_b0(weights=None)
        self.features = base.features
        self.cbam = CBAM(1280)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(1280, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.cbam(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


# ponytail: cache models once across Streamlit reruns instead of reloading on every upload
@st.cache_resource
def load_models():
    yolo = YOLO("best.pt")
    ckpt = torch.load("efficientnet_b0_cbam_vnd9_best.pth", map_location="cpu", weights_only=False)
    if "idx_to_class" in ckpt:
        idx_map = {int(k): v for k, v in ckpt["idx_to_class"].items()}
        eff_classes = [idx_map[i] for i in range(len(idx_map))]
    elif "class_to_idx" in ckpt:
        eff_classes = [k for k, _ in sorted(ckpt["class_to_idx"].items(), key=lambda x: x[1])]
    else:
        eff_classes = ["1000", "2000", "5000", "10000", "20000", "50000", "100000", "200000", "500000"]

    eff = EfficientNetB0_CBAM(num_classes=len(eff_classes), dropout=0.3)
    eff.load_state_dict(ckpt["model_state_dict"])
    eff.eval()
    return yolo, eff, eff_classes


def process_image(img_bgr, models_bundle=None, imgsz=640):
    yolo_model, eff_model, eff_classes = models_bundle or load_models()
    H, W = img_bgr.shape[:2]
    with INFER_LOCK:
        boxes = yolo_model(img_bgr, imgsz=imgsz, conf=0.3, iou=0.45, verbose=False)[0].boxes
    if len(boxes) == 0:
        return img_bgr, [], 0

    result_img = img_bgr.copy()
    detections = []
    total_value = 0

    for idx_box, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0].numpy())
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        crop = img_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        yolo_cls_name = yolo_model.names[int(box.cls[0])]
        yolo_conf = float(box.conf[0])

        pil_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            probs = F.softmax(eff_model(crop_transform(pil_img).unsqueeze(0)), dim=1)[0].numpy()

        eff_idx = int(np.argmax(probs))
        eff_cls_name = eff_classes[eff_idx]
        eff_conf = float(probs[eff_idx])

        fusion_scores = (1 - ALPHA) * probs.copy()
        if yolo_cls_name in eff_classes:
            fusion_scores[eff_classes.index(yolo_cls_name)] += ALPHA * yolo_conf

        final_idx = int(np.argmax(fusion_scores))
        final_cls_name = eff_classes[final_idx]
        final_conf = float(fusion_scores[final_idx])
        agree = yolo_cls_name == eff_cls_name
        vnd_value = DENOMINATION_VND.get(final_cls_name, 0)
        total_value += vnd_value

        color = COLORS_BGR[idx_box % len(COLORS_BGR)]
        cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 3)
        label = f"{final_cls_name}  {final_conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
        cv2.rectangle(result_img, (x1, y1 - th - 12), (x1 + tw + 8, y1), color, -1)
        cv2.putText(result_img, label, (x1 + 4, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        detections.append({
            "#": idx_box + 1,
            "Mệnh giá": f"{final_cls_name} ({final_conf * 100:.1f}%)",
            "YOLO": f"{yolo_cls_name} ({yolo_conf * 100:.1f}%)",
            "EfficientNet": f"{eff_cls_name} ({eff_conf * 100:.1f}%)",
            "Trạng thái": "Đồng thuận" if agree else "Bất đồng",
            "VND": f"{vnd_value:,}",
            "agree": agree,
        })

    footer = f"Tong: {total_value:,} VND  |  {len(detections)} to tien"
    cv2.rectangle(result_img, (0, H - 44), (W, H), (20, 20, 40), -1)
    cv2.putText(result_img, footer, (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
    return result_img, detections, total_value


def make_frame_callback(models_bundle, imgsz=480):
    def video_frame_callback(frame: av.VideoFrame) -> av.VideoFrame:
        img_bgr = frame.to_ndarray(format="bgr24")
        res_bgr, _, _ = process_image(img_bgr, models_bundle=models_bundle, imgsz=imgsz)
        return av.VideoFrame.from_ndarray(res_bgr, format="bgr24")

    return video_frame_callback


def main():
    st.set_page_config(page_title="Nhận Dạng Tiền Polymer VN", page_icon="💵", layout="wide")
    st.title("🇻🇳 Nhận Dạng Tiền Polymer Việt Nam")
    st.caption("Stage 1: YOLOv8 (Detection) + Stage 2: EfficientNetB0-CBAM (Classification) — Fusion α = 0.4 / 0.6")

    mode = st.radio("Chế độ nhận diện", ["📁 Tải ảnh lên", "🎥 Camera Realtime"], horizontal=True)

    if mode == "🎥 Camera Realtime":
        models_bundle = load_models()
        imgsz = st.select_slider("Độ phân giải YOLO (giảm xuống 320 nếu CPU/Cloud bị trễ)", options=[320, 480, 640], value=480)
        webrtc_streamer(
            key="vnd-realtime",
            video_frame_callback=make_frame_callback(models_bundle, imgsz=imgsz),
            # ponytail: public Google STUN covers standard NATs; add TURN server if strict firewall/4G blocks UDP
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}}, "audio": False},
            async_processing=True,
        )
        return

    col_left, col_right = st.columns(2)
    with col_left:
        uploaded = st.file_uploader("Chọn ảnh tờ tiền (JPG, PNG, JPEG)", type=["jpg", "jpeg", "png", "webp"])
        if uploaded:
            pil_in = Image.open(uploaded).convert("RGB")
            st.image(pil_in, caption=uploaded.name, use_container_width=True)

    with col_right:
        if not uploaded:
            st.info("Upload ảnh để bắt đầu nhận dạng (Hỗ trợ: 1k · 2k · 5k · 10k · 20k · 50k · 100k · 200k · 500k)")
            return

        with st.spinner("Đang nhận dạng..."):
            img_bgr = cv2.cvtColor(np.array(pil_in), cv2.COLOR_RGB2BGR)
            res_bgr, detections, total_value = process_image(img_bgr)
            res_rgb = cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB)

        st.image(res_rgb, caption="Kết quả nhận dạng", use_container_width=True)
        agree_count = sum(1 for d in detections if d["agree"])
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("💰 Tổng mệnh giá", f"{total_value:,} VND")
        m2.metric("Tờ tiền", len(detections))
        m3.metric("Đồng thuận", agree_count)
        m4.metric("Bất đồng", len(detections) - agree_count)

        if detections:
            rows = [{k: v for k, v in d.items() if k != "agree"} for d in detections]
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.warning("Không phát hiện tờ tiền nào trong ảnh.")


if __name__ == "__main__":
    if "--self-check" in sys.argv:
        bundle = load_models()
        cb = make_frame_callback(bundle, imgsz=320)
        dummy = av.VideoFrame.from_ndarray(np.zeros((480, 640, 3), dtype=np.uint8), format="bgr24")
        out = []
        t = threading.Thread(target=lambda: out.append(cb(dummy)))
        t.start()
        t.join()
        assert len(out) == 1 and out[0].to_ndarray(format="bgr24").shape == (480, 640, 3)
        print("self-check OK")
    else:
        main()
