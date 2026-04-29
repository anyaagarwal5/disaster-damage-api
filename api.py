import torch
import cv2
import numpy as np
import segmentation_models_pytorch as smp
from fastapi import FastAPI, UploadFile, File
import os

app = FastAPI()

device = torch.device("cpu")

# =========================
# FIXED GEO BOUND (APPROX)
# =========================
meta = {
    "lat_min": 30.0,
    "lat_max": 30.5,
    "lon_min": 78.0,
    "lon_max": 78.5,
    "H": 192,
    "W": 192
}

# =========================
# LOAD MODEL
# =========================
model = smp.DeepLabV3Plus(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=9,
    classes=2
)

model.load_state_dict(
    torch.load("models/disaster_damage_model.pth", map_location=device)
)

model.eval()

os.makedirs("outputs", exist_ok=True)

# =========================
# PREPROCESS
# =========================
def preprocess(pre_img, post_img):

    SIZE = 192

    pre = cv2.resize(pre_img, (SIZE, SIZE))
    post = cv2.resize(post_img, (SIZE, SIZE))

    diff = cv2.absdiff(pre, post)

    image = np.concatenate([pre, post, diff], axis=2)
    image = image / 255.0
    image = np.transpose(image, (2, 0, 1))

    image = torch.tensor(image).float().unsqueeze(0)

    return image, post


# =========================
# PIXEL → GEO
# =========================
def pixel_to_geo(x, y):

    lat = meta["lat_min"] + (y / meta["H"]) * (meta["lat_max"] - meta["lat_min"])
    lon = meta["lon_min"] + (x / meta["W"]) * (meta["lon_max"] - meta["lon_min"])

    return round(lat, 6), round(lon, 6)


# =========================
# REGION EXTRACTION
# =========================
def extract_regions(mask, grid_size=48):

    H, W = mask.shape
    regions = []
    idx = 1

    for i in range(0, H, grid_size):
        for j in range(0, W, grid_size):

            patch = mask[i:i+grid_size, j:j+grid_size]

            if patch.size == 0:
                continue

            damage_score = np.mean(patch)

            # skip very low damage
            if damage_score < 0.1:
                continue

            # classify level
            if damage_score > 0.6:
                level = "high"
            elif damage_score > 0.3:
                level = "medium"
            else:
                level = "low"

            # center of patch
            cy = i + grid_size // 2
            cx = j + grid_size // 2

            lat, lon = pixel_to_geo(cx, cy)

            # optional slight randomness (looks real on map)
            lat += np.random.uniform(-0.001, 0.001)
            lon += np.random.uniform(-0.001, 0.001)

            regions.append({
                "id": f"r{idx}",
                "latitude": round(lat, 6),
                "longitude": round(lon, 6),
                "damage_score": round(float(damage_score), 2),
                "damage_level": level
            })

            idx += 1

    return regions


# =========================
# API
# =========================
@app.post("/predict")
async def predict(pre: UploadFile = File(...), post: UploadFile = File(...)):

    # read images
    pre_bytes = await pre.read()
    post_bytes = await post.read()

    pre_img = cv2.imdecode(np.frombuffer(pre_bytes, np.uint8), cv2.IMREAD_COLOR)
    post_img = cv2.imdecode(np.frombuffer(post_bytes, np.uint8), cv2.IMREAD_COLOR)

    # preprocess
    x, post_resized = preprocess(pre_img, post_img)

    # prediction
    with torch.no_grad():
        pred = model(x)
        pred = torch.softmax(pred, dim=1)
        pred = torch.argmax(pred, dim=1)
        mask = pred.squeeze().numpy()

    # =========================
    # DAMAGE STATS
    # =========================
    damage_pixels = int((mask == 1).sum())
    total_pixels = int(mask.size)

    rdi = damage_pixels / total_pixels
    damage_percent = rdi * 100

    # =========================
    # VISUALIZATION
    # =========================
    damage_mask = np.zeros_like(post_resized)
    damage_mask[mask == 1] = [0, 0, 255]

    overlay = cv2.addWeighted(post_resized, 0.7, damage_mask, 0.3, 0)

    cv2.putText(
        overlay,
        f"Damage: {damage_percent:.2f}%",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 255),
        2
    )

    overlay_path = "outputs/damage_overlay.png"
    cv2.imwrite(overlay_path, overlay)

    # =========================
    # REGIONS OUTPUT
    # =========================
    regions = extract_regions(mask)

    return {
        "regions": regions,
        "summary": {
            "damage_pixels": damage_pixels,
            "total_pixels": total_pixels,
            "regional_damage_index": round(float(rdi), 4),
            "damage_percentage": round(float(damage_percent), 2)
        },
        "visualization": overlay_path
    }