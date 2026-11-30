import cv2
from app import process_image

if __name__ == "__main__":
    img = cv2.imread("static/uploads/photo-1-15406873492644152653.png")
    assert img is not None, "Sample image missing"
    res_img, detections, total_value = process_image(img)
    assert res_img.shape == img.shape, "Output shape mismatch"
    assert len(detections) > 0 and total_value > 0, f"Expected detections, got {detections}"
    print(f"OK: {len(detections)} bills, total={total_value:,} VND")
