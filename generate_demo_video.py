import cv2
import numpy as np

def create_synthetic_cctv(filename="sample_cctv.mp4", duration_sec=12, fps=25):
    width, height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    total_frames = duration_sec * fps

    # Base static warehouse background
    base_bg = np.full((height, width, 3), 60, dtype=np.uint8)
    cv2.rectangle(base_bg, (100, 100), (400, 600), (80, 80, 90), -1)  # Shelf A
    cv2.rectangle(base_bg, (850, 150), (1150, 550), (70, 85, 80), -1)  # Loading Dock Zone
    cv2.putText(base_bg, "CAM_01: WAREHOUSE DOCK", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)

    for i in range(total_frames):
        frame = base_bg.copy()
        # Add realistic sensor thermal noise across entire frame (wastes bitrate in standard H.264/H.265)
        noise = np.random.randint(-8, 8, (height, width, 3), dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Simulate active event between 2s and 9s (moving vehicle/object)
        if 2 * fps <= i <= 9 * fps:
            progress = (i - 2 * fps) / (7 * fps)
            x = int(150 + progress * 800)
            y = 380
            # Draw moving truck/cart shape
            cv2.rectangle(frame, (x, y), (x + 160, y + 90), (30, 140, 230), -1)
            cv2.circle(frame, (x + 35, y + 90), 18, (20, 20, 20), -1)
            cv2.circle(frame, (x + 125, y + 90), 18, (20, 20, 20), -1)

        out.write(frame)

    out.release()
    print(f"✓ Generated synthetic noisy CCTV feed: {filename} ({total_frames} frames)")

if __name__ == "__main__":
    create_synthetic_cctv()

