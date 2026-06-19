import cv2

# --------- Set parameters ---------
input_path = "image/1.jpg"
output_path = input_path
max_width = 640
max_height = 480

# --------- Load and check the image ---------
image = cv2.imread(input_path)
if image is None:
    raise FileNotFoundError(f"File not found: {input_path}")

h, w = image.shape[:2]

# --------- Calculate new size while maintaining aspect ratio ---------
scale = min(max_width / w, max_height / h)
new_w = int(w * scale)
new_h = int(h * scale)

# --------- Resize and save the image ---------
resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
cv2.imwrite(output_path, resized)

print(f"✔️ Saved resized image with dimensions {new_w}x{new_h} to:\n{output_path}")
