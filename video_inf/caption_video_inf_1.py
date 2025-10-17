from ov_florence2_helper import OVFlorence2Model
import requests
from PIL import Image
from transformers import AutoProcessor
import cv2
import io
import copy
import random
import requests
from pathlib import Path
from matplotlib.pyplot import imshow
import gradio as gr
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image, ImageDraw
from PIL import ImageDraw, ImageFont


device_value = 'AUTO'
model_path="Florence-2-base-ft"
model = OVFlorence2Model(model_path, device_value)
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
prompt = "<CAPTION>"
video_path = 0
cap = cv2.VideoCapture(video_path)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

def draw_bboxes_on_image(image, data):
    # Convert OpenCV image (BGR numpy array) to PIL image if needed
    if isinstance(image, np.ndarray):
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for bbox, label in zip(data["bboxes"], data["labels"]):
        x1, y1, x2, y2 = bbox
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text((x1, y1), label, fill="red", font=font)

    return image

while cap.isOpened():
    ret, image = cap.read()
    if not ret:
        break
    inputs = processor(text=prompt, images=image, return_tensors="pt")

    generated_ids = model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"], max_new_tokens=1024, do_sample=False, num_beams=3)
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed_answer = processor.post_process_generation(generated_text, task="<CAPTION>", image_size=(width, height))

    print(parsed_answer)
    # Draw boxes directly on frame
    # img_with_box = draw_bboxes_on_image(image, parsed_answer["<OD>"])

    # Convert PIL image back to OpenCV for display if you want to use cv2.imshow
    # img_with_box_cv = cv2.cvtColor(np.array(img_with_box), cv2.COLOR_RGB2BGR)

    cv2.imshow("Frame with Bounding Boxes", image)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()