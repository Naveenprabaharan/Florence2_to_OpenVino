from ov_florence2_helper import OVFlorence2Model

device_value = 'AUTO'
model_path="Florence-2-base-ft"
model = OVFlorence2Model(model_path, device_value)


import requests
from PIL import Image
from transformers import AutoProcessor

processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
prompt = "<OD>"
path = "images/man.jpg"
image = Image.open(path)


inputs = processor(text=prompt, images=image, return_tensors="pt")

generated_ids = model.generate(input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"], max_new_tokens=1024, do_sample=False, num_beams=3)
generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
parsed_answer = processor.post_process_generation(generated_text, task="<OD>", image_size=(image.width, image.height))

print(parsed_answer)

# Showing image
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

def plot_bbox(image, data):
    fig, ax = plt.subplots()
    ax.imshow(image)
    for bbox, label in zip(data["bboxes"], data["labels"]):
        x1, y1, x2, y2 = bbox
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1, edgecolor="r", facecolor="none")
        ax.add_patch(rect)
        plt.text(x1, y1, label, color="white", fontsize=8, bbox=dict(facecolor="red", alpha=0.5))
    ax.axis("off")
    return fig


#from gradio_helper import plot_bbox

fig = plot_bbox(image, parsed_answer["<OD>"])
# image_array = np.asarray(fig)
# plt.imshow(image_array)
plt.axis('off')  # Optional: Hide axis ticks and labels
plt.show()