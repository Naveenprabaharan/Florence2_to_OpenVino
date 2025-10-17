from PIL import Image
from transformers import AutoProcessor
from ov_florence2_helper import OVFlorence2Model
from pathlib import Path

# Paths and device
model_dir = Path("/home/cognitica_ai_user/NPS/Github/fl2openvino/Florence-2-base-ft")
device = "GPU"
image_path = "/home/cognitica_ai_user/NPS/Github/fl2openvino/car.jpg"  # <--- Set your image path here

# Load Florence2 processor and OpenVINO model
processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
model = OVFlorence2Model(model_dir, device)

# Load image (PIL)
image = Image.open(image_path).convert("RGB")

# Prepare input
task_prompt = "CAPTION"
inputs = processor(text=task_prompt, images=image, return_tensors="pt")

# Run Florence2 OpenVINO inference
generated_ids = model.generate(
    input_ids=inputs["input_ids"],
    pixel_values=inputs["pixel_values"],
    max_new_tokens=48,
    num_beams=3,
    do_sample=False
)
generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
caption = processor.post_process_generation(generated_text, task=task_prompt, image_size=image.size)

print("Caption:", caption)
