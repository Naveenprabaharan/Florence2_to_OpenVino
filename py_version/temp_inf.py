import cv2
import numpy as np
from transformers import AutoProcessor  # Use from_pretrained from your Florence2 export dir
from ov_florence2_helper import OVFlorence2Model  # Confirm path to your converted helper
from pathlib import Path
from PIL import Image

# Paths
model_dir = Path("/home/cognitica_ai_user/NPS/Github/fl2openvino/Florence-2-base-ft")  # Change path
device = "GPU"  # Or "AUTO", "GPU" etc.
video_path = 0
output_path = "captioned_output.mp4"

# Load Florence2 processor and OpenVINO model
processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
model = OVFlorence2Model(model_dir, device)

# Video setup
cap = cv2.VideoCapture(video_path)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

frame_id = 0
# Get the frame width
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

# Get the frame height
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# while cap.isOpened():
#     ret, frame = cap.read()
#     # print(f'frame:{frame.width}')
#     if not ret:
#         break
#     # Florence2 expects PIL image or [C,H,W] np array in RGB
#     pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
#     # Prepare input for captioning
#     inputs = processor(text="CAPTION", images=pil_img, return_tensors="pt")
#     print(f'Input:{inputs}')
#     # Florence2 OV expects 'inputids' and 'pixelvalues'
#     generated_ids = model.generate(
#         input_ids=inputs['input_ids'],
#         pixel_values=inputs['pixel_values'],
#         max_new_tokens=48,
#         num_beams=3,
#         do_sample=False
#     )
#     generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
#     parsed_answer = processor.post_process_generation(generated_text, task="<CAPTION>", image_size=(frame_width, frame_height))
#     print(f'parsed_answer:{parsed_answer}')
#     # Draw caption on frame
#     font = cv2.FONT_HERSHEY_SIMPLEX
#     font_scale = 0.7
#     color = (0, 255, 0)
#     thickness = 2
#     # cv2.putText(frame, parsed_answer, (10, height - 20), font, font_scale, color, thickness, cv2.LINE_AA)
#     cv2.imshow("Local Capture with FPS", frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break
#     out.write(frame)
#     frame_id += 1
#     print(f"Processed frame {frame_id}: {parsed_answer}")
task_prompt = "CAPTION"  # or "MOREDETAILEDCAPTION" or "DETAILEDCAPTION"

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    inputs = processor(text=task_prompt, images=pil_img, return_tensors="pt")
    generated_ids = model.generate(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        max_new_tokens=48,
        num_beams=3,
        do_sample=False
    )
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    # Use exact task prompt
    parsed_answer = processor.post_process_generation(
        generated_text,
        task=task_prompt,   # No <> here!
        image_size=(frame_width, frame_height)
    )
    print(f'parsed_answer:{parsed_answer}')
    # Draw caption
    caption = parsed_answer.get(task_prompt, "unanswerable")
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    color = (0, 255, 0)
    thickness = 2
    cv2.putText(frame, caption, (10, height - 20), font, font_scale, color, thickness, cv2.LINE_AA)
    cv2.imshow("Local Capture with FPS", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    out.write(frame)
    frame_id += 1
    print(f"Processed frame {frame_id}: {caption}")


cap.release()
out.release()
print("Captioned video saved at:", output_path)
