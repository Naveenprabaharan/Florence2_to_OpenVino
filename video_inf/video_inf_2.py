import threading
import queue
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor
from ov_florence2_helper import OVFlorence2Model

# Config
device_value = "GPU"
model_path = "Florence-2-base-ft"
prompt = "<OD>"
max_queue_size = 3

# Queues for thread communication
frame_queue = queue.Queue(maxsize=max_queue_size)
result_queue = queue.Queue(maxsize=max_queue_size)

def draw_bboxes_on_image(image, data):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for bbox, label in zip(data["bboxes"], data["labels"]):
        x1, y1, x2, y2 = bbox
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text((x1, y1), label, fill="red", font=font)

    return image

def capture_frames():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if not frame_queue.full():
            frame_queue.put(frame)
    cap.release()

def inference_worker():
    # Create model and processor inside thread
    model = OVFlorence2Model(model_path, device_value)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    while True:
        if not frame_queue.empty():
            frame = frame_queue.get()
            inputs = processor(text=prompt, images=frame, return_tensors="pt")
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                do_sample=False,
                num_beams=3
            )
            generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
            parsed_answer = processor.post_process_generation(
                generated_text,
                task=prompt,
                image_size=(frame.shape[1], frame.shape[0])
            )
            result_queue.put((frame, parsed_answer))

def main():
    capture_thread = threading.Thread(target=capture_frames, daemon=True)
    inference_thread = threading.Thread(target=inference_worker, daemon=True)

    capture_thread.start()
    inference_thread.start()

    while True:
        if not result_queue.empty():
            frame, parsed_answer = result_queue.get()
            img_with_box = draw_bboxes_on_image(frame, parsed_answer["<OD>"])
            img_with_box_cv = cv2.cvtColor(np.array(img_with_box), cv2.COLOR_RGB2BGR)
            cv2.imshow("Frame with Bounding Boxes", img_with_box_cv)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
