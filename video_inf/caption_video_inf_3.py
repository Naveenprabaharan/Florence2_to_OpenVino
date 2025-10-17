import asyncio
import threading
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor
from ov_florence2_helper import OVFlorence2Model

# Configuration
device_value = 'GPU'  # or 'AUTO' or 'CPU'
model_path = "Florence-2-base-ft"
prompt = "<CAPTION>"
max_queue_size = 3

# Shared resources
latest_frame = None
frame_lock = threading.Lock()
shutdown_event = threading.Event()

def draw_bboxes_on_image(image, data):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    for bbox, label in zip(data.get("bboxes", []), data.get("labels", [])):
        x1, y1, x2, y2 = bbox
        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text((x1, y1), label, fill="red", font=font)

    return image

def capture_frames():
    global latest_frame
    cap = cv2.VideoCapture(0)
    while not shutdown_event.is_set():
        ret, frame = cap.read()
        if not ret:
            break
        with frame_lock:
            latest_frame = frame
    cap.release()

async def inference_loop():
    model = OVFlorence2Model(model_path, device_value)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    while not shutdown_event.is_set():
        await asyncio.sleep(0.001)  # Small sleep to reduce CPU usage
        if latest_frame is None:
            continue
        with frame_lock:
            frame = latest_frame.copy()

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
            generated_text, task=prompt, image_size=(frame.shape[1], frame.shape[0])
        )
        # Put frame and parsed result for display 
        await result_queue.put((frame, parsed_answer))

async def display_loop():
    while not shutdown_event.is_set():
        if not result_queue.empty():
            frame, parsed_answer = await result_queue.get()
            img_with_box = draw_bboxes_on_image(frame, parsed_answer)
            img_bgr = cv2.cvtColor(np.array(img_with_box), cv2.COLOR_RGB2BGR)
            cv2.imshow("Video Captioning Inference", img_bgr)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            shutdown_event.set()
            break
        await asyncio.sleep(0.01)
    cv2.destroyAllWindows()

async def main_async():
    # Start capture thread
    capture_thread = threading.Thread(target=capture_frames, daemon=True)
    capture_thread.start()

    # Run inference and display concurrently
    await asyncio.gather(inference_loop(), display_loop())

def main():
    try:
        asyncio.run(main_async())
    except KeyboardInterrupt:
        shutdown_event.set()

if __name__ == "__main__":
    # Initialize global async queue for display results
    result_queue = asyncio.Queue(maxsize=max_queue_size)
    main()
