import logging
import signal
import cv2
import asyncio
import time
from PIL import Image
import threading
from collections import deque
import numpy as np
from PIL import ImageDraw, ImageFont
from transformers import AutoProcessor
from ov_florence2_helper import OVFlorence2Model

# GPU - 1-2 sec
# CPU - 6-7 sec
# AUTO - 6-7 sec

device_value = 'AUTO'
model_path = "Florence-2-base-ft"
prompt = "<CAPTION>"

last_result = ""  # Overlay text shown on video
frame_lock = threading.Lock()
latest_frame = None
inference_frame = None  # Frame currently fed to inference
shutdown_event = threading.Event()

logging.basicConfig(
    filename="fire.log",
    format='%(asctime)s %(message)s',
    filemode='a',
    level=logging.INFO
)
logger = logging.getLogger()

class LimitedQueue:
    def __init__(self, max_size):
        self.queue = deque(maxlen=max_size)

    def enqueue(self, value):
        self.queue.append(value)

    def check_queue(self):
        return self.queue.count(1)

    def dequeue(self):
        if len(self.queue) > 0:
            return self.queue.popleft()
        else:
            print("Queue is empty")
            return None

    def clear_lq(self):
        self.queue.clear()

    def __str__(self):
        return str(self.queue)

def draw_text_box(frame, text, pos, font, scale, color, thickness):
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = pos
    overlay = frame.copy()
    cv2.rectangle(overlay, (x-5, y-h-5), (x+w+5, y+5), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)

def camera_display_loop():
    global last_result, latest_frame
    cap = cv2.VideoCapture(0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1
    thickness = 3
    red_color = (0, 165, 255)
    white_color = (255, 255, 255)

    while not shutdown_event.is_set():
        time.sleep(0.1)
        ret, frame = cap.read()
        if not ret:
            continue
        with frame_lock:
            global latest_frame
            latest_frame = frame.copy()

        # Print the latest inference result continuously
        print(f'Last inference result: {last_result}')

        try:
            lines = last_result if isinstance(last_result, list) else [last_result]
            y0 = 40
            dy = 40
            for i, line in enumerate(lines[:10]):
                if " NO" in line:
                    draw_text_box(frame, line, (20, y0 + i*dy), font, font_scale, white_color, thickness)
                else:
                    draw_text_box(frame, line, (20, y0 + i*dy), font, font_scale, red_color, thickness)
        except Exception:
            pass

        # Show the raw camera feed with overlay text
        cv2.imshow("Live Camera Feed", cv2.resize(frame, (640, 480)))

        # Show the frame currently used in inference, if available
        with frame_lock:
            if 'inference_frame' in globals() and inference_frame is not None:
                cv2.imshow("Inference Frame", cv2.resize(inference_frame, (640, 480)))

        if cv2.waitKey(1) & 0xFF == ord('q'):
            shutdown_event.set()
            break
        if cv2.getWindowProperty("Live Camera Feed", cv2.WND_PROP_VISIBLE) < 1:
            shutdown_event.set()
            break
    cap.release()
    cv2.destroyAllWindows()



model = OVFlorence2Model(model_path, device_value)
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

async def analyze_frame(frame):
    global inference_frame
    try:
        
        with frame_lock:
            inference_frame = frame.copy()

        inputs = processor(text=prompt, images=frame, return_tensors="pt")
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            do_sample=False,
            num_beams=3
        )
        generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
        parsed_answer = processor.post_process_generation(generated_text, task=prompt, image_size=(frame.shape[1], frame.shape[0]))

        print(f'parsed_answer: {parsed_answer}')  # Print continuously here

        return parsed_answer
    except Exception as e:
        print(f"[Groq Error]: {e}")
        return None

async def inference_loop(interval=0.05):
    global last_result, latest_frame
    while not shutdown_event.is_set():
        await asyncio.sleep(interval)
        with frame_lock:
            frame = latest_frame.copy() if latest_frame is not None else None
        if frame is not None:
            t1 = time.time()
            result = await analyze_frame(frame)
            t2 = time.time()
            print(f"Elapsed time: {t2-t1:.6f} seconds")

            if result is not None:
                last_result = str(result)[:500]

def main():
    logger.info("Safety system starts!")

    def handle_exit(signum, frame):
        shutdown_event.set()
        print(f"Received signal {signum}, shutting down...")
    signal.signal(signal.SIGINT, handle_exit)
    signal.signal(signal.SIGTERM, handle_exit)

    display_thread = threading.Thread(target=camera_display_loop, daemon=True)
    display_thread.start()

    try:
        asyncio.run(inference_loop())
    except Exception as e:
        shutdown_event.set()
        print(f"Exception: {e}")

    display_thread.join()

if __name__ == "__main__":
    main()
