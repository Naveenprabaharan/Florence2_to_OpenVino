import logging
import signal
import sys
import cv2
import asyncio
import base64
import os
import re
import time
# from dotenv import load_dotenv
from PIL import Image
import io
import datetime
import threading
# from groq import Groq
from collections import deque
# import mail_sender as ms
import json
import yaml
import asyncio
import threading
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor
from ov_florence2_helper import OVFlorence2Model

device_value = 'GPU'
model_path = "Florence-2-base-ft"
prompt = "<CAPTION>"
max_queue_size = 3



last_result = ""   # Overlay text shown on video
frame_lock = threading.Lock()
latest_frame = None
# For displaying mail sent message in live feed
mail_sent_display_time = 0
mail_sent_message = None
# Event for clean shutdown
shutdown_event = threading.Event()

# Configure logging to write only the first message in the required format
logging.basicConfig(
    filename="fire.log",
    format='%(asctime)s %(message)s',
    filemode='a',  # 'w' ensures the file is overwritten each run
    level=logging.INFO
)

# Create the logger object
logger = logging.getLogger()



class LimitedQueue:
    def __init__(self, max_size):
        self.queue = deque(maxlen=max_size)

    def enqueue(self, value):
        self.queue.append(value)

    def check_queue(self):
        count_ones = self.queue.count(1)
        return count_ones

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
    
def encode_frame_to_base64(frame_np):
    pil_image = Image.fromarray(cv2.cvtColor(frame_np, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode('utf-8')

async def analyze_frame(base64_image: str):
    try:
        model = OVFlorence2Model(model_path, device_value)
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

        while not shutdown_event.is_set():
            await asyncio.sleep(0.01)
            with frame_lock:
                if latest_frame is None:
                    continue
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
            parsed_answer = processor.post_process_generation(generated_text, task=prompt, image_size=(frame.shape[1], frame.shape[0]))
            print(f'parsed_answer:{parsed_answer}')
        
        return parsed_answer
    except Exception as e:
        return f"[Groq Error]: {e}"

# ###############################################
import ast

###############################################
def draw_text_box(frame, text, pos, font, scale, color, thickness):
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    x, y = pos
    overlay = frame.copy()
    cv2.rectangle(overlay, (x-5, y-h-5), (x+w+5, y+5), (0,0,0), -1)  # black box
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)  # transparency
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)
###############################################

def camera_display_loop():
    global last_result, latest_frame, mail_sent_display_time, mail_sent_message
    path = 0
    cap = cv2.VideoCapture(path)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1
    thickness = 3
    red_color = (0, 165,255)
    white_color = (255,255,255)
    while not shutdown_event.is_set():
        time.sleep(.1)
        ret, frame = cap.read()
        
        # frame = cv2.resize(frame,(464,832))
        if not ret:
            continue
        with frame_lock:
            latest_frame = frame.copy()
        print('last_result : ',last_result)
        try:
 
            lines = last_result
            y0 = 40
            dy = 40  # line spacing
            for i, line in enumerate(lines[:10]):  # show up to 10 lines
                if " NO" in line:
                    draw_text_box(frame, line, (20, y0 + i*dy), font,font_scale, white_color, thickness)
                else:
                    draw_text_box(frame, line, (20, y0 + i*dy), font, font_scale, red_color, thickness)
      
        except Exception as e:
            pass
        cv2.imshow("Live Camera Feed", cv2.resize(frame,(640,480)))
        if cv2.waitKey(1) & 0xFF == ord('q'):
            shutdown_event.set()
            break
        # Exit if window is closed by user (X mark)
        if cv2.getWindowProperty("Live Camera Feed", cv2.WND_PROP_VISIBLE) < 1:
            shutdown_event.set()
            break
    cap.release()
    cv2.destroyAllWindows()
###############################################

async def inference_loop(interval=.05):
    global last_result, latest_frame, mail_sent_display_time, mail_sent_message
    queue = LimitedQueue(max_size=50)
    while not shutdown_event.is_set():
        await asyncio.sleep(interval)
        with frame_lock:
            frame = latest_frame.copy() if latest_frame is not None else None
        if frame is not None:
            # result = await analyze_frame(encode_frame_to_base64(frame))
            print(f'latestFrame:{latest_frame}')
            result = await analyze_frame(frame)
            last_result = str(result)[:500]  # Optionally limit text length
            
                
###############################################
                
                
def main():
    
    logger.info("Saftety system Sarts!")
    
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
###############################################
    
    

if __name__ == "__main__":
    main()
