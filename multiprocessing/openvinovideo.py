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

device_value = 'GPU'
model_path = "Florence-2-base-ft"
prompt = "<CAPTION>"

model = OVFlorence2Model(model_path, device_value)
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)


def inference_script(frame):
    inputs = processor(text=prompt, images=frame, return_tensors="pt")
    now1 = time.time()
    generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            do_sample=False,
            num_beams=3
        )
    time.sleep(2)
    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
    parsed_answer = processor.post_process_generation(generated_text, task=prompt, image_size=(frame.shape[1], frame.shape[0]))
    print(f' time: {time.time()-now1}')

    print(f'parsed_answer: {parsed_answer}')
    
cap = cv2.VideoCapture(0)
 
while True:
    ret, frame = cap.read()
    inference_script(frame)
    cv2.imshow('live feed', frame)

    # waits for user to press any key
    # (this is necessary to avoid Python kernel form crashing)
    if cv2.waitKey(25) & 0xFF == ord('q'):
            break


cap.release()
cv2.destroyAllWindows()