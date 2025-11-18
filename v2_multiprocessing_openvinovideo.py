import multiprocessing
import logging
import signal
import cv2
import time
from PIL import Image
import numpy as np
from transformers import AutoProcessor
from ov_florence2_helper import OVFlorence2Model


device_value = 'GPU'
model_path = "Florence-2-base-ft"
prompt = "<CAPTION>"


def inference_worker(frame_queue, stop_event):
    """Run in a separate process: load the model and processor here, consume frames from queue and run inference."""
    # Load heavy objects inside the worker so they are not copied to child processes at import time
    model = OVFlorence2Model(model_path, device_value)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    while not stop_event.is_set():
        try:
            # wait for a frame with timeout so we can check stop_event periodically
            frame = frame_queue.get(timeout=0.5)
        except Exception:
            continue

        if frame is None:
            # sentinel received -> shutdown
            break

        try:
            # frame is an ndarray (BGR from OpenCV); convert to RGB PIL Image expected by processor
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            inputs = processor(text=prompt, images=pil_img, return_tensors="pt")
            now1 = time.time()
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=1024,
                do_sample=False,
                num_beams=3,
            )
            generated_text = processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
            parsed_answer = processor.post_process_generation(
                generated_text, task=prompt, image_size=(pil_img.width, pil_img.height)
            )
            print(f"inference time: {time.time()-now1:.2f}s, parsed: {parsed_answer}")
        except Exception as e:
            logging.exception("Error during inference: %s", e)


def capture_worker(frame_queue, stop_event, camera_index: int = 0):
    """Capture frames from camera, display locally and push to queue for inference."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        logging.error("Unable to open camera %s", camera_index)
        stop_event.set()
        return

    try:
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                logging.warning("Frame read failed")
                time.sleep(0.1)
                continue

            # display the frame in the main process' window
            cv2.imshow('live feed', frame)

            # Ensure inference always sees the most recent frame:
            # If queue is full, remove the old frame and replace it with the new one.
            try:
                frame_queue.put_nowait(frame)
            except Exception:
                try:
                    _ = frame_queue.get_nowait()
                except Exception:
                    pass
                try:
                    frame_queue.put_nowait(frame)
                except Exception:
                    # still failed: drop the frame
                    pass

            if cv2.waitKey(25) & 0xFF == ord('q'):
                stop_event.set()
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main():
    # multiprocessing primitives
    # keep only the latest frame for inference
    frame_queue = multiprocessing.Queue(maxsize=1)
    stop_event = multiprocessing.Event()

    # create processes
    p_capture = multiprocessing.Process(target=capture_worker, args=(frame_queue, stop_event, 0), daemon=True)
    p_infer = multiprocessing.Process(target=inference_worker, args=(frame_queue, stop_event), daemon=True)

    p_capture.start()
    p_infer.start()

    try:
        # wait for capture to stop (user presses q) or for either process to exit
        while p_capture.is_alive() and p_infer.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        stop_event.set()

    # signal workers to exit
    stop_event.set()
    try:
        frame_queue.put_nowait(None)
    except Exception:
        pass

    p_capture.join(timeout=2)
    p_infer.join(timeout=5)

    print("Done!")


if __name__ == "__main__":
    main()