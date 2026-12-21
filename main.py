import sounddevice as sd
import numpy as np
from threading import Lock
from pynput import keyboard, mouse
from multiprocessing import Process, Queue
import sounddevice as sd
from core.transcribe import transcribe_audio
from core.classify import classify_intent
from core.atc import generate_response, play_response


def semantic_intent_router(text):

    pass

def audio_callback(indata, frames, time_info, status):
    with recording_lock:
        if recording:
            audio_chunks.append(indata.copy())


def on_click(x, y, button, pressed):
    global recording, audio_chunks
    if pressed:
        if button == mouse.Button.middle:
            print("Recording...")
            with recording_lock:
                if not recording:
                    audio_chunks = []
                    recording = True
    elif not pressed:
        if button == mouse.Button.middle:
            with recording_lock:
                if not recording:
                    return
                recording = False
                chunks = audio_chunks.copy()
                raw_audio = np.concatenate(chunks, axis=0)[:,0].astype(np.float32)
                raw_audio_queue.put(raw_audio)
                print(raw_audio.shape)
                print("Recording stopped. Audio chunk sent for transcription")

def on_press(key):
    global recording, audio_chunks

    # quit the program if 'esc' is pressed
    if key == keyboard.Key.esc:
        on_release(keyboard.KeyCode.from_char("r"))
        print("Quitting.")
        return False
    
def on_release(key):
    global recording
    global raw_audio_queue
    if key == mouse.Button.middle:
        with recording_lock:
            if not recording:
                return
            recording = False
            chunks = audio_chunks.copy()
            raw_audio = np.concatenate(chunks, axis=0)[:,0].astype(np.float32)
            raw_audio_queue.put(raw_audio)
            print(raw_audio.shape)
            print("Recording stopped. Audio chunk sent for transcription")


def kill_processes(processes):
    for process in processes:
        process.terminate()
        print("Terminated process:", process.name)

if __name__ == "__main__":
    print(list(np.load("voices-v1.0.bin").keys()))

    # define the queues for inter-process communication
    raw_audio_queue = Queue()
    text_queue = Queue()
    intent_queue = Queue()
    response_text_queue = Queue()

    # define recording parameters
    fs = 16000
    recording = False
    audio_chunks = []
    recording_lock = Lock()


    # setup and start the processes
    transcribe_process = Process(target=transcribe_audio, args=["whisper-large-v3-turbo", raw_audio_queue, text_queue])
    transcribe_process.start()
    
    intent_classify_process = Process(target=classify_intent, args=[text_queue, intent_queue])
    intent_classify_process.start()
    
    generate_response_process = Process(target=generate_response, args=[intent_queue, response_text_queue])
    generate_response_process.start()
    
    play_response_process = Process(target=play_response, args=[response_text_queue])
    play_response_process.start()


    print("Hold 'middle mouse button' to record; release it to transcribe. Press 'esc' to quit.")

    # start the audio input stream and the mouse/keyboard listeners
    with sd.InputStream(samplerate=fs, channels=1, callback=audio_callback):
        with mouse.Listener(on_click=on_click, on_release=on_release) as mouse_listener:
            with keyboard.Listener(on_press=on_press, on_release=on_release) as listener:
                listener.join()

    
    kill_processes([transcribe_process, intent_classify_process, generate_response_process, play_response_process])

