
from kokoro_onnx import Kokoro

def generate_response(intent_queue, response_text_queue):

    while True:
      
        intent, score = intent_queue.get()
        print(intent, score)
        if score < 0.4:
            response = "Sorry, I didn't understand your request. Please repeat."
            response_text_queue.put(response)
            continue

        # Here you can add logic to generate a response based on the intent
        if intent == "REQ_TAXI":
            response = "Taxi approved. Proceed to the active runway."
        elif intent == "REQ_TAKEOFF":
            response = "Takeoff approved. Cleared for departure."
        elif intent == "REQ_TRANSITION":
            response = "Transition approved. Maintain current altitude."
        elif intent == "REQ_CLEARANCE":
            response = "call sign, clearance, cleart to airport via departure..."
        else:
            response = "Sorry, I didn't understand your request. Please repeat."
        
        response_text_queue.put(response)


def play_response(response_text_queue):
    import sounddevice as sd
    sd._terminate()
    sd._initialize()
    ko = Kokoro("kokoro-v1.0.onnx", "voices-v1.0.bin")
    while True:
    
        response_text = response_text_queue.get()
        samples, sample_rate = ko.create(response_text,
                                voice="am_eric",
                                speed=1.0,
                                lang="en-us")
        
        sd.play(samples, samplerate=sample_rate)
        sd.wait()
