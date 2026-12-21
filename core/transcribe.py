
import numpy as np
import mlx_whisper
from core.shared import MLX_MODELS
from core.clean import clean_text

def transcribe_audio(model_name, audio_queue, text_queue):
    
    #repo_id = MLX_MODELS.get(model_name, model_name)
    # jump start the model to avoid the first transcription being slow
    result = mlx_whisper.transcribe(np.zeros((16000,), dtype=np.float32), path_or_hf_repo=r"./models/"+model_name)

    while True:

        raw_audio = audio_queue.get()
        result = mlx_whisper.transcribe(raw_audio, path_or_hf_repo=r"./models/"+model_name)
        language = result.get("language", "unknown")
        print(result["text"])
        text_queue.put(result["text"])

