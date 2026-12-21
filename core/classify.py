
from sentence_transformers import SentenceTransformer, util


def classify_intent(text_queue, intent_queue):
 
    model = SentenceTransformer('./models/all-MiniLM-L6-v2', local_files_only=True)

    routes = {
        "REQ_CLEARANCE": [
            "clearance I F R to with Information"
            "clearance delivery, IFR to destination with information",
            "location clearance, callsign, IFR to location, with Information ATIS"
            "requesting IFR clearance to destination with information bravo",
            "ready to copy IFR clearance to airport",
            "IFR to destination with current ATIS",
            "picking up IFR clearance to airport",
            "location Clearance, callsign, IFR TO destination, with Information alpha"
        ],
        "REQ_TAXI" : [
            "request taxi for departure",
            "ready to taxi with information",
            "request taxi to the active runway"
        ] ,

        "REQ_TAKEOFF": [
            "holding short ready for departure",
            "ready for takeoff runway",
            "request departure"
        ],

        "REQ_TRANSITION": [
            "request airspace transition",
            "request transition through your airspace"
        ]
    }


    # pre compute embeddings
    route_embeddings = {
        intent: model.encode(phrases, convert_to_tensor=True)
        for intent, phrases in routes.items()
    }

    while True:

        text = text_queue.get()
        text_embedding = model.encode(text, convert_to_tensor=True)
        best_intent = "UNKOWN"
        best_score = 0.0

        for intent, embeddings in route_embeddings.items():
            scores = util.cos_sim(text_embedding, embeddings).max().item()
            if scores > best_score:
                best_score = scores
                best_intent = intent

        intent_queue.put((best_intent, best_score))
