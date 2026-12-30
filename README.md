# Dhwani Drishti

A cane tells a blind person what is at their feet. It can't tell them about the
pillar in the middle of the corridor, or the group of people who have stopped in
their path.

Dhwani Drishti runs in the phone browser, nothing to install. You hold the phone
at chest height and walk. Objects in front of you become tones in your ears -
left, right, near, far - and one tap tells you what something is.

Built for 13th Protocol: An AI Hackathon 2026.

## How it works

    phone camera  ->  FastAPI  ->  YOLOv8 detector  ->  numbers  ->  Web Audio tones
                                        |
                                        +->  vision model  ->  spoken label (on tap)

1. The page grabs a frame about twice a second and shrinks it to 320px wide.
2. `POST /detect` runs a small YOLOv8 model and returns each object as a box.
3. The browser turns each box into a tone:
   - horizontal centre -> stereo pan (left / right)
   - box height -> pitch and pulse rate (far / near)
   - box area -> loudness (small / fills the view)
4. `POST /label` sends the same frame to a vision model and speaks one short
   label. It only runs when the user taps.

Tones instead of speech, because speech takes a second per sentence and would
talk over traffic, footsteps and voices the user still needs to hear.

## Running it

Backend:

    cd backend
    pip install -r ../requirements.txt
    export OPENAI_API_KEY=...        # optional, only needed for spoken labels
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

Frontend:

    cd frontend
    python3 -m http.server 5500

Then open `http://<your-laptop-ip>:5500` on the phone. Camera access needs
HTTPS or localhost, so for a real phone test either serve it over a tunnel or
deploy the frontend to a static host.

## Fallbacks (on purpose)

- If `ultralytics` is not installed, `/detect` returns a fixed set of boxes so
  the audio side can still be built and demoed.
- If `OPENAI_API_KEY` is missing or the call fails, `/label` returns
  "object ahead" instead of breaking.
- `/health` reports whether the real model is loaded.

This matters at the venue: the demo should not die because the Wi-Fi did.

## What it does not do

- It cannot feel a kerb, a step or a pothole. That is the cane's job.
- It cannot see glass, wires, or anything below chest height.
- Distance is estimated from how tall the box is, not measured. It tells you
  nearer or farther, not centimetres.
- It needs a network connection, because the model runs on the server.

It complements a cane. It does not replace one.

## Files

    backend/main.py      FastAPI app: /detect, /label, /health
    frontend/index.html  camera capture, audio mapping, speech
    requirements.txt     python packages

## Next

- labels in Indian languages
- on-device model so it works offline
- tune the audio mapping with blind volunteers, not by guessing
