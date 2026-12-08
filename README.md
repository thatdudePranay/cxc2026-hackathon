# ProximusAI

**Real-time audio navigation for blind and low-vision users.** Built at the [CxC 2026 AI Hackathon](https://cxc-2026-ai-hackathon.devpost.com/).

[Demo video and Devpost](https://devpost.com/software/proximus-ai)

ProximusAI uses a camera to watch the path ahead. It warns the user when people or vehicles get too close, and it answers spoken questions like "Where is the exit?" by reading the signs and text in view. Everything is spoken out loud, and each warning plays from the side the object is on.

## Why we built it

Canes, tactile paving and braille signs are still the main tools for getting around without sight. They tell you what is right in front of your feet. They don't tell you that a bike is coming from the left, or what the sign across the hallway says. Some of us have family and friends with impaired vision, and we wanted to build something that covers that gap.

## Features

- **Collision warnings.** Tracks people, cars, buses, motorcycles, trucks and other hazards. Estimates how far away they are and how fast they are closing in, then speaks a warning before impact.
- **Directional audio.** Warnings are panned left or right to match where the object is, so the user knows which way to move.
- **Ask about your surroundings.** Hold the spacebar and ask a question. The assistant reads visible text, combines it with what the camera sees, and replies with a short instruction like "The Rexall is on your left, walk forward."
- **A natural voice.** ElevenLabs voices make the assistant calm and easy to listen to.

## How it works

<p align="center">
  <img src="docs/architecture.svg" width="100%" alt="ProximusAI architecture: YOLOv8n and MiDaS perception, per-object geometry and tracking, alert gate, OCR and Whisper query path into Gemini, and spatially panned ElevenLabs audio">
</p>

Two loops run side by side.

**Vision loop (every frame).** YOLOv8n finds objects in the frame. MiDaS turns the same frame into a depth map, so each object gets a distance in metres and an angle from center. Tracking that distance over time gives approach speed and time to impact. When a critical object is about to reach the user, Gemini writes a short warning and ElevenLabs speaks it from the object's side.

**Question loop (on demand).** The user holds space and speaks. Whisper turns the speech into text. PaddleOCR scans the current frame for signs and labels. Gemini gets the question, the text it found, and a list of nearby objects with their distance and direction. It replies in under 20 words.

OCR only runs when the user asks something. That keeps the vision loop fast enough to run on a laptop CPU.

## Tech stack

| Part | Tool |
|------|------|
| Object detection | YOLOv8n (Ultralytics) |
| Depth estimation | MiDaS small, with a pinhole-camera fallback |
| Text reading | PaddleOCR |
| Speech to text | OpenAI Whisper (Deepgram also supported) |
| Reasoning | Gemini 2.5 Flash |
| Text to speech | ElevenLabs, with stereo panning via pydub |
| Video and UI | OpenCV, CustomTkinter |

## Getting started

**You need:** Python 3.11+, a webcam, [ffmpeg](https://ffmpeg.org/download.html), and API keys for Gemini and ElevenLabs.

```bash
git clone https://github.com/thatdudePranay/cxc2026-hackathon.git
cd cxc2026-hackathon
pip install -r requirements3.txt
pip install openai-whisper customtkinter
```

Copy `.env.example` to `.env` and add your keys:

```
GEMINI_API_KEY=your_key
ELEVENLABS_API_KEY=your_key
```

Check that the camera, models and keys all work:

```bash
python test_main2.py
```

Then run it:

```bash
python main2.py          # OpenCV window
python main2_modern.py   # desktop app with live transcript
```

**Controls:** hold **SPACE** to ask a question and release to send. Press **q** to quit. Warnings play on their own.

**Tips**
- To use your phone as the camera, install DroidCam and set `CAMERA_INDEX` in `config.py`.
- If you have an NVIDIA GPU, set `YOLO_DEVICE = "cuda"` in `config.py`. MiDaS uses the GPU on its own when one is available.

## Project structure

```
docs/architecture.svg  System diagram
main2.py               Main loop: camera, alerts, push-to-talk
main2_modern.py        Desktop UI version
config.py              Camera, thresholds and model settings
core/
  vision.py            YOLO + MiDaS: distance, angle, tracking, collisions
  collision_detection.py
  depth_estimation.py
utils/
  interpret.py         Gemini prompts for answers and warnings
  ocr_engine.py        PaddleOCR wrapper
  audio_input.py       Whisper speech to text
  audio_input_deep.py  Deepgram speech to text
  audio_output.py      ElevenLabs TTS with left/right panning
test_main2.py          Setup check
```

## What's next

- Run on smart glasses like Ray-Ban Meta, which already have a camera and speakers.
- Remember landmarks, so the assistant can guide users back to places they have been before.

## Team

- Pranay Subramanian ([@thatdudePranay](https://github.com/thatdudePranay))
- Shayan Jalali ([@shayankjalali](https://github.com/shayankjalali))
- Neil Zhang ([@neilhaoyuan](https://github.com/neilhaoyuan))
- Milind Maheshwari ([@MilindMaheshwari](https://github.com/MilindMaheshwari))