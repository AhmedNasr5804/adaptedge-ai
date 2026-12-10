# Narration voices

- English: `en-US-AndrewNeural`; Arabic: `ar-EG-ShakirNeural`. Both are Microsoft Azure/Edge neural voices,
  synthesized with the open-source `edge-tts` client (LGPL-3.0, which talks to the Edge "Read aloud" service).
- `edge-tts` uses a consumer read-aloud endpoint, not a paid Azure Speech subscription. Microsoft does not
  publish an explicit commercial-use licence for audio made this way. We use it only for a non-commercial
  academic competition video, and say in the video credits that the narration is synthetic.
- If the video is ever used commercially, regenerate the narration with Azure Speech (paid, licensed) or
  Gemini TTS under the Gemini API terms.
- No music is used.
