# DictE Mini

A small Windows side project for turning spoken notes into editable text. Choose a local Whisper model, record a short note, and copy the transcript into whatever you are working on.

## Run on Windows

You will need x86-64 Python 3.12 with Tkinter and a microphone. The transcription engine uses the Microsoft Visual C++ runtime (see the [CTranslate2 requirements](https://opennmt.net/CTranslate2/installation.html)). From the project folder in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\hf.exe download Systran/faster-whisper-base --local-dir models/faster-whisper-base
.\.venv\Scripts\python.exe dicte_mini.py
```

Choose `models/faster-whisper-base` in the app, or select an existing CTranslate2 Whisper model folder containing `model.bin`, `config.json`, and `tokenizer.json`. Click **Record**, speak, then click **Stop**. Edit the result and use **Copy text**. Each new recording is appended to the transcript. Recordings are limited to two minutes.

## Local processing

Installing dependencies and downloading a model require internet access. With a model in place, the app transcribes on the CPU using [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and captures microphone input using [sounddevice](https://python-sounddevice.readthedocs.io/). The app keeps the recording and transcript in memory and does not write a recording or transcript history to disk. **Copy text** sends the result to your system clipboard, where your operating system may retain it. Models are downloaded separately.
