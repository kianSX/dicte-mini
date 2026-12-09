"""A minimal offline dictation app for short notes."""

import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

MAX_SECONDS = 120
WHISPER_SAMPLE_RATE = 16000
MODEL_FILES = ("model.bin", "config.json", "tokenizer.json")
BACKGROUND = "#161b23"
TEXT = "#f2f5fa"
MUTED = "#aebbd0"


def load_model(directory: Path):
    if not directory.is_dir() or not all((directory / name).is_file() for name in MODEL_FILES):
        raise ValueError("Select a local CTranslate2 Whisper model folder with its tokenizer.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    from faster_whisper import WhisperModel

    class SingleEncodeWhisperModel(WhisperModel):
        # faster-whisper 1.2.1 encodes the first 30 s window for language detection and then
        # encodes it again for decoding, although generate_segments accepts that first output.
        _last_encoder_output = None
        _language_encoder_output = None

        def encode(self, features):
            self._last_encoder_output = super().encode(features)
            return self._last_encoder_output

        def detect_language(self, *args, **kwargs):
            self._language_encoder_output = None
            result = super().detect_language(*args, **kwargs)
            self._language_encoder_output = self._last_encoder_output
            return result

        def generate_segments(self, features, tokenizer, options, log_progress, encoder_output=None):
            if encoder_output is None:
                encoder_output = self._language_encoder_output
            self._language_encoder_output = None
            return super().generate_segments(features, tokenizer, options, log_progress, encoder_output)

    return SingleEncodeWhisperModel(str(directory.resolve()), device="cpu", compute_type="int8",
                                    local_files_only=True)


def transcribe_pcm(model, pcm: bytes | bytearray, sample_rate: int) -> str:
    import numpy as np
    import soxr

    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if sample_rate != WHISPER_SAMPLE_RATE:
        audio = soxr.resample(audio, sample_rate, WHISPER_SAMPLE_RATE)
    segments, _ = model.transcribe(audio, beam_size=3, vad_filter=True)
    return " ".join(segment.text.strip() for segment in segments if segment.text.strip())


class DictationWindow:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.model = None
        self.recording = threading.Event()
        self.results = queue.Queue()
        root.title("DictE Mini")
        root.geometry("720x510")
        root.minsize(480, 380)
        root.configure(background=BACKGROUND)
        root.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TButton", padding=(13, 9), font=("Segoe UI", 10))
        style.configure("Accent.TButton", background="#79e1c0", foreground="#10231b")
        style.map("Accent.TButton", background=[("disabled", "#303943"), ("active", "#a0f3db")],
                  foreground=[("disabled", MUTED)])

        panel = tk.Frame(root, bg=BACKGROUND, padx=27, pady=23)
        panel.pack(fill="both", expand=True)
        tk.Label(panel, text="DictE Mini", bg=BACKGROUND, fg=TEXT,
                 font=("Segoe UI", 26, "bold")).pack(anchor="w")
        tk.Label(panel, text="Offline speech to text", bg=BACKGROUND, fg=MUTED,
                 font=("Segoe UI", 11)).pack(anchor="w", pady=(0, 18))

        controls = tk.Frame(panel, bg=BACKGROUND)
        controls.pack(fill="x", pady=(0, 16))
        self.model_button = ttk.Button(controls, text="Choose model", command=self.choose_model)
        self.model_button.pack(side="left", padx=(0, 8))
        self.record_button = ttk.Button(controls, text="Record", style="Accent.TButton",
                                        command=self.start_recording, state="disabled")
        self.record_button.pack(side="left")
        self.copy_button = ttk.Button(controls, text="Copy text", command=self.copy_text, state="disabled")
        self.copy_button.pack(side="right")

        tk.Label(panel, text="Transcript", bg=BACKGROUND, fg=TEXT,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(0, 6))
        self.status = tk.StringVar(value="Choose a downloaded Whisper model folder to start.")
        self.status_label = tk.Label(panel, textvariable=self.status, bg=BACKGROUND, fg=MUTED,
                                     font=("Segoe UI", 10), anchor="w", wraplength=415, justify="left")
        self.status_label.pack(side="bottom", fill="x", pady=(12, 0))
        editor_frame = tk.Frame(panel, bg="#242d3b")
        editor_frame.pack(fill="both", expand=True)
        scrollbar = ttk.Scrollbar(editor_frame, orient="vertical")
        scrollbar.pack(side="right", fill="y")
        self.editor = tk.Text(editor_frame, bg="#242d3b", fg=TEXT, insertbackground=TEXT,
                              relief="flat", padx=13, pady=11, wrap="word", undo=True, font=("Segoe UI", 12),
                              yscrollcommand=scrollbar.set)
        self.editor.pack(side="left", fill="both", expand=True)
        scrollbar.configure(command=self.editor.yview)
        self.editor.bind("<<Modified>>", self.update_copy)
        root.after(100, self.poll_results)

    def choose_model(self):
        folder = filedialog.askdirectory(parent=self.root, title="Choose a local Whisper model")
        if not folder:
            return
        directory = Path(folder)
        self.set_busy("Loading the local model…")

        def worker():
            try:
                self.results.put(("model", load_model(directory)))
            except ValueError as error:
                self.results.put(("error", str(error)))
            except Exception as error:
                self.results.put(("error", f"The model could not be loaded ({type(error).__name__})."))

        threading.Thread(target=worker, daemon=True).start()

    def set_busy(self, message):
        self.model_button.configure(state="disabled")
        self.record_button.configure(state="disabled")
        self.status.set(message)

    def start_recording(self):
        self.recording.set()
        self.set_busy("Opening the default microphone…")
        threading.Thread(target=self.record, args=(self.model,), daemon=True).start()

    def record(self, model):
        chunks = bytearray()
        try:
            import sounddevice as sd

            sample_rate = int(sd.query_devices(kind="input")["default_samplerate"])
            with sd.RawInputStream(samplerate=sample_rate, channels=1, dtype="int16") as stream:
                self.results.put(("recording", None))
                while self.recording.is_set() and len(chunks) < sample_rate * 2 * MAX_SECONDS:
                    samples, overflowed = stream.read(max(1, sample_rate // 20))
                    if overflowed:
                        raise RuntimeError("Microphone input overflowed.")
                    chunks.extend(samples)
        except Exception as error:
            self.results.put(("error", f"Microphone capture failed ({type(error).__name__}). Check the default input device."))
            return
        finally:
            self.recording.clear()

        self.results.put(("working", None))
        try:
            transcript = transcribe_pcm(model, chunks, sample_rate) if chunks else ""
            self.results.put(("transcript", transcript))
        except Exception as error:
            self.results.put(("error", f"Transcription failed ({type(error).__name__})."))

    def stop_recording(self):
        self.recording.clear()
        self.set_busy("Finishing the recording…")

    def poll_results(self):
        while not self.results.empty():
            event, value = self.results.get_nowait()
            if event == "recording":
                self.status.set("Recording · stops automatically after 2 minutes")
                self.record_button.configure(text="Stop", command=self.stop_recording, state="normal")
                continue
            if event == "working":
                self.set_busy("Transcribing on this computer…")
                continue
            if event == "model":
                self.model = value
                self.status.set("Ready to record.")
            elif event == "transcript" and value:
                previous_text = self.editor.get("1.0", "end-1c")
                self.editor.edit_separator()
                self.editor.insert("end-1c", ("\n\n" if previous_text.strip() else "") + value)
                self.editor.edit_separator()
                self.editor.see("end-1c")
                self.status.set("Transcript ready. Edit it or copy it to the clipboard.")
            elif event == "transcript":
                self.status.set("No speech detected. You can try another recording.")
            else:
                self.status.set(value)
            self.model_button.configure(state="normal")
            self.record_button.configure(text="Record", command=self.start_recording,
                                         state="normal" if self.model is not None else "disabled")
        self.root.after(100, self.poll_results)

    def update_copy(self, _event):
        if self.editor.edit_modified():
            text = self.editor.get("1.0", "end-1c")
            self.copy_button.configure(state="normal" if text.strip() else "disabled")
            self.editor.edit_modified(False)

    def copy_text(self):
        text = self.editor.get("1.0", "end-1c")
        if not text.strip():
            return
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
        except tk.TclError:
            self.status.set("Could not copy. Select the text and try copying it again.")
        else:
            self.status.set("Copied to the clipboard.")

    def close(self):
        self.recording.clear()
        self.root.destroy()


def main():
    if sys.byteorder != "little":
        raise SystemExit("DictE Mini requires a little-endian computer.")
    root = tk.Tk()
    DictationWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
