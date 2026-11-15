"""Simple offline desktop chat UI built with Python's standard Tk GUI."""
from __future__ import annotations

import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import torch

from dosllm.generate import load_checkpoint
from dosllm.registry import import_checkpoint, list_models, resolve_checkpoint


class DesktopApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("DOS-LLM — Offline Text Lab")
        root.geometry("820x620")
        root.minsize(620, 440)
        self.model = None
        self.model_id = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.status = tk.StringVar(value=f"Offline mode · device: {self.device} · no network required")
        self.model_choice = tk.StringVar()
        self._build()
        self.refresh_models()

    def _build(self):
        outer = ttk.Frame(self.root, padding=12)
        outer.pack(fill=tk.BOTH, expand=True)
        header = ttk.Frame(outer)
        header.pack(fill=tk.X)
        ttk.Label(header, text="DOS-LLM", font=("TkDefaultFont", 18, "bold")).pack(side=tk.LEFT)
        ttk.Button(header, text="Import model…", command=self.import_model).pack(side=tk.RIGHT)
        ttk.Label(outer, text="Installed model").pack(anchor=tk.W, pady=(14, 3))\n        ttk.Label(outer, text="Offline text generation · output continues your prompt; this prototype is not an instruction-tuned assistant.", wraplength=760).pack(anchor=tk.W, pady=(0, 8))
        row = ttk.Frame(outer)
        row.pack(fill=tk.X)
        self.model_box = ttk.Combobox(row, textvariable=self.model_choice, state="readonly")
        self.model_box.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.model_box.bind("<<ComboboxSelected>>", self.select_model)
        ttk.Button(row, text="Load", command=self.select_model).pack(side=tk.LEFT, padx=(8, 0))
        self.chat = tk.Text(outer, wrap=tk.WORD, state=tk.DISABLED, height=20)
        self.chat.pack(fill=tk.BOTH, expand=True, pady=12)
        self.chat.tag_configure("user", foreground="#1d5fbf")
        self.chat.tag_configure("assistant", foreground="#16804a")
        compose = ttk.Frame(outer)
        compose.pack(fill=tk.X)
        self.prompt = tk.Text(compose, height=3, wrap=tk.WORD)
        self.prompt.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.prompt.bind("<Control-Return>", lambda _event: self.send())
        self.send_button = ttk.Button(compose, text="Send", command=self.send)
        self.send_button.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(outer, textvariable=self.status).pack(anchor=tk.W, pady=(8, 0))

    def append(self, text: str, tag: str | None = None):
        self.chat.configure(state=tk.NORMAL)
        self.chat.insert(tk.END, text + "\n\n", tag)
        self.chat.see(tk.END)
        self.chat.configure(state=tk.DISABLED)

    def refresh_models(self):
        self.records = list_models()
        labels = [f'{item["id"]} — {item["name"]}' for item in self.records]
        self.model_box["values"] = labels
        if labels and not self.model_choice.get():
            self.model_choice.set(labels[0])
            self.select_model()

    def selected_record(self):
        value = self.model_choice.get()
        return next((r for r in self.records if f'{r["id"]} — {r["name"]}' == value), None)

    def select_model(self, _event=None):
        record = self.selected_record()
        if not record:
            return
        self.status.set(f'Loading {record["name"]}…')
        self.send_button.configure(state=tk.DISABLED)
        def work():
            try:
                model = load_checkpoint(resolve_checkpoint(record["id"]), self.device)
                self.root.after(0, lambda: self._loaded(record, model))
            except Exception as exc:
                self.root.after(0, lambda error=str(exc): self._load_error(error))
        threading.Thread(target=work, daemon=True).start()

    def _loaded(self, record, model):
        self.model = model
        self.model_id = record["id"]
        self.send_button.configure(state=tk.NORMAL)
        self.status.set(f'Loaded {record["name"]} · offline · {self.device}')
        self.append(f'[Model loaded: {record["name"]}]')

    def _load_error(self, error):
        self.send_button.configure(state=tk.NORMAL)
        self.status.set("Model loading failed")
        messagebox.showerror("Could not load model", error)

    def import_model(self):
        path = filedialog.askopenfilename(
            title="Select a DOS-LLM checkpoint",
            filetypes=[("DOS-LLM checkpoint", "*.pt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            record = import_checkpoint(Path(path))
            self.refresh_models()
            self.model_choice.set(f'{record["id"]} — {record["name"]}')
            self.select_model()
        except Exception as exc:
            messagebox.showerror("Import failed", str(exc))

    def send(self):
        prompt = self.prompt.get("1.0", tk.END).strip()
        if not prompt:
            return
        if self.model is None:
            messagebox.showinfo("Select a model", "Import and load a model checkpoint first.")
            return
        self.prompt.delete("1.0", tk.END)
        self.append("Prompt: " + prompt, "user")
        self.send_button.configure(state=tk.DISABLED)
        self.status.set("Generating locally…")
        model = self.model
        def work():
            try:
                tokens = torch.tensor([list(prompt.encode("utf-8"))], dtype=torch.long, device=self.device)
                with torch.inference_mode():
                    output = model.generate(tokens, max_new_tokens=160, temperature=0.8, top_k=40)
                answer = bytes(output[0].tolist()).decode("utf-8", errors="replace")
                answer = answer[len(prompt):].strip() or "(The model produced no visible continuation.)"
                self.root.after(0, lambda: self._answer(answer))
            except Exception as exc:
                self.root.after(0, lambda error=str(exc): self._answer_error(error))
        threading.Thread(target=work, daemon=True).start()

    def _answer(self, answer):
        self.append("Continuation: " + answer, "assistant")
        self.send_button.configure(state=tk.NORMAL)
        self.status.set(f"Ready · offline · {self.device}")

    def _answer_error(self, error):
        self.send_button.configure(state=tk.NORMAL)
        self.status.set("Generation failed")
        messagebox.showerror("Generation failed", error)


def main():
    root = tk.Tk()
    DesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
