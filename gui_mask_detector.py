"""Enhanced Face Mask Detection GUI with modern design and improved UX."""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model

# Keep paths relative so the app works no matter where the repo lives.
PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "mask_model.h5"
CLASS_INDEX_PATH = PROJECT_ROOT / "class_indices.json"
IMG_SIZE = (128, 128)


class MaskDetectorApp:
    """Enhanced GUI application with modern design and improved features."""

    def __init__(self, master: tk.Tk) -> None:
        self.master = master
        self.master.title("🛡️ Face Mask Detection System")
        
        # Window dimensions and centering
        window_width = 1000
        window_height = 750
        screen_width = master.winfo_screenwidth()
        screen_height = master.winfo_screenheight()
        center_x = int(screen_width / 2 - window_width / 2)
        center_y = int(screen_height / 2 - window_height / 2)
        self.master.geometry(f"{window_width}x{window_height}+{center_x}+{center_y}")
        self.master.resizable(True, True)
        self.master.minsize(900, 650)
        
        # Enhanced modern color scheme
        self.colors = {
            "bg_primary": "#0f1419",
            "bg_secondary": "#1a2332",
            "bg_card": "#252d3a",
            "accent": "#ff4757",
            "success": "#2ed573",
            "warning": "#ffa502",
            "info": "#5352ed",
            "text_primary": "#ffffff",
            "text_secondary": "#a4b0be",
            "button_bg": "#5352ed",
            "button_hover": "#6c5ce7",
            "button_clear": "#747d8c",
            "button_clear_hover": "#57606f",
            "border": "#2f3542",
        }
        
        self.master.configure(bg=self.colors["bg_primary"])
        
        # State variables
        self.current_image_path: str | None = None
        self.current_photo: ImageTk.PhotoImage | None = None
        
        # Create UI
        self._create_ui()
        
        # Initialize model
        self.model = self._load_model()
        self.class_indices = self._load_class_indices()
        self.no_mask_is_positive = self._infer_positive_label()
        
        # Confidence bar variables
        self.confidence_frame = None
        self.confidence_bar = None
        
        if self.model is None:
            self.browse_button.config(state=tk.DISABLED, bg="#666666")
            self.status_label.config(
                text="❌ Model file missing. Train the model before using the GUI.",
                fg=self.colors["accent"],
            )
        else:
            self.status_label.config(
                text="✓ System ready. Click 'Browse Image' to start detection.",
                fg=self.colors["success"],
            )

    def _create_ui(self) -> None:
        """Create the complete user interface."""
        # Main container
        main_container = tk.Frame(self.master, bg=self.colors["bg_primary"])
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Header section
        self._create_header(main_container)
        
        # Content area - split layout
        content_frame = tk.Frame(main_container, bg=self.colors["bg_primary"])
        content_frame.pack(fill=tk.BOTH, expand=True, pady=(20, 0))
        
        # Left panel - Image
        self._create_image_panel(content_frame)
        
        # Right panel - Results and controls
        self._create_results_panel(content_frame)

    def _create_header(self, parent: tk.Frame) -> None:
        """Create the header section."""
        header = tk.Frame(parent, bg=self.colors["bg_secondary"], relief=tk.FLAT)
        header.pack(fill=tk.X, pady=(0, 20))
        
        header_content = tk.Frame(header, bg=self.colors["bg_secondary"])
        header_content.pack(pady=25, padx=30)
        
        title = tk.Label(
            header_content,
            text="🛡️ Face Mask Detection",
            font=("Segoe UI", 30, "bold"),
            fg=self.colors["text_primary"],
            bg=self.colors["bg_secondary"],
        )
        title.pack()
        
        subtitle = tk.Label(
            header_content,
            text="AI-Powered Safety Check System",
            font=("Segoe UI", 12),
            fg=self.colors["text_secondary"],
            bg=self.colors["bg_secondary"],
        )
        subtitle.pack(pady=(8, 0))

    def _create_image_panel(self, parent: tk.Frame) -> None:
        """Create the image display panel."""
        image_frame = tk.Frame(parent, bg=self.colors["bg_secondary"], relief=tk.FLAT)
        image_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Panel title
        panel_title = tk.Label(
            image_frame,
            text="Image Preview",
            font=("Segoe UI", 14, "bold"),
            fg=self.colors["text_primary"],
            bg=self.colors["bg_secondary"],
        )
        panel_title.pack(pady=(20, 15), anchor=tk.W, padx=20)
        
        # Image card
        self.image_card = tk.Frame(
            image_frame,
            bg=self.colors["bg_card"],
            relief=tk.FLAT,
        )
        self.image_card.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 20))
        
        self.image_panel = tk.Label(
            self.image_card,
            text="📷\n\nNo image selected\n\nClick 'Browse Image' to upload and analyze",
            font=("Segoe UI", 14),
            fg=self.colors["text_secondary"],
            bg=self.colors["bg_card"],
            width=50,
            height=20,
            justify=tk.CENTER,
        )
        self.image_panel.pack(expand=True, fill=tk.BOTH, padx=15, pady=15)

    def _create_results_panel(self, parent: tk.Frame) -> None:
        """Create the results and controls panel."""
        results_frame = tk.Frame(parent, bg=self.colors["bg_secondary"], relief=tk.FLAT, width=380)
        results_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        results_frame.pack_propagate(False)
        
        # Results section
        results_title = tk.Label(
            results_frame,
            text="Detection Results",
            font=("Segoe UI", 14, "bold"),
            fg=self.colors["text_primary"],
            bg=self.colors["bg_secondary"],
        )
        results_title.pack(pady=(20, 15), anchor=tk.W, padx=20)
        
        # Results card
        results_card = tk.Frame(results_frame, bg=self.colors["bg_card"], relief=tk.FLAT)
        results_card.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 20))
        
        self.result_frame = tk.Frame(results_card, bg=self.colors["bg_card"])
        self.result_frame.pack(pady=25, padx=20, fill=tk.X)
        
        self.result_label = tk.Label(
            self.result_frame,
            text="Ready to detect",
            font=("Segoe UI", 20, "bold"),
            fg=self.colors["text_secondary"],
            bg=self.colors["bg_card"],
        )
        self.result_label.pack(pady=(0, 15))
        
        # Controls section
        controls_title = tk.Label(
            results_frame,
            text="Controls",
            font=("Segoe UI", 14, "bold"),
            fg=self.colors["text_primary"],
            bg=self.colors["bg_secondary"],
        )
        controls_title.pack(pady=(10, 15), anchor=tk.W, padx=20)
        
        # Buttons container
        buttons_frame = tk.Frame(results_frame, bg=self.colors["bg_secondary"])
        buttons_frame.pack(fill=tk.X, padx=20, pady=(0, 20))
        
        # Browse button
        self.browse_button = tk.Button(
            buttons_frame,
            text="📁 Browse Image",
            font=("Segoe UI", 12, "bold"),
            bg=self.colors["button_bg"],
            fg="white",
            activebackground=self.colors["button_hover"],
            activeforeground="white",
            relief=tk.FLAT,
            padx=25,
            pady=12,
            cursor="hand2",
            command=self.load_and_predict_image,
        )
        self.browse_button.pack(fill=tk.X, pady=(0, 10))
        self.browse_button.bind("<Enter>", lambda e: self.browse_button.config(bg=self.colors["button_hover"]))
        self.browse_button.bind("<Leave>", lambda e: self.browse_button.config(bg=self.colors["button_bg"]))
        
        # Clear button
        clear_button = tk.Button(
            buttons_frame,
            text="🗑️ Clear",
            font=("Segoe UI", 12, "bold"),
            bg=self.colors["button_clear"],
            fg="white",
            activebackground=self.colors["button_clear_hover"],
            activeforeground="white",
            relief=tk.FLAT,
            padx=25,
            pady=12,
            cursor="hand2",
            command=self.clear_all,
        )
        clear_button.pack(fill=tk.X)
        clear_button.bind("<Enter>", lambda e: clear_button.config(bg=self.colors["button_clear_hover"]))
        clear_button.bind("<Leave>", lambda e: clear_button.config(bg=self.colors["button_clear"]))
        
        # Status label
        self.status_label = tk.Label(
            results_frame,
            text="",
            font=("Segoe UI", 10),
            fg=self.colors["text_secondary"],
            bg=self.colors["bg_secondary"],
            wraplength=340,
            justify=tk.LEFT,
        )
        self.status_label.pack(pady=(0, 20), padx=20, anchor=tk.W)

    def _load_model(self):
        """Load the trained Keras model from disk."""
        if not MODEL_PATH.exists():
            return None
        try:
            return load_model(MODEL_PATH)
        except Exception as exc:
            messagebox.showerror("Model Error", f"Failed to load model:\n{exc}")
            return None

    def _load_class_indices(self) -> dict[str, int]:
        """Load the class index mapping."""
        if CLASS_INDEX_PATH.exists():
            try:
                with CLASS_INDEX_PATH.open("r", encoding="utf-8") as fp:
                    data = json.load(fp)
                return {str(k): int(v) for k, v in data.items()}
            except Exception:
                pass
        return {"with_mask": 0, "without_mask": 1}

    def _infer_positive_label(self) -> bool:
        """Determine whether the model's output represents 'No Mask' probability."""
        label_for_one = None
        for label, idx in self.class_indices.items():
            if idx == 1:
                label_for_one = label.lower()
                break

        if label_for_one is None:
            return True

        if "without" in label_for_one or "no" in label_for_one:
            return True
        if "mask" in label_for_one:
            return False
        return True

    def load_and_predict_image(self) -> None:
        """Handle image selection, display, and prediction."""
        if self.model is None:
            messagebox.showwarning("Model Not Ready", "Please train the model and restart the app.")
            return

        filetypes = [
            ("Image files", "*.jpg;*.jpeg;*.png;*.bmp;*.gif"),
            ("JPEG", "*.jpg;*.jpeg"),
            ("PNG", "*.png"),
            ("Bitmap", "*.bmp"),
            ("All files", "*.*"),
        ]
        filepath = filedialog.askopenfilename(title="Choose an image", filetypes=filetypes)
        if not filepath:
            return

        try:
            # Validate and load image
            test_img = Image.open(filepath)
            test_img.verify()
            image = Image.open(filepath).convert("RGB")
            
            self.current_image_path = filepath
            self.status_label.config(
                text=f"📂 Loading: {Path(filepath).name}...",
                fg=self.colors["info"],
            )
            self.master.update()
            
            # Display image
            self._display_image(image)
            
            # Show analyzing status
            self.result_label.config(text="Analyzing...", fg=self.colors["info"])
            self.master.update()
            
            # Predict
            prediction = self._predict(image)
            self._update_result(prediction, Path(filepath).name)
            
        except Exception as exc:
            messagebox.showerror("Image Error", f"Failed to process image:\n{exc}")
            self.status_label.config(
                text="❌ Error loading image",
                fg=self.colors["accent"],
            )

    def _display_image(self, image: Image.Image) -> None:
        """Display image maintaining aspect ratio."""
        try:
            self.image_panel.update_idletasks()
            available_width = max(self.image_panel.winfo_width(), 500)
            available_height = max(self.image_panel.winfo_height(), 350)
            
            img_width, img_height = image.size
            img_aspect = img_width / img_height
            available_aspect = available_width / available_height
            
            if img_aspect > available_aspect:
                new_width = available_width - 30
                new_height = int(new_width / img_aspect)
            else:
                new_height = available_height - 30
                new_width = int(new_height * img_aspect)
            
            display_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            self.current_photo = ImageTk.PhotoImage(display_image)
            self.image_panel.config(image=self.current_photo, text="", bg=self.colors["bg_card"])
            
        except Exception as e:
            messagebox.showerror("Display Error", f"Failed to display image:\n{str(e)}")

    def _predict(self, image: Image.Image) -> float:
        """Preprocess image and return no-mask probability."""
        img_resized = image.resize(IMG_SIZE, Image.Resampling.LANCZOS)
        array = np.array(img_resized, dtype="float32") / 255.0
        array = np.expand_dims(array, axis=0)
        raw_prob = float(self.model.predict(array, verbose=0)[0][0])
        
        # Debug: print raw model output
        print(f"[DEBUG] Raw model output: {raw_prob:.4f}")
        print(f"[DEBUG] Class mapping - with_mask: {self.class_indices.get('with_mask', 'N/A')}, without_mask: {self.class_indices.get('without_mask', 'N/A')}")
        print(f"[DEBUG] no_mask_is_positive: {self.no_mask_is_positive}")

        if self.no_mask_is_positive:
            no_mask_prob = raw_prob
        else:
            no_mask_prob = 1.0 - raw_prob
        
        print(f"[DEBUG] Calculated no_mask_probability: {no_mask_prob:.4f}")
        return no_mask_prob

    def _update_result(self, no_mask_probability: float, filename: str) -> None:
        """Update UI with prediction results."""
        mask_probability = 1.0 - no_mask_probability
        max_confidence = max(no_mask_probability, mask_probability)
        
        # Clear previous confidence bar
        if self.confidence_frame:
            self.confidence_frame.destroy()
        
        # Create confidence bar frame
        self.confidence_frame = tk.Frame(self.result_frame, bg=self.colors["bg_card"])
        self.confidence_frame.pack(pady=10, fill=tk.X)
        
        # Check for unknown/invalid images (low confidence)
        if max_confidence < 0.60:
            result_text = "⚠️ Invalid Image"
            result_color = self.colors["warning"]
            probability = max_confidence * 100
            icon = "⚠️"
            status_text = f"⚠️ Upload a valid photo"
            detail_text = "Please upload a clear face image\nfrom the dataset."
        elif no_mask_probability >= 0.5:
            # No mask detected
            result_text = "❌ No Mask Detected"
            result_color = self.colors["accent"]
            probability = no_mask_probability * 100
            icon = "⚠️"
            status_text = f"⚠️ Analysis complete: {filename}"
            detail_text = f"Confidence: {probability:.1f}%\n(No Mask: {probability:.1f}% | Mask: {mask_probability*100:.1f}%)"
        else:
            # Mask detected
            result_text = "✅ Mask Detected"
            result_color = self.colors["success"]
            probability = mask_probability * 100
            icon = "🛡️"
            status_text = f"✓ Analysis complete: {filename}"
            detail_text = f"Confidence: {probability:.1f}%\n(Mask: {probability:.1f}% | No Mask: {no_mask_probability*100:.1f}%)"
        
        # Update result label
        self.result_label.config(text=result_text, fg=result_color)
        
        # Confidence/detail label
        conf_label = tk.Label(
            self.confidence_frame,
            text=detail_text,
            font=("Segoe UI", 11),
            fg=self.colors["text_primary"],
            bg=self.colors["bg_card"],
            justify=tk.CENTER,
        )
        conf_label.pack(pady=(0, 10))
        
        # Progress bar container
        bar_container = tk.Frame(
            self.confidence_frame,
            bg=self.colors["bg_secondary"],
            height=28,
            relief=tk.SUNKEN,
            borderwidth=1,
        )
        bar_container.pack(fill=tk.X, pady=5)
        bar_container.pack_propagate(False)
        
        # Progress bar color
        bar_color = (
            self.colors["success"] if probability >= 80
            else self.colors["warning"] if probability >= 60
            else self.colors["accent"]
        )
        
        self.confidence_bar = tk.Canvas(
            bar_container,
            width=0,
            height=28,
            bg=self.colors["bg_secondary"],
            highlightthickness=0,
        )
        self.confidence_bar.pack(fill=tk.BOTH, expand=True)
        
        # Animate bar fill
        self._animate_confidence_bar(probability, bar_color)
        
        # Update status
        self.status_label.config(text=status_text, fg=result_color)

    def _animate_confidence_bar(self, target_percent: float, color: str, current: float = 0.0) -> None:
        """Animate confidence bar filling."""
        bar_width = 320
        if current < target_percent:
            width = int((current / 100) * bar_width)
            self.confidence_bar.delete("all")
            self.confidence_bar.create_rectangle(0, 0, width, 28, fill=color, outline="")
            self.master.after(15, lambda: self._animate_confidence_bar(target_percent, color, current + 3.0))
        else:
            width = int((target_percent / 100) * bar_width)
            self.confidence_bar.delete("all")
            self.confidence_bar.create_rectangle(0, 0, width, 28, fill=color, outline="")

    def clear_all(self) -> None:
        """Clear all data and reset the interface."""
        self.current_image_path = None
        self.current_photo = None
        
        # Reset image display
        self.image_panel.config(
            image="",
            text="📷\n\nNo image selected\n\nClick 'Browse Image' to upload and analyze",
            bg=self.colors["bg_card"],
        )
        
        # Reset results
        self.result_label.config(
            text="Ready to detect",
            fg=self.colors["text_secondary"],
        )
        
        # Clear confidence bar
        if self.confidence_frame:
            self.confidence_frame.destroy()
            self.confidence_frame = None
        
        # Reset status
        self.status_label.config(
            text="✓ Cleared. Ready for new image.",
            fg=self.colors["success"],
        )


def main() -> None:
    """Launch the Tkinter application."""
    root = tk.Tk()
    app = MaskDetectorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
