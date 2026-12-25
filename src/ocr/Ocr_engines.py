import os

import cv2
from PIL import Image

from Segment_lines import segment_lines

TESSERACT_SCALE = 0.5
TROCR_BATCH = 8
GUARD_MAX_TOKENS = 64
GUARD_NO_REPEAT = 3
WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


class TesseractEngine:
    name = "tesseract"

    def __init__(self, psm=7):
        import pytesseract
        command = os.environ.get("TESSERACT_CMD")
        if not command and os.name == "nt" and os.path.exists(WINDOWS_TESSERACT):
            command = WINDOWS_TESSERACT
        if command:
            pytesseract.pytesseract.tesseract_cmd = command
        self.pytesseract = pytesseract
        self.psm = psm

    def read_lines(self, line_images):
        texts = []
        for img in line_images:
            padded = cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
            small = cv2.resize(padded, None, fx=TESSERACT_SCALE, fy=TESSERACT_SCALE,
                               interpolation=cv2.INTER_AREA)
            texts.append(self.pytesseract.image_to_string(small, config=f"--psm {self.psm}").strip())
        return texts


class TrocrEngine:
    name = "trocr"

    def __init__(self, model_name="microsoft/trocr-base-handwritten", device=None,
                 num_beams=None, guard=False, quantize=False):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.torch = torch
        self.num_beams = num_beams
        self.guard = guard
        if quantize:
            device = "cpu"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        if quantize:
            self.model = torch.ao.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8)

    def read_lines(self, line_images):
        pil_images = []
        for img in line_images:
            padded = cv2.copyMakeBorder(img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
            pil_images.append(Image.fromarray(padded).convert("RGB"))

        texts = []
        for start in range(0, len(pil_images), TROCR_BATCH):
            batch = pil_images[start:start + TROCR_BATCH]
            pixel_values = self.processor(images=batch, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(self.device)
            options = {"max_new_tokens": 96}
            if self.guard:
                options = {"max_new_tokens": GUARD_MAX_TOKENS, "no_repeat_ngram_size": GUARD_NO_REPEAT}
            if self.num_beams:
                options["num_beams"] = self.num_beams
            with self.torch.no_grad():
                generated = self.model.generate(pixel_values, **options)
            texts.extend(t.strip() for t in
                         self.processor.batch_decode(generated, skip_special_tokens=True))
        return texts


def build_engine(name, model_name=None, num_beams=None, guard=False, quantize=False):
    if name == "tesseract":
        return TesseractEngine()
    if name == "trocr":
        kwargs = {"num_beams": num_beams, "guard": guard, "quantize": quantize}
        if model_name:
            kwargs["model_name"] = model_name
        return TrocrEngine(**kwargs)
    raise ValueError(f"unknown engine: {name}")


def transcribe(source, engine):
    lines, _ = segment_lines(source)
    if not lines:
        return "", []
    texts = engine.read_lines([line["image"] for line in lines])
    full_text = " ".join(t for t in texts if t)
    return full_text, texts