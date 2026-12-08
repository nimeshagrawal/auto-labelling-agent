"""OWLv2 open-vocabulary detector (google/owlv2-large-patch14-ensemble, google/owlv2-base-patch16-ensemble).

in-house box benchmark: OWLv2-large was the best open-vocab detector after MM-Grounding-DINO (honest F1 43.3), so it is a
library candidate for bbox_track / mask labelling; the ranker decides per concept.

Gotcha: the OWLv2 image processor pads every image to a square (bottom / right) before resizing, and its boxes are
relative to that padded square. Boxes are therefore scaled with target size (S, S), S = max(W, H), then clipped
to the real image.
"""
from __future__ import annotations

from autolabel.models.adapters.detection import DetectorAdapter


class Owlv2Adapter(DetectorAdapter):
    default_threshold = 0.1   # OWLv2 scores are lower than Grounding-DINO's

    def __init__(self, entry, cfg, paths, registry=None):
        super().__init__(entry, cfg, paths, registry)
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.torch = torch
        torch.set_num_threads(int(cfg["resources"]["torch_threads"]))
        p = entry.params
        self.proc = Owlv2Processor.from_pretrained(p["hf_id"])
        self.model = Owlv2ForObjectDetection.from_pretrained(p["hf_id"]).cuda().eval()
        self.batch = int(p.get("batch", 4))

    def _detect(self, files: list[str], queries: list[str], p: dict) -> list[dict]:
        torch = self.torch
        from PIL import Image

        thr = float(p.get("box_threshold", self.default_threshold))
        out = []
        for i in range(0, len(files), self.batch):
            ims = [Image.open(f).convert("RGB") for f in files[i:i + self.batch]]
            inp = self.proc(text=[queries] * len(ims), images=ims, return_tensors="pt").to("cuda")
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                o = self.model(**inp)
            sizes = [(max(im.size), max(im.size)) for im in ims]
            pp = self.proc.post_process_grounded_object_detection(
                outputs=o, threshold=thr, target_sizes=sizes, text_labels=[queries] * len(ims))
            for r, im in zip(pp, ims):
                W, H = im.size
                boxes = []
                for b in r["boxes"].float().tolist():
                    x1, y1, x2, y2 = (min(max(b[0], 0.0), W), min(max(b[1], 0.0), H),
                                      min(max(b[2], 0.0), W), min(max(b[3], 0.0), H))
                    boxes.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
                labels = r.get("text_labels") or [queries[int(j)] for j in r["labels"].tolist()]
                keep = [j for j, b in enumerate(boxes) if b[2] > b[0] and b[3] > b[1]]
                out.append({"boxes": [boxes[j] for j in keep],
                            "scores": [round(float(r["scores"][j]), 3) for j in keep],
                            "labels": [str(labels[j]) for j in keep], "W": W, "H": H})
        return out
