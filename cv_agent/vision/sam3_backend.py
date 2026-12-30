"""Optional GPU adapter. One processor shared by Task 1 and both agent branches."""

from pathlib import Path

from cv_agent.core.contracts import Candidate
from cv_agent.core.geometry import iou
from cv_agent.core.images import image_for, stem


def select_masks(masks, scores, nms):
    if not 0 <= nms <= 1 or len(masks) != len(scores):
        raise ValueError("invalid NMS or score count")
    proposals = []
    for mask, score in zip(masks, scores):
        box = mask.getbbox()  # PIL already returns exclusive right/bottom
        if box is not None:
            proposals.append((box, float(score), mask))
    proposals.sort(key=lambda item: (-item[1], item[0]))
    kept = []
    for box, score, mask in proposals:
        if all(iou(box, old[0]) <= nms for old in kept):
            kept.append((box, score, mask))
    return kept


class Sam3:
    def __init__(self, checkpoint, folder, confidence, nms):
        if not 0 <= confidence <= 1 or not 0 <= nms <= 1:
            raise ValueError("invalid thresholds")
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        model = build_sam3_image_model(
            checkpoint_path=str(checkpoint), load_from_HF=False, device="cuda"
        )
        self.processor = Sam3Processor(model, confidence_threshold=confidence)
        self.folder, self.nms = Path(folder), nms
        self.calls = 0
        self.peaks = []

    def segment(self, sample, prompt, roi=None):
        if roi is not None:
            raise NotImplementedError("full-image retrieval only")
        import torch
        from PIL import Image

        self.calls += 1
        image = image_for(sample)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.processor.set_image(image)
            output = self.processor.set_text_prompt(prompt=prompt, state=state)
            masks = output["masks"].detach().cpu()
            scores = output["scores"].detach().cpu().tolist()
        torch.cuda.synchronize()
        self.peaks.append(
            dict(
                sample_id=sample.sample_id,
                call=self.calls,
                peak_bytes=torch.cuda.max_memory_allocated(),
            )
        )
        if masks.ndim != 4 or tuple(masks.shape[1:]) != (1, sample.height, sample.width):
            raise ValueError("unexpected SAM mask shape")
        binary = [Image.fromarray(m[0].numpy()).convert("L") for m in masks]
        kept = select_masks(binary, scores, self.nms)
        self.folder.mkdir(exist_ok=True, parents=True)
        result = []
        for i, (box, score, mask) in enumerate(kept, 1):
            cid = f"c{i:02d}"
            path = self.folder / f"{stem(sample)}-{self.calls}-{cid}.png"
            mask.save(path)
            result.append(Candidate(cid, box, score, str(path)))
        return result
