"""Box and mask labelling (label_type bbox_track / mask) on the concept engine.

  spec       BoxSpec: the concept YAML's `boxes:` block (classes -> text queries, keyframe fps, thresholds)
  geometry   IoU, NMS, COCO RLE masks, polygons
  gt         box GT / review JSONL format, validation, store tables (box_gt, box_coverage, box_reviews)
  pipelines  candidate builder (detector, detector+segmenter, detector+VLM verifier) for the planner
  executor   BoxExecutor: runs a box pipeline on keyframes with a per-stage cache; window_rows for the store
  metrics    AP50, AP50:95, mean IoU, recall, best-F1 threshold, frame-level AP, mask AP
  review     export boxes for review, import verdicts (accept / reject / correct / missed), verdict scoring
  rank       evaluate_candidates (on box GT) and rank_on_reviews (on verdicts)

Call register() once (the planner does it lazily) to add the box candidate builders to
orchestrator.planner.CANDIDATE_BUILDERS.
"""


def register() -> None:
    from autolabel.boxes.pipelines import register as _register

    _register()
