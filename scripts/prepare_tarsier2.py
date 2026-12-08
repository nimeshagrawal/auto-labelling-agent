"""Make a downloaded Tarsier2 checkpoint (omni-research/Tarsier2-7b-0115 or Tarsier2-Recap-7b) servable by vLLM 0.12.

The checkpoint's text config gives its M-RoPE only as rope_scaling {mrope_section, type: default}. vLLM builds the
rotary embedding from config.rope_parameters, which transformers leaves empty for the text config of a llava
checkpoint, so vLLM falls back to a plain 1-D rotary embedding and the server dies at start-up in torch.compile
("shape '[3*s, -1, 128]' is invalid"). This script writes rope_parameters next to rope_scaling (config.json.orig
keeps the original). --hf-overrides cannot do it: vLLM applies overrides to the top-level config only.

The other two serving fixes are flags of the compose service `tarsier2` (docker/docker-compose.models.yml):
--hf-overrides architectures=Tarsier2ForConditionalGeneration and --chat-template docker/tarsier2_chat_template.jinja.

    python3 scripts/prepare_tarsier2.py /path/to/Tarsier2-7b-0115
    TARSIER2_MODEL=/path/to/Tarsier2-7b-0115 python3 -m autolabel models up tarsier2-7b
"""
import json
import shutil
import sys
from pathlib import Path


def prepare(model_dir: str | Path) -> dict:
    cfg = Path(model_dir) / "config.json"
    orig = cfg.with_name("config.json.orig")
    if not orig.exists():
        shutil.copy2(cfg, orig)
    c = json.loads(orig.read_text())
    t = c["text_config"]
    t["rope_parameters"] = {"rope_type": "default", "mrope_section": t["rope_scaling"]["mrope_section"],
                            "rope_theta": t.get("rope_theta", 1000000.0)}
    cfg.write_text(json.dumps(c, indent=2))
    return t["rope_parameters"]


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print("rope_parameters:", prepare(sys.argv[1]))
