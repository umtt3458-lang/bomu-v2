"""Kaggle istek dosyaları, betiğin içe aktardığı tüm yerel modülleri göndermeli."""
import ast
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REQUESTS = ["RUN_IDEAS_NIGHT", "RUN_LATENT_COND", "RUN_LATENT_TOK", "RUN_LATENT_LABEL", "RUN_DATA30", "RUN_DATA10", "RUN_AE_SHARED", "RUN_VIDEO_TOY", "RUN_VIDEO_V0", "RUN_VIDEO_V1", "RUN_VIDEO_V2", "RUN_VIDEO_V3", "RUN_VIDEO_V4", "RUN_VIDEO_V5", "RUN_VIDEO_V6", "RUN_VIDEO_V7", "RUN_PEXELS_PROBE", "RUN_VIDEO_BASE", "RUN_VIDEO_IMG", "RUN_VIDEO_INIT", "RUN_VIDEO_S64", "RUN_PEXELS_A", "RUN_VIDEO_REAL_A", "RUN_VIDEO_S64B", "RUN_VIDEO_BASE2", "RUN_PEXELS_C", "RUN_VIDEO_REAL_C", "RUN_PEXELS_D1", "RUN_PEXELS_D2", "RUN_VIDEO_REAL_D", "RUN_VIDEO_AE", "RUN_VIDEO_LATENT", "RUN_VIDEOUFO_PROBE", "RUN_UFO_A", "RUN_UFO_B", "RUN_UFO_C", "RUN_VIDEO_REAL_U1", "RUN_VIDEO_REAL_U2", "RUN_VIDEO_AE_U", "RUN_VIDEO_LATENT_U", "RUN_UFO_D", "RUN_VIDEO_AE_V", "RUN_VIDEO_LATENT_V", "RUN_GPU_SMOKE", "RUN_VIDEO_AE_W", "RUN_VIDEO_LATENT_W", "RUN_UFO_H", "RUN_VIDEO_AE_H", "RUN_VIDEO_LATENT_H", "RUN_UFO_LABELS", "RUN_UFO_LABELS2", "RUN_VIDEO_LATENT_H2", "RUN_VIDEO_LATENT_H3", "RUN_VIDEO_LATENT_T", "RUN_VIDEO_LATENT_H4", "RUN_BINDING", "RUN_BINDING2", "RUN_BINDING3", "RUN_UFO_X", "RUN_VIDEO_AE_X", "RUN_VIDEO_LATENT_X", "RUN_VIDEO_AE_X2", "RUN_VIDEO_AE_T64", "RUN_VIDEO_LATENT_T64", "RUN_BINDING4", "RUN_VIDEO_LATENT_X2", "RUN_BINDING5", "RUN_VIDEO_LATENT_D64", "RUN_VIDEO_LATENT_T64B", "RUN_VIDEO_LATENT_D64B", "RUN_VIDEO_LATENT_X3", "RUN_VIDEO_LATENT_C64"]


def local_imports(path):
    for node in ast.walk(ast.parse((ROOT / path).read_text(encoding="utf-8"))):
        names = []
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        for name in names:
            file = name.replace(".", "/") + ".py"
            if name.split(".")[0] in ("src", "experiments") and (ROOT / file).is_file():
                yield file


@pytest.mark.parametrize("name", REQUESTS)
def test_request_is_complete(name):
    req = json.loads((ROOT / "kaggle" / f"{name}.json").read_text(encoding="utf-8"))
    sent = {req["script"], *req["extra_files"]}
    todo, seen = [req["script"]], set()
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        assert path in sent, f"{name}: {path} eksik"
        todo.extend(local_imports(path))
