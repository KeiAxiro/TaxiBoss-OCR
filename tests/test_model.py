import torch

import config
from model import build_model


def test_model_forward_static_shapes():
    model = build_model()
    model.eval()
    main = torch.zeros((2, 4, config.MAIN_VIEW_SIZE[1], config.MAIN_VIEW_SIZE[0]))
    minimap = torch.zeros((2, 4, config.MINIMAP_SIZE[1], config.MINIMAP_SIZE[0]))
    speed = torch.zeros((2, 1))

    with torch.no_grad():
        logits = model(main, minimap, speed)

    assert logits.shape == (2, 4)
    assert logits.dtype == torch.float32
