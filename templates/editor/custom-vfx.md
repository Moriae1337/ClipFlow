# Custom effect packages

Review Python source before running it. Browsing available packages does not establish trust. Keep project experiments local until the user chooses to share them.

Define a settings model and a single-frame function. In this fade, color and alpha decrease together to preserve premultiplication.

```python
import numpy as np
from pydantic import Field

from clipflow.core.contracts.effects.custom_vfx import VFXContext, VFXParams


class Params(VFXParams):
    strength: float = Field(default=0.5, ge=0, le=1)


def render(frame: np.ndarray, context: VFXContext, params: Params) -> np.ndarray:
    return frame * np.float32(1 - context.progress * params.strength)
```

Compare the first, middle and last frames with the original. Check transparent edges over both dark and light backgrounds. Keep the selected source, parameters and revision together for replay.
