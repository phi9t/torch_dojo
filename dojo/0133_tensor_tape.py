# %%
# 0133 · Backpropagate through a tensor tape
# Goal: Write a small reverse-mode engine in NumPy. A forward pass has saved
# its tensors. Send a supplied output gradient back to every node.
#
# Baseline — Each entry is (operation, parent indices, value). Parents come
# first. Implement input, add and mul for equal shapes. Return a list of
# float64 gradients matching each value's shape. Seed the final node with
# upstream. A parent used twice receives two contributions.
# Predict: For y = x*x + x, what reaches x = [2,3] with upstream [1,2]?
#
# Follow-up — Add and mul may broadcast. The sum operation reduces its
# single parent over all axes. Matmul multiplies compatible 2-D matrices.
# Why: A bias shared by three tokens receives three gradient contributions.
#
# Production — Handle shared branches, disconnected leaves, and deep tapes
# iteratively without forming Jacobians. Each call starts from fresh gradients.
# Inputs are consistent finite float64 arrays. Leave the tape and seed intact.

# %%
import numpy as np

# %% [drill]
# One bias, three votes
# Adding a scalar bias to three positions gives upstream [2,-1,4]. What reaches the bias?
import numpy as np
up = np.array([2., -1., 4.])
print(up.sum())

# %% [drill]
# Two paths to the same leaf
# y=x*x+x with x=[2,3]. Guess the derivative of y[0]+2*y[1].
import numpy as np
x = np.array([2., 3.])
print((2*x + 1) * np.array([1., 2.]))

# %%
x = np.array([2., 3.])
tape = [("input", (), x), ("mul", (0, 0), x*x), ("add", (1, 0), x*x+x)]
upstream = np.array([1., 2.])

# %% [answer]
def tensor_backward(tape: list[tuple[str, tuple[int, ...], np.ndarray]],
                    upstream: np.ndarray) -> list[np.ndarray]:
    """Return the VJP at each saved node for this output seed."""
    pass

# %%
from torch_judge import check
check("0133_tensor_tape_eval.py", stage="baseline")

# %%
check("0133_tensor_tape_eval.py", stage="followup")

# %%
check("0133_tensor_tape_eval.py", stage="production")
