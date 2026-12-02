"""Browser workouts in the order they lead into the tiny decoder lab."""

WORKSHOP_EXERCISES = {
    "0133": {
        "title": "Backpropagate through a tensor tape",
        "concepts": ["transformer workshop", "autograd", "broadcasting", "VJP"],
        "hints": [
            "Start every gradient at zero and seed the final node with the upstream array.",
            "Undo broadcasting by summing extra leading axes, then summing expanded size-one axes with keepdims=True.",
            "For Y = A @ B, send G @ Bᵀ to A and Aᵀ @ G to B. Add each contribution to the parent's slot.",
        ],
        "allowed_helpers": ["numpy"],
    },
    "0134": {
        "title": "Score the next token",
        "concepts": ["transformer workshop", "cross-entropy", "packing", "loss masking"],
        "hints": [
            "Pair logits at t with the token at t+1, leaving the final logit row unused.",
            "Keep adjacent pairs whose document IDs match and are nonnegative. Gather target IDs only after applying that mask.",
            "Center each selected row before log-sum-exp. Divide both the loss sum and the selected logit gradients by the global pair count.",
        ],
        "allowed_helpers": ["numpy"],
    },
    "0135": {
        "title": "Differentiate causal attention",
        "concepts": ["transformer workshop", "attention", "VJP", "causality"],
        "hints": [
            "For output P @ V and upstream G, the gradients are Pᵀ @ G and G @ Vᵀ.",
            "Apply the softmax VJP independently to each query row. Its entries sum to zero.",
            "Apply the attention scale to both Q and K gradients. With batches and heads, transpose only the last two axes.",
        ],
        "allowed_helpers": ["numpy"],
    },
    "0136": {
        "title": "Assemble a pre-norm decoder block",
        "concepts": ["transformer workshop", "residuals", "RMSNorm", "decoder"],
        "hints": [
            "Normalize each token across features before projecting queries, keys and values.",
            "Use the supplied attention helper, then project back into the residual stream and add the original input.",
            "Feed the updated residual through the second norm and the ReLU network. Add its output to that updated residual.",
        ],
        "allowed_helpers": ["numpy"],
    },
}
