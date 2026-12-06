"""Masking and packing workouts."""

PACKING_EXERCISES = {
    "0137": {
        "title": "Pad a ragged batch",
        "concepts": [
            "masking and packing",
            "padding",
            "ragged batching",
            "utilization"
        ],
        "hints": [
            "Allocate tokens and validity independently.",
            "Copy by sequence length, not token value.",
            "Validate before copying; never silently truncate."
        ],
        "allowed_helpers": [
            "numpy"
        ]
    },
    "0138": {
        "title": "Pack whole documents",
        "concepts": [
            "masking and packing",
            "sequence packing",
            "first-fit",
            "data loader"
        ],
        "hints": [
            "Maintain a used-length counter per row.",
            "Scan existing rows for the first feasible placement.",
            "Write token and document slices together."
        ],
        "allowed_helpers": [
            "numpy"
        ]
    },
    "0139": {
        "title": "Build packed layout metadata",
        "concepts": [
            "masking and packing",
            "position IDs",
            "cu_seqlens",
            "gather"
        ],
        "hints": [
            "Track run length independently in each batch row.",
            "Close a run when its ID changes or the row ends.",
            "Use flatnonzero to gather tokens and a cumulative sum for offsets."
        ],
        "allowed_helpers": [
            "numpy"
        ]
    },
    "0140": {
        "title": "Align next-token labels and masks",
        "concepts": [
            "masking and packing",
            "target shifting",
            "loss masking",
            "boolean indexing"
        ],
        "hints": [
            "Allocate full source-shaped arrays; leave the last source ignored.",
            "Intersect matching adjacent IDs with nonpadding.",
            "Gather shifted tokens only at eligible sources."
        ],
        "allowed_helpers": [
            "numpy"
        ]
    },
    "0141": {
        "title": "Construct block-causal attention masks",
        "concepts": [
            "masking and packing",
            "attention masking",
            "broadcasting",
            "isolation"
        ],
        "hints": [
            "Build contiguous run IDs using cumulative boundary indicators.",
            "Broadcast run IDs across query and key axes.",
            "Intersect run equality, validity and a causal triangle."
        ],
        "allowed_helpers": [
            "numpy"
        ]
    },
    "0142": {
        "title": "Normalize only visible keys",
        "concepts": [
            "masking and packing",
            "masked softmax",
            "stability",
            "VJP"
        ],
        "hints": [
            "Identify rows with any visible key.",
            "Mask with -inf, subtract valid row max, then normalize.",
            "The VJP is p*(upstream-sum(p*upstream)); zeros remain zero."
        ],
        "allowed_helpers": [
            "numpy"
        ]
    },
    "0143": {
        "title": "Differentiate packed causal attention",
        "concepts": [
            "masking and packing",
            "attention backward",
            "document isolation",
            "VJP"
        ],
        "hints": [
            "Construct the block-causal mask; softmax only over real query rows.",
            "Use dV=P.T@G, dP=G@V.T and the rowwise softmax VJP.",
            "Scale dS by sqrt(D), then dQ=dS@K and dK=dS.T@Q."
        ],
        "allowed_helpers": [
            "numpy"
        ]
    },
    "0144": {
        "title": "Attend using cumulative sequence lengths",
        "concepts": [
            "masking and packing",
            "cu_seqlens",
            "variable-length attention",
            "kernel work"
        ],
        "hints": [
            "Iterate consecutive offset pairs.",
            "Compute stable causal attention separately within each slice.",
            "Count visible pairs with triangular numbers."
        ],
        "allowed_helpers": [
            "numpy"
        ]
    },
    "0145": {
        "title": "Reset positions and reason about RoPE",
        "concepts": [
            "masking and packing",
            "RoPE",
            "position IDs",
            "relative position"
        ],
        "hints": [
            "Broadcast positions against frequencies.",
            "Rotate even and odd feature slices together.",
            "Compare dot products within each independently shifted segment."
        ],
        "allowed_helpers": [
            "numpy"
        ]
    },
    "0146": {
        "title": "Supervise assistant targets, retain prompt context",
        "concepts": [
            "masking and packing",
            "SFT",
            "response masking",
            "conditional likelihood"
        ],
        "hints": [
            "Build attention from segment metadata alone.",
            "Intersect valid adjacent pairs with assistant_tokens[:,1:].",
            "Leave the last source false."
        ],
        "allowed_helpers": [
            "numpy"
        ]
    },
    "0147": {
        "title": "Normalize masked losses across ranks",
        "concepts": [
            "masking and packing",
            "DDP",
            "gradient accumulation",
            "token weighting"
        ],
        "hints": [
            "Gather valid rows before summing (NaN times zero is NaN).",
            "Accumulate the count over the entire window.",
            "Use one global denominator and compensate for the rank averaging."
        ],
        "allowed_helpers": [
            "numpy"
        ]
    },
    "0148": {
        "title": "Train an isolated packed attention LM",
        "concepts": [
            "masking and packing",
            "capstone",
            "packed language model",
            "parameter gradients"
        ],
        "hints": [
            "Compute masked attention and residual, then gather valid shifted response targets.",
            "Backpropagate through the head, residual, value branch, and both shared score branches (Q=K=X).",
            "Scatter-add dX into the shared embedding table; divide by the total scored target count."
        ],
        "allowed_helpers": [
            "numpy"
        ]
    }
}
