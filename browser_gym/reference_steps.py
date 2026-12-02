"""Build a table of contents over the canonical solution without copying its code."""

import ast


# Each boundary is the beginning of a top-level Python statement in the reference
# function. Checking against AST statement starts keeps comments and nested code
# from matching accidentally; catalog tests catch changes to the corresponding code.
WALKTHROUGHS = {
    "0059": [
        ("", "Check the inputs", "Read the shapes and dtypes the function accepts before following the numerical steps."),
        ("valid =", "Choose the valid rows", "Ignored targets contribute zero gradient. The empty case returns before dividing by the count."),
        ("selected =", "Center the scores", "Subtract each row maximum. The largest exponential is now one, even for logits around 1000."),
        ("row =", "Gather targets and write gradients", "Pair each row with its own class label. Scatter the averaged gradients back into the valid rows."),
    ],
    "0060": [
        ("", "Check features and parameters", "Trace the feature width into the weight matrix and the number of classes into the bias vector."),
        ("valid =", "Count the examples that contribute", "Ignore masked labels. When every example is ignored, return copies of the original parameters."),
        ("logits =", "Compute class probabilities", "Use the pre-update weights and bias to score valid rows. Center each row before normalizing."),
        ("row =", "Form the mean loss and logit gradient", "Gather one target logit per row, subtract one at that class, and divide by the valid count."),
        ("dW =", "Update both parameters", "Use the same logit gradients for the weight and bias updates. The caller receives new arrays."),
    ],
    "0066": [
        ("", "Check the point cloud and grid", "Each point has three coordinates and one corresponding feature row. Grid sizes must be positive."),
        ("upper =", "Find each point’s voxel", "Keep points in the half-open grid and use the floor of each offset divided by the voxel size."),
        ("unique,", "Build the sparse index", "Occupied coordinates become rows. Map each inside point to its row and give outside points index −1."),
        ("sums =", "Accumulate repeated coordinates", "Add every feature into its voxel, including duplicate indices, then divide each sum by its point count."),
    ],
    "0070": [
        ("", "Check the IoUs and thresholds", "Each row is an anchor and each column a ground truth. Thresholds must be ordered between zero and one."),
        ("anchors,", "Handle an empty axis", "With no ground truths every anchor is negative. With no anchors the result has no entries."),
        ("best_gt =", "Assign from each anchor’s best match", "Use the best overlap across each row. The two thresholds separate negative, ignored, and positive anchors."),
        ("claimed =", "Resolve forced matches", "Visit ground truths in column order. Each proposes its best anchor, and the first claimant keeps that anchor."),
    ],
    "0094": [
        ("", "Validate scores and labels", "Training scores and labels share a length. Query scores can have a different length."),
        ("def sigmoid(", "Keep the sigmoid finite", "Use a separate expression for negative logits, so neither branch exponentiates a large positive number."),
        ("if method ==", "Pool isotonic blocks", "Group tied scores and merge adjacent blocks until their positive rates are nondecreasing. Interpolate the fitted rates at the queries."),
        ("inverse_scale =", "Scale the Platt features", "Scale raw scores to bound their magnitude and adjust the slope penalty to reflect that change."),
        ("a = b =", "Fit the sigmoid", "Use the gradient and Hessian to propose each step, then shorten it until the objective stops increasing."),
    ],
    "0100": [
        ("", "Validate the routing table", "Every score belongs to one token-slot request, and each expert ID must address an entry in the ownership table."),
        ("keep =", "Choose the capacity pool", "Each expert can have its own budget, or experts on the same rank can contribute slots to a shared pool."),
        ("for pos in", "Spend slots in score order", "Visit higher scores first and decrement the matching pool for each admitted route. A stable sort preserves request order at ties."),
    ],
    "0133": [
        ("", "Undo a broadcast", "Sum contributions along extra leading axes and each singleton axis expanded during the forward pass."),
        ("grads =", "Seed the output", "Allocate one gradient per tape node. The supplied upstream array determines which output combination to differentiate."),
        ("for index", "Walk the tape backward", "Each stored operation sends its local gradient to its parents. Reused parents collect every contribution."),
    ],
    "0134": [
        ("", "Check the batch dimensions", "Token and document IDs align with the first two axes of the logits."),
        ("eligible =", "Find adjacent tokens", "A scored prediction stays inside one nonnegative document. A batch with no such pairs returns zero."),
        ("labels =", "Gather shifted targets", "Time t predicts the token at t+1. Only the gathered IDs need to address the vocabulary."),
        ("rows =", "Compute a stable mean loss", "Center each row before exponentiation. Average over all selected pairs across the batch."),
        ("drows =", "Scatter the gradient back", "Subtract one at each target and divide by the same pair count. Unscored positions keep a zero gradient."),
    ],
    "0135": [
        ("", "Route gradients to values", "Transpose the cached probabilities to accumulate each query’s contribution to the values. The other matrix product gives a gradient for each probability."),
        ("center =", "Differentiate each softmax row", "Subtract the probability-weighted row mean. Multiplying by the probabilities automatically removes masked positions."),
        ("dproducts =", "Differentiate the scaled dot product", "Divide by the square root of the head width before sending the score gradients into queries and keys."),
    ],
    "0136": [
        ("", "Inspect the supplied primitives", "Normalization works along a token’s feature axis. Causal mixing splits the channels, attends to visible keys, and rejoins the heads."),
        ("norm =", "Build the attention branch", "Project the same normalized states into queries, keys and values."),
        ("h =", "Update the residual stream", "Project the mixed heads back into the model channels and add the original input."),
        ("hidden =", "Apply the tokenwise network", "Normalize the updated residual, expand the channels, apply ReLU, and project back before the second skip connection."),
    ],
}


def reference_steps(exercise_id: str, source: str) -> list[dict]:
    """One-based line ranges in the exact catalog solution."""
    definitions = [node for node in ast.parse(source).body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    plan = WALKTHROUGHS.get(exercise_id)
    starts = []
    if plan and definitions:
        lines = source.splitlines()
        statements = iter(definitions[-1].body)
        for prefix, title, note in plan:
            line = 1
            if prefix:
                statement = next((node for node in statements
                                  if lines[node.lineno - 1].lstrip().startswith(prefix)), None)
                if statement is None:
                    raise ValueError(f"{exercise_id}: reference walkthrough could not find {prefix!r}")
                line = statement.lineno
            starts.append((line, title, note))
    else:
        for definition in definitions:
            if isinstance(definition, ast.ClassDef):
                methods = [node for node in definition.body if isinstance(node, ast.FunctionDef)]
                for index, method in enumerate(methods):
                    start = definition.lineno if index == 0 else method.lineno
                    starts.append((start, f"{definition.name}.{method.name}()", ""))
                if methods:
                    continue
            starts.append((definition.lineno, definition.name + "()", ""))
    if not starts:
        return []
    # Include imports and the class signature at the top of the first excerpt.
    starts[0] = (1, *starts[0][1:])
    return [
        {"start": line, "title": title, **({"note": note} if note else {})}
        for line, title, note in starts
    ]
