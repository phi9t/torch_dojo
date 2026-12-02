# Drill 1: B A predicts C, and C A predicts B. A predictor that sees just the final A receives identical input on these two cases.
# Drill 2: The valid B target gets `[0.5, -0.5]`; padding gets `[0, 0]`. A small gradient descent step increases the valid target's logit.
# Drill 3: Full attention changes from 2 to 11. Causal attention returns 1 in both cases because the first query can see only its own value.
