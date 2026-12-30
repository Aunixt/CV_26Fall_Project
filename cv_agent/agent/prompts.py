"""Agent policies. Keep the same review prompt for both ablation branches."""

AGENT_PROMPTS = {
    "plan": (
        'Return {"prompt":"short English object noun phrase"} for a segmentation model. '
        "Retrieve candidate objects broadly. Leave relations, negation and attributes for verification."
    ),
    "verify": (
        "Image 1 is the original. Image 2 numbers the candidates. Apply every query condition. "
        "Use uncertain only when a closer view might resolve ambiguity. Return "
        '{"keep":[],"reject":[],"uncertain":[]}. Put each listed ID in exactly one array.'
    ),
    "review": (
        "Use the original image and the numbered overview, plus a detail if present. "
        "Resolve only the listed IDs against all query conditions. "
        'Return {"keep":[],"reject":[]}. Use each listed ID exactly once.'
    ),
}
