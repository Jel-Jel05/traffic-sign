"""OWNER: Member A (Robustness).
Contract: augment(img_bgr, rng: np.random.Generator) -> img_bgr (same shape/dtype)
Simulates the dataset's defects so the classifier sees more variety at training time.
Used by train.py only (never at prediction time).
"""