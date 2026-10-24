"""OWNER: Member A (Robustness).
Contract: preprocess(img_bgr: uint8 HxWx3) -> uint8 IMG_SIZE x IMG_SIZE x 3 (BGR)
Goal: undo uneven lighting, glare, blur, noise. Keep only changes that raise val F1.
"""