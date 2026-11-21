"""OWNER: Member B (Color and shape).
Contract: segment(img_bgr: IMG_SIZE x IMG_SIZE x 3) -> (crop_bgr IMG_SIZE x IMG_SIZE x 3, mask uint8 IMG_SIZE x IMG_SIZE)
 - mask: 255 where red/blue sign border/body pixels are, else 0
 - crop: the sign region resized back to IMG_SIZE (falls back to whole image)
"""
