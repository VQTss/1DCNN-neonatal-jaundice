import cv2

def convert_to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def convert_to_hsv(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

def convert_to_lab(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

def convert_to_ycbcr(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

def get_all_color_spaces(image):
    """
    Returns a dictionary of the image in different color spaces.
    Input image should be BGR (OpenCV default).
    """
    return {
        'rgb': convert_to_rgb(image),
        'hsv': convert_to_hsv(image),
        'lab': convert_to_lab(image),
        'ycbcr': convert_to_ycbcr(image)
    }
