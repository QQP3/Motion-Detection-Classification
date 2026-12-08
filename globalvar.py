from config.loader import load_config

DETECTION_CONFIG = load_config("detection_config.yaml")

SUBTRACTOR_THRESHOLD = DETECTION_CONFIG["thresholds"]["subtractor_threshold"]
MIN_FRAGMENT_AREA_RATIO = DETECTION_CONFIG["thresholds"]["min_fragment_area_ratio"]
OPENING_ITERATIONS = DETECTION_CONFIG["thresholds"]["opening_iterations"]
CLOSING_ITERATIONS = DETECTION_CONFIG["thresholds"]["closing_iterations"]

