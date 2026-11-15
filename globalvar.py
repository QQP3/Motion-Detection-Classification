from config.loader import load_config

DETECTION_CONFIG = load_config("detection_config.yaml")
SUBTRACTOR_THRESHOLD = DETECTION_CONFIG["thresholds"]["subtractor_threshold"]