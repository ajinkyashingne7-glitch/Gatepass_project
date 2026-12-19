try:
    import sys
    sys.path.insert(0, r'E:\Projects\numberPlateDetection(GatePass)')
    import detection.plate_detector as pd
    print("import_ok")
except Exception as e:
    print("import_error:", type(e).__name__, e)
