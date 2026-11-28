"""Cross-sectional series (CT/MRI) extension of RadiScan: the "CD player".

A separate 2-D slice classifier with the same uncertainty machinery as the chest
X-ray model (MC Dropout, temperature scaling, validation-selected deferral,
Grad-CAM). ``video`` turns what a patient brings home -- a CD/DVD with a DICOM
series, or a video recording of the series being scrolled -- into frames and
aggregates per-frame predictions into one study-level result.

The deployed profile is chest CT (lung cancer histology vs normal). Each
checkpoint stores its own class list, display names and "normal" class, so the
player works with any profile.
"""

PROFILES = {
    "chest_ct": {
        "title": "Chest CT",
        "classes": ("adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"),
        "display": {"adenocarcinoma": "Adenocarcinoma", "large.cell.carcinoma": "Large-cell carcinoma", "normal": "Normal", "squamous.cell.carcinoma": "Squamous-cell carcinoma"},
        "normal": "normal",
        "abnormal_word": "tumour",
    },
}
DEFAULT_PROFILE = "chest_ct"
