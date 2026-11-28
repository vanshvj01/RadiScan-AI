"""Brain-MRI extension of RadiScan.

A separate 4-class model (glioma, meningioma, pituitary tumour, no tumour) trained
on 2-D MRI slices, with the same uncertainty machinery as the chest X-ray model:
MC Dropout, post-hoc temperature scaling, validation-selected deferral and
Grad-CAM. ``video`` turns an MRI "CD" -- a video recording of a scrolled series
or a folder/zip of DICOM files -- into frames and aggregates per-frame
predictions into one study-level result.
"""

MRI_CLASSES = ("glioma", "meningioma", "notumor", "pituitary")
MRI_DISPLAY = {"glioma": "Glioma", "meningioma": "Meningioma", "notumor": "No tumour", "pituitary": "Pituitary tumour"}
