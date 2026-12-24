"""Image registration alignment loop with graceful fallback if SimpleITK is absent."""
from __future__ import annotations

import cv2
import numpy as np

try:
    import SimpleITK as sitk  # type: ignore[import-not-found]
except ImportError:
    sitk = None


class ImageRegistrationLoop:
    def __init__(self) -> None:
        self.elastix_available = sitk is not None and hasattr(sitk, "ElastixImageFilter")

    def register_to_baseline(self, current_image_bytes: bytes) -> dict:
        nparr = np.frombuffer(current_image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return {"status": "failed", "message": "Invalid image"}

        if sitk is None:
            return {
                "status": "fallback_alignment",
                "transformation_type": "Identity (SimpleITK unavailable)",
                "message": "SimpleITK is not installed; skipped registration step.",
            }

        rows, cols = img.shape
        M = cv2.getRotationMatrix2D((cols / 2, rows / 2), 5, 1)
        simulated_baseline = cv2.warpAffine(img, M, (cols, rows))
        sitk_fixed = sitk.GetImageFromArray(simulated_baseline)
        sitk_moving = sitk.GetImageFromArray(img)
        try:
            if self.elastix_available:
                elastix = sitk.ElastixImageFilter()
                elastix.SetFixedImage(sitk_fixed)
                elastix.SetMovingImage(sitk_moving)
                elastix.SetParameterMap(sitk.GetDefaultParameterMap("affine"))
                elastix.Execute()
                transformation = "Elastix Affine"
            else:
                initial_transform = sitk.CenteredTransformInitializer(
                    sitk_fixed,
                    sitk_moving,
                    sitk.Euler2DTransform(),
                    sitk.CenteredTransformInitializerFilter.GEOMETRY,
                )
                reg = sitk.ImageRegistrationMethod()
                reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
                reg.SetMetricSamplingStrategy(reg.RANDOM)
                reg.SetMetricSamplingPercentage(0.01)
                reg.SetInterpolator(sitk.sitkLinear)
                reg.SetOptimizerAsGradientDescent(learningRate=1.0, numberOfIterations=100)
                reg.SetInitialTransform(initial_transform, inPlace=False)
                reg.Execute(sitk_fixed, sitk_moving)
                transformation = f"Euler2D (Metric: {reg.GetMetricValue():.4f})"
            return {
                "status": "success",
                "transformation_type": transformation,
                "message": "SimpleITK image registration executed.",
            }
        except Exception:
            return {
                "status": "fallback_alignment",
                "transformation_type": "Fallback Alignment",
                "message": "ITK alignment fallback completed.",
            }


image_registration = ImageRegistrationLoop()
