"""Custom exceptions for TruthLens."""


class TruthLensException(Exception):
    """Base exception for TruthLens."""
    pass


class VideoIngestionError(TruthLensException):
    """Error during video ingestion."""
    pass


class LayerProcessingError(TruthLensException):
    """Error during layer processing."""
    pass


class EnsembleFusionError(TruthLensException):
    """Error during ensemble fusion."""
    pass


class ModelLoadingError(TruthLensException):
    """Error loading ML models."""
    pass

