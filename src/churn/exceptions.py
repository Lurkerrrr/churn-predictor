"""Exception hierarchy of the churn package.

Every error raised deliberately by the package derives from ``ChurnError``, so callers
(e.g. the command-line interface) can handle all expected failures in one place while
still telling them apart when needed.
"""


class ChurnError(Exception):
    """Base class for all expected errors raised by the package."""


class DataLoadError(ChurnError):
    """The data file could not be found, opened or parsed."""


class SchemaValidationError(ChurnError):
    """The data does not match the expected schema.

    All detected problems are collected and reported together, so the user can fix
    the input file in one pass instead of discovering problems one by one.
    """

    def __init__(self, problems: list[str]) -> None:
        self.problems = tuple(problems)
        details = "\n".join(f"  - {problem}" for problem in self.problems)
        super().__init__(f"Data does not match the expected schema:\n{details}")


class DataQualityError(ChurnError):
    """The data matches the schema but contains values that cannot be cleaned safely."""


class ModelNotTrainedError(ChurnError):
    """A model was used for prediction or evaluation before being trained."""


class ModelPersistenceError(ChurnError):
    """A trained model could not be saved to or loaded from disk."""
