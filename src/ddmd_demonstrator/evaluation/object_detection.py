"""Evaluation for object detection."""

from sqlmodel import Session

from ddmd_demonstrator.persistance import (
    Dataset as DBDataset,
    ImageAugmentation as DBAugmentation,
    Model as DBModel,
    ObjectDetectionRun as DBRun,
    get_augmentations,
    get_datasets,
    get_models,
    get_object_detection_runs,
)


class Evaluator:
    """API class to evaluate models.

    The inference results have to already exist in database for the evaluation.
    """

    def __init__(self, session: Session) -> None:
        """Create new evaluator.

        Args:
            session: Database session to use
        """
        super().__init__()
        self.session = session

    def list_models(self, name: str | None = None) -> list[DBModel]:
        """List all available models.

        Args:
            name: name of the model

        Returns:
            list of all models or models matching the name
        """
        return get_models(self.session, name)

    def list_datasets(self, name: str | None = None) -> list[DBDataset]:
        """List all available datasets.

        Args:
            name: name of the dataset

        Returns:
            list of all datasets or datasets matching the name
        """
        return get_datasets(self.session, name)

    def list_augmentations(self) -> list[DBAugmentation]:
        """List all available augmentations.

        Returns:
            list of all augmentations
        """
        return get_augmentations(self.session)

    def list_runs(
        self,
        model: DBModel | None = None,
        dataset: DBDataset | None = None,
        augmentation: DBAugmentation | None = None,
    ) -> list[DBRun]:
        """List all available datasets.

        Args:
            dataset: the dataset to select by
            model: the model to select by
            augmentation: the augmentation to select by

        Returns:
            list of all datasets or datasets matching the name
        """
        return get_object_detection_runs(
            self.session, model=model, dataset=dataset, augmentation=augmentation
        )
