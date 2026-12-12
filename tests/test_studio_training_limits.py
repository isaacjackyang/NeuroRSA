"""訓練步數上限的迴歸測試：上限 1,000,000 步，留空＝不限步數。"""

import pytest
from pydantic import ValidationError

from neurorsa.studio import (
    MAX_TRAINING_STEPS,
    ResumeRequest,
    StudioTrainingRequest,
    TrainingRequest,
)


def test_training_steps_allows_one_million_steps():
    assert MAX_TRAINING_STEPS == 1_000_000
    assert TrainingRequest(steps=MAX_TRAINING_STEPS).steps == MAX_TRAINING_STEPS
    assert StudioTrainingRequest(steps=MAX_TRAINING_STEPS).steps == MAX_TRAINING_STEPS
    assert ResumeRequest(steps=MAX_TRAINING_STEPS).steps == MAX_TRAINING_STEPS


def test_training_steps_rejects_more_than_the_limit():
    for model in (TrainingRequest, StudioTrainingRequest, ResumeRequest):
        with pytest.raises(ValidationError) as error:
            model(steps=MAX_TRAINING_STEPS + 1)
        assert str(MAX_TRAINING_STEPS) in str(error.value)


def test_blank_steps_still_means_unlimited():
    assert StudioTrainingRequest(steps=None).steps is None
    assert ResumeRequest(steps=None).steps is None
