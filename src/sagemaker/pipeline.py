import argparse
import os
import json

import boto3

from sagemaker.inputs import TrainingInput
from sagemaker.processing import (
    ProcessingInput,
    ProcessingOutput,
    ScriptProcessor,
)
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.processing import SKLearnProcessor

from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.pipeline_context import PipelineSession
from sagemaker.workflow.steps import (
    TrainingStep,
    ProcessingStep,
)
from sagemaker.workflow.conditions import (
    ConditionLessThanOrEqualTo,
)
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.functions import JsonGet, Join
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.parameters import ParameterString
from sagemaker.workflow.execution_variables import ExecutionVariables


# ============================================================
# 1. AWS CONFIGURATION
# ============================================================

REGION = "us-east-1"

BUCKET = os.getenv("MODEL_BUCKET", "radio-mlops-example-not-configured")

ROLE = os.environ["SAGEMAKER_EXECUTION_ROLE_ARN"]

PIPELINE_NAME = "RadioLTEAndNRTrainingPipeline"

PROCESSING_IMAGE_URI = os.environ["SAGEMAKER_PROCESSING_IMAGE_URI"]

MAE_THRESHOLDS = {
    "lte": 3.35,
    "nr": 1.65,
}


# ============================================================
# 2. PIPELINE PARAMETERS
# ============================================================

SPLIT_MODE = ParameterString(
    name="SplitMode",
    default_value="historical",
)

# String because SageMaker container arguments are strings.
# processing_prepare.py converts this value to float.

TRAIN_RATIO = ParameterString(
    name="TrainRatio",
    default_value="0.8",
)

MODEL_VARIANT = ParameterString(
    name="ModelVariant",
    default_value="champion",
)


# ============================================================
# 3. BUILD LTE / NR PIPELINE STEPS
# ============================================================

INPUT_LTE = ParameterString(
    name="InputLTE",
    default_value=f"s3://{BUCKET}/datasets/raw/lte_radio_clean.csv",
)

INPUT_NR = ParameterString(
    name="InputNR",
    default_value=f"s3://{BUCKET}/datasets/raw/nr_radio_clean.csv",
)

def build_technology_steps(technology, pipeline_session):

    tech = technology.lower()
    label = tech.upper()

    # --------------------------------------------------------
    # S3 PATHS - EXECUTION ISOLATION
    # --------------------------------------------------------

    execution_prefix = Join(
        on="/",
        values=[
            f"s3://{BUCKET}/pipeline-output",
            ExecutionVariables.PIPELINE_EXECUTION_ID,
            tech,
        ],
    )

    prepared_uri = Join(
        on="/",
        values=[
            execution_prefix,
            "prepared",
        ],
    )

    models_uri = Join(
        on="/",
        values=[
            execution_prefix,
            "models",
        ],
    )

    evaluation_output_uri = Join(
        on="/",
        values=[
            execution_prefix,
            "evaluation",
        ],
    )

    # --------------------------------------------------------
    # STEP 1 - DATA PREPARATION
    # --------------------------------------------------------

    raw_data_uri = INPUT_LTE if tech == "lte" else INPUT_NR

    prepare_processor = ScriptProcessor(
        role=ROLE,
        image_uri=PROCESSING_IMAGE_URI,
        command=["python3"],
        instance_type="ml.m5.large",
        instance_count=1,
        max_runtime_in_seconds=3600,
        sagemaker_session=pipeline_session,
    )

    prepare_args = prepare_processor.run(
        code="src/sagemaker/processing_prepare.py",
        inputs=[
            ProcessingInput(
                source=raw_data_uri,
                destination="/opt/ml/processing/input",
            ),
            ProcessingInput(
                source="src/sagemaker/prepare_data.py",
                destination="/opt/ml/processing/prepare_module",
            ),
            ProcessingInput(
                source="src/feature_engineering.py",
                destination="/opt/ml/processing/features_module",
            ),
        ],
        outputs=[
            ProcessingOutput(
                output_name="prepared",
                source="/opt/ml/processing/output",
                destination=prepared_uri,
            )
        ],
        arguments=[
            "--technology",
            tech,
            "--input-file",
            (
                "/opt/ml/processing/input/"
                f"{tech}_radio_clean.csv"
            ),
            "--output-dir",
            "/opt/ml/processing/output",
            "--split-mode",
            SPLIT_MODE,
            "--train-ratio",
            TRAIN_RATIO,
        ],
    )

    step_prepare = ProcessingStep(
        name=f"Prepare{label}",
        step_args=prepare_args,
    )

    # --------------------------------------------------------
    # PREPARED DATA FILE PATHS
    # --------------------------------------------------------

    train_uri = Join(
        on="",
        values=[
            prepared_uri,
            "/train.csv",
        ],
    )

    evaluation_uri = Join(
        on="",
        values=[
            prepared_uri,
            "/evaluation.csv",
        ],
    )

    # --------------------------------------------------------
    # STEP 2 - TRAINING
    # --------------------------------------------------------

    estimator = SKLearn(
        entry_point="train.py",
        source_dir="src/sagemaker",
        role=ROLE,
        instance_type="ml.m5.large",
        instance_count=1,
        framework_version="1.2-1",
        py_version="py3",
        hyperparameters={
            "technology": tech,
            "model-variant": MODEL_VARIANT,
        },
        output_path=models_uri,
        max_run=1800,
        sagemaker_session=pipeline_session,
    )

    training_args = estimator.fit({
        "train": TrainingInput(
            s3_data=train_uri,
            input_mode="File",
        )
    })

    step_train = TrainingStep(
        name=f"Train{label}",
        step_args=training_args,
        depends_on=[step_prepare.name],
    )

    # --------------------------------------------------------
    # STEP 3 - EVALUATION
    # --------------------------------------------------------

    evaluation_processor = SKLearnProcessor(
        framework_version="1.2-1",
        role=ROLE,
        instance_type="ml.m5.large",
        instance_count=1,
        sagemaker_session=pipeline_session,
        max_runtime_in_seconds=1800,
    )

    evaluation_args = evaluation_processor.run(
        code="src/sagemaker/processing_evaluate.py",
        inputs=[
            ProcessingInput(
                source=(
                    step_train.properties
                    .ModelArtifacts
                    .S3ModelArtifacts
                ),
                destination="/opt/ml/processing/model",
            ),
            ProcessingInput(
                source=evaluation_uri,
                destination="/opt/ml/processing/evaluation",
            ),
        ],
        outputs=[
            ProcessingOutput(
                output_name="evaluation",
                source="/opt/ml/processing/output",
                destination=evaluation_output_uri,
            )
        ],
    )

    evaluation_report = PropertyFile(
        name=f"{label}EvaluationReport",
        output_name="evaluation",
        path="evaluation.json",
    )

    step_evaluate = ProcessingStep(
        name=f"Evaluate{label}",
        step_args=evaluation_args,
        property_files=[evaluation_report],
        depends_on=[
            step_prepare.name,
            step_train.name,
        ],
    )

    # --------------------------------------------------------
    # STEP 4 - MAE CONDITION
    # --------------------------------------------------------

    condition = ConditionLessThanOrEqualTo(
        left=JsonGet(
            step_name=step_evaluate.name,
            property_file=evaluation_report,
            json_path="metrics.mae",
        ),
        right=MAE_THRESHOLDS[tech],
    )

    step_condition = ConditionStep(
        name=f"Check{label}MAE",
        conditions=[condition],
        if_steps=[],
        else_steps=[],
    )

    return [
        step_prepare,
        step_train,
        step_evaluate,
        step_condition,
    ]


# ============================================================
# 4. BUILD COMPLETE PIPELINE
# ============================================================

def build_pipeline():

    boto_session = boto3.Session(
        region_name=REGION
    )

    pipeline_session = PipelineSession(
        boto_session=boto_session
    )

    lte_steps = build_technology_steps(
        "lte",
        pipeline_session,
    )

    nr_steps = build_technology_steps(
        "nr",
        pipeline_session,
    )

    pipeline = Pipeline(
        name=PIPELINE_NAME,
        parameters=[
            SPLIT_MODE,
            TRAIN_RATIO,
            MODEL_VARIANT,
            INPUT_LTE,
            INPUT_NR,
        ],
        steps=lte_steps + nr_steps,
        sagemaker_session=pipeline_session,
    )

    return pipeline


# ============================================================
# 5. LOCAL DEFINITION VALIDATION
# ============================================================

def validate_definition(pipeline):

    definition = json.loads(
        pipeline.definition()
    )

    expected_steps = [
        "PrepareLTE",
        "TrainLTE",
        "EvaluateLTE",
        "CheckLTEMAE",
        "PrepareNR",
        "TrainNR",
        "EvaluateNR",
        "CheckNRMAE",
    ]

    actual_steps = [
        step["Name"]
        for step in definition["Steps"]
    ]

    assert actual_steps == expected_steps, (
        f"Unexpected pipeline steps: {actual_steps}"
    )

    parameters = {
        item["Name"]: item
        for item in definition["Parameters"]
    }

    assert parameters["SplitMode"]["Type"] == "String"
    assert parameters["TrainRatio"]["Type"] == "String"
    assert parameters["ModelVariant"]["Type"] == "String"
    assert parameters["InputLTE"]["Type"] == "String"
    assert parameters["InputNR"]["Type"] == "String"

    for tech in ["LTE", "NR"]:

        prepare = next(
            step
            for step in definition["Steps"]
            if step["Name"] == f"Prepare{tech}"
        )

        container_args = (
            prepare["Arguments"]
            ["AppSpecification"]
            ["ContainerArguments"]
        )

        assert {
            "Get": "Parameters.SplitMode"
        } in container_args

        assert {
            "Get": "Parameters.TrainRatio"
        } in container_args

        train = next(
            step
            for step in definition["Steps"]
            if step["Name"] == f"Train{tech}"
        )

        train_hyperparameters = train["Arguments"]["HyperParameters"]
        assert (
            "Parameters.ModelVariant"
            in json.dumps(train_hyperparameters)
        ), f"ModelVariant not connected to Train{tech}"

        train_s3_uri = (
            train["Arguments"]
            ["InputDataConfig"][0]
            ["DataSource"]
            ["S3DataSource"]
            ["S3Uri"]
        )

        assert "train.csv" in json.dumps(train_s3_uri)

        evaluate = next(
            step
            for step in definition["Steps"]
            if step["Name"] == f"Evaluate{tech}"
        )

        evaluation_s3_uri = (
            evaluate["Arguments"]
            ["ProcessingInputs"][1]
            ["S3Input"]
            ["S3Uri"]
        )

        assert "evaluation.csv" in json.dumps(
            evaluation_s3_uri
        )

    serialized = json.dumps(definition)

    assert "Execution.PipelineExecutionId" in serialized

    print("=" * 60)
    print("PIPELINE DEFINITION VALIDATED")
    print("=" * 60)
    print("Pipeline:", pipeline.name)
    print("Definition length:", len(serialized))
    print("Expected steps: 8")
    print("Parameters: SplitMode, TrainRatio, ModelVariant, InputLTE, InputNR")
    print("Execution isolation: configured")
    print("S3 path expressions: configured")

    return definition


# ============================================================
# 6. MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--register",
        action="store_true",
    )

    parser.add_argument(
        "--execute",
        action="store_true",
    )

    parser.add_argument(
        "--split-mode",
        choices=["historical", "dynamic"],
        default="historical",
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--model-variant",
        choices=["champion", "challenger"],
        default="champion",
    )

    parser.add_argument(
        "--input-lte",
        default=INPUT_LTE.default_value,
    )

    parser.add_argument(
        "--input-nr",
        default=INPUT_NR.default_value,
    )

    args = parser.parse_args()

    if args.execute and not args.register:
        parser.error(
            "--execute requires --register"
        )

    if not 0 < args.train_ratio < 1:
        parser.error(
            "--train-ratio must be between 0 and 1"
        )

    pipeline = build_pipeline()

    validate_definition(pipeline)

    if not args.register:
        print("No AWS pipeline registered.")
        return

    pipeline.upsert(
        role_arn=ROLE
    )

    print(
        "Pipeline registered:",
        pipeline.name
    )

    if args.execute:

        execution = pipeline.start(
            parameters={
                "SplitMode": args.split_mode,
                "TrainRatio": str(args.train_ratio),
                "ModelVariant": args.model_variant,
                "InputLTE": args.input_lte,
                "InputNR": args.input_nr,
            }
        )

        print(
            "Execution ARN:",
            execution.arn
        )


if __name__ == "__main__":
    main()
