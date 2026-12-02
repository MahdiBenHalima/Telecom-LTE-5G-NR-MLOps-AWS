"""AWS Lambda HTTP entry point for the isolated FastAPI deployment."""

import os

from mangum import Mangum

from src.sagemaker.simulation_promotion import TEST_BUCKET

if os.environ.get("MODEL_BUCKET") != TEST_BUCKET:
    raise RuntimeError("The preproduction HTTP endpoint requires the isolated registry")

from src.api.main import app

lambda_handler = Mangum(app, lifespan="off")
