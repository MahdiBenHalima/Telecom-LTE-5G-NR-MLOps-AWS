# Industrialization source release

The public repository preserves the final Lambda v4 handlers, SageMaker pipelines, model registry, independent comparison, promotion and rollback controllers, and the hardened existing public infrastructure. The source-derived additions include CloudWatch reporting, replay and simulation, EC2/ECR deployment helpers and the inactive manual CD workflow. Earlier Lambda versions and intermediate research notebooks are deliberately excluded. The six existing overview notebooks remain unchanged.

Configure independently authorized AWS resources using MODEL_BUCKET, AWS_ACCOUNT_ID, and the public Terraform variables. For the optional continuous replay container, set SIMULATION_START to the first authorized replay timestamp and supply the local simulation dataset. The SSM smoke tests use fictional identifiers and illustrative values. The CD template must be reviewed before enabling; deployment, backup, and SSM scripts are manual operations for isolated authorized environments. No cloud deployment was executed for this release.

Raw data, credentials, private account identifiers, historical outputs, trained model binaries and Terraform state are not included. Keep the existing offline CI and security workflow enabled. Use the final isolated simulation stack as the recommended deployment starting point.
