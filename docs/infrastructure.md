# Infrastructure

Nothing in this repository creates cloud resources. The commands below are run by hand.

| Resource | Use | Notes |
| --- | --- | --- |
| S3 bucket `ionate-stop-loss-cascades`, prefix `stop-loss-cascades/` | Raw zips, Parquet, event tables, run outputs | Private; lifecycle rule moves raw zips to infrequent access after 30 days |
| EC2, general-purpose CPU (m7i.xlarge, 100 GB gp3) | Downloads, Parquet builds, event study, backtests | Stopped when idle; no inbound ports, access through Systems Manager |
| EC2, 16-vCPU compute-optimised | Parallel PPO runs in Stages 5-6 | Started per batch, stopped afterwards |
| Hugging Face dataset repo `Ionate-Technologies/stop-loss-cascades` | Released datasets and results | Private until release |
| GitHub repo `Ionate-Technologies/stop-loss-cascades` | Code | Private until release |

The S3 bucket is `ionate-stop-loss-cascades` in us-east-2, the same region as the EC2 instances. Code reads its name from `SLC_S3_BUCKET` (see `.env.example`). No GPU is needed.

Day-to-day CLI work uses a project-scoped IAM profile (`AWS_PROFILE=slc`) limited to this bucket and the data instance, not account root credentials.

## Setup commands (run by hand, not by any script)

### Private S3 bucket

```sh
# Bucket name must be globally unique.
export SLC_S3_BUCKET=ionate-stop-loss-cascades

# Create the bucket in us-east-2.
aws s3api create-bucket --bucket "$SLC_S3_BUCKET" --region us-east-2 \
  --create-bucket-configuration LocationConstraint=us-east-2

# Block all public access.
aws s3api put-public-access-block --bucket "$SLC_S3_BUCKET" \
  --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true

# Default encryption (SSE-S3).
aws s3api put-bucket-encryption --bucket "$SLC_S3_BUCKET" \
  --server-side-encryption-configuration \
  '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'

# Move raw zips to STANDARD_IA after 30 days.
aws s3api put-bucket-lifecycle-configuration --bucket "$SLC_S3_BUCKET" \
  --lifecycle-configuration '{
    "Rules": [{
      "ID": "raw-to-standard-ia",
      "Status": "Enabled",
      "Filter": {"Prefix": "stop-loss-cascades/raw/"},
      "Transitions": [{"Days": 30, "StorageClass": "STANDARD_IA"}]
    }]
  }'
```

### EC2 access

Use an IAM instance role on EC2 rather than access keys, and leave the `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` variables unset there. The role needs read and write access to the `stop-loss-cascades/` prefix of the bucket only. Never commit keys.

### Hugging Face

```sh
# Authenticate first with `hf auth login`. Both are private until release.

# Dataset repo for the released event table, level table, results and run registry.
hf repos create Ionate-Technologies/stop-loss-cascades --repo-type dataset --private

# Storage bucket for staging release artefacts before they are published.
hf buckets create Ionate-Technologies/stop-loss-cascades --private
```
