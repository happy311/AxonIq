# Deploying AxonIQ to EC2 with GitHub Actions

Every push to `main` runs this pipeline (`.github/workflows/deploy.yml`):

```
tests ──► build Docker image ──► push to Amazon ECR ──► SSM tells the EC2 instance to pull + restart ──► /health check
 (GitHub)        (GitHub runner)        (your AWS account)        (no SSH, no open port 22)          (auto-rollback)
```

- **No AWS keys in GitHub.** The workflow proves who it is with GitHub's OIDC token and assumes a role that only
  the `main` branch of *your* repo can use, and that can only push to one ECR repo and run a command on one instance.
- **No secrets in the pipeline.** `.env` (JWT secret, encryption key, API keys) and the model checkpoints live
  only on the server. Data stays in the compose named volumes and is never touched by a deploy.
- **The image is built on GitHub, not on the server** — the image (torch, TensorFlow, ANTs, baked atlases) is
  far too heavy to build on a `t3.xlarge` without starving the app.

You do this setup once (§1–§5); after that, deploying = `git push`.

## 1. Put the code on GitHub

```bash
git remote add origin https://github.com/<owner>/<repo>.git
git push -u origin main
```
`.env` and `checkpoints/*.pt` are git-ignored — keep it that way.

## 2. Create the AWS pieces (from your own machine, once)

Needs the AWS CLI logged in as someone who can create IAM roles:

```bash
GITHUB_REPO=<owner>/<repo> EC2_INSTANCE_ID=i-0123456789abcdef0 AWS_REGION=ap-south-1 \
  ./deploy/aws_bootstrap.sh
```
It prints four values. In GitHub → **Settings → Secrets and variables → Actions → Variables** add:
`AWS_REGION`, `AWS_ROLE_ARN`, `ECR_REPOSITORY`, `EC2_INSTANCE_ID` (and optionally `APP_URL`, e.g.
`https://axoniq.example.org`, to enable the post-deploy health check). They are *variables*, not secrets — none of them is secret.

## 3. Give the instance permission to pull images and receive commands

The instance needs an IAM role with two AWS-managed policies:

```bash
aws iam create-role --role-name axoniq-ec2 --assume-role-policy-document \
  '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name axoniq-ec2 --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam attach-role-policy --role-name axoniq-ec2 --policy-arn arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly
aws iam create-instance-profile --instance-profile-name axoniq-ec2
aws iam add-role-to-instance-profile --instance-profile-name axoniq-ec2 --role-name axoniq-ec2
aws ec2 associate-iam-instance-profile --instance-id i-0123456789abcdef0 --iam-instance-profile Name=axoniq-ec2
```
(If the instance already has a role, just attach the two policies to it.) Within a minute the instance should show up as *Online*:
```bash
aws ssm describe-instance-information --query "InstanceInformationList[].[InstanceId,PingStatus]" --output text
```
Ubuntu 22.04 AMIs ship the SSM agent. If it's missing: `sudo snap install amazon-ssm-agent --classic`.

Security group: only **80** and **443** need to be open. SSH (22) can be closed or limited to your IP —
the pipeline doesn't use it. Keep IMDSv2 required with hop-limit 1 as in README_DEPLOY_AWS.md A.1 (the host
tools used here are unaffected).

## 4. Prepare the server (once)

```bash
# Docker + compose plugin from Docker's own repo (Ubuntu's docker.io package has no compose plugin), and AWS CLI v2
curl -fsSL https://get.docker.com | sudo sh
sudo snap install aws-cli --classic

sudo install -d -m 755 /opt/axoniq /opt/axoniq/checkpoints
```
**Checkpoints** — copy your 3 `.pt` files + `SHA256SUMS` (README_DEPLOY_AWS.md §0/§5) into `/opt/axoniq/checkpoints/`.
The container runs as UID 10001 and mounts that folder read-only, so the files must be world-readable:
```bash
sudo chmod 755 /opt/axoniq/checkpoints && sudo chmod 644 /opt/axoniq/checkpoints/*
```
**`.env`** — create `/opt/axoniq/.env` from `.env.example`, `chmod 600`, owned by root. Required: `JWT_SECRET`,
`DATA_ENCRYPTION_KEY`, `ANTHROPIC_API_KEY`, `DOMAIN`, `ACME_EMAIL`, `PUBLIC_BASE_URL`, SMTP settings and
`MRI_CHECKPOINT_SHA256` (generation commands are in README_DEPLOY_AWS.md §6). The deploy script refuses to run
without `.env` or the checkpoints and tells you which is missing.

**DNS** — point the domain's A record at the instance's Elastic IP *before* the first deploy so Let's Encrypt can issue the certificate.

## 5. First deploy

Push to `main`, or GitHub → **Actions → Test, build and deploy → Run workflow**. The first image build takes
roughly 20–40 minutes (asset baking); later builds reuse layers cached in ECR and finish much faster.
The run log shows the instance's output, ending in `DEPLOY OK: <image>`.

Create the administrator once, as before (note the two `--env-file` flags the pipeline uses):
```bash
cd /opt/axoniq
sudo docker compose --env-file .env --env-file .deploy.env exec api python make_admin.py <username>
```
(or set `ADMIN_USERNAME` / `ADMIN_EMAIL` / `ADMIN_PASSWORD` in `.env` and redeploy).

## Everyday operations

| I want to… | Do this |
|---|---|
| Deploy | merge/push to `main` |
| Run tests on a PR only | open a PR — build and deploy are skipped for PRs |
| See logs | `cd /opt/axoniq && sudo docker compose --env-file .env --env-file .deploy.env logs -f api` |
| Roll back by hand | edit `/opt/axoniq/.deploy.env` to an older `AXONIQ_IMAGE=…:<git sha>` (see ECR for tags), then `sudo docker compose --env-file .env --env-file .deploy.env up -d --no-build` |
| Change a secret | edit `/opt/axoniq/.env`, then re-run the workflow (or `up -d` as above) |

## Things worth knowing

- **A deploy restarts the one and only container**, so expect 1–3 minutes of downtime while the MRI engine
  and RAG index start, and any MRI analysis running at that moment is marked failed (the patient re-uploads).
  Deploy outside clinic hours if that matters. This is inherent to the single-worker design (README_DEPLOY_AWS.md).
- **Automatic rollback:** if the new container isn't healthy within 10 minutes, the script restores the previous
  image and the workflow fails. Database changes in this project are additive (new columns/tables), so an older
  image can still read the newer database.
- **Graviton instances** (t4g/m7g): set `platforms: linux/arm64` in the workflow. The pinned TensorFlow/ANTs wheels
  may not all exist for arm64 — x86 (t3/m6i) is the tested path.
- **Optional approval step:** add `environment: production` to the `deploy` job and require reviewers on that
  GitHub environment. Jobs using an environment present a different OIDC subject, so make the role's trust
  policy accept both subjects: `repo:<owner>/<repo>:ref:refs/heads/main` (the `build` job) and
  `repo:<owner>/<repo>:environment:production` (the `deploy` job) — `StringLike` takes a list.
- **ECR cost:** the lifecycle policy keeps the 15 newest images; the image is several GB, so storage is the main charge.
