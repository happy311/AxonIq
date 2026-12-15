#!/usr/bin/env bash
# AxonIQ — ONE-TIME AWS setup for the GitHub Actions pipeline. Run it from your own machine with AWS CLI
# credentials that may create IAM roles (an admin / your own login — NOT stored anywhere afterwards).
#
#   GITHUB_REPO=<owner>/<repo> EC2_INSTANCE_ID=i-0123... AWS_REGION=ap-south-1 ./deploy/aws_bootstrap.sh
#
# Creates (idempotent — safe to re-run):
#   • ECR repository  (scan-on-push, keeps the 15 newest images)
#   • GitHub OIDC identity provider in IAM
#   • IAM role  axoniq-github-deploy  that ONLY the `main` branch of YOUR repo can assume, and that may only:
#       push to that one ECR repository, and run a shell command on that one instance through SSM.
# Prints the four values to paste into GitHub → Settings → Secrets and variables → Actions → Variables.
set -euo pipefail

: "${GITHUB_REPO:?set GITHUB_REPO=<owner>/<repo>}"
: "${EC2_INSTANCE_ID:?set EC2_INSTANCE_ID=i-...}"
: "${AWS_REGION:?set AWS_REGION=e.g. ap-south-1}"
ECR_REPOSITORY="${ECR_REPOSITORY:-axoniq-api}"
ROLE_NAME="${ROLE_NAME:-axoniq-github-deploy}"
GITHUB_BRANCH="${GITHUB_BRANCH:-main}"

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
OIDC_ARN="arn:aws:iam::${ACCOUNT_ID}:oidc-provider/token.actions.githubusercontent.com"
REPO_ARN="arn:aws:ecr:${AWS_REGION}:${ACCOUNT_ID}:repository/${ECR_REPOSITORY}"
INSTANCE_ARN="arn:aws:ec2:${AWS_REGION}:${ACCOUNT_ID}:instance/${EC2_INSTANCE_ID}"
DOC_ARN="arn:aws:ssm:${AWS_REGION}::document/AWS-RunShellScript"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

echo "→ ECR repository ${ECR_REPOSITORY}"
aws ecr describe-repositories --region "$AWS_REGION" --repository-names "$ECR_REPOSITORY" >/dev/null 2>&1 \
  || aws ecr create-repository --region "$AWS_REGION" --repository-name "$ECR_REPOSITORY" \
       --image-scanning-configuration scanOnPush=true --encryption-configuration encryptionType=AES256 >/dev/null
cat > "$TMP/lifecycle.json" <<'JSON'
{"rules":[{"rulePriority":1,"description":"keep the 15 newest images",
 "selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":15},"action":{"type":"expire"}}]}
JSON
aws ecr put-lifecycle-policy --region "$AWS_REGION" --repository-name "$ECR_REPOSITORY" \
  --lifecycle-policy-text "file://$TMP/lifecycle.json" >/dev/null

echo "→ GitHub OIDC provider"
aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$OIDC_ARN" >/dev/null 2>&1 \
  || aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com \
       --client-id-list sts.amazonaws.com \
       --thumbprint-list 6938fd4d98bab03faadb97b34396831e3780aea1 >/dev/null

echo "→ IAM role ${ROLE_NAME}"
cat > "$TMP/trust.json" <<JSON
{"Version":"2012-10-17","Statement":[{
  "Effect":"Allow","Principal":{"Federated":"${OIDC_ARN}"},"Action":"sts:AssumeRoleWithWebIdentity",
  "Condition":{
    "StringEquals":{"token.actions.githubusercontent.com:aud":"sts.amazonaws.com"},
    "StringLike":{"token.actions.githubusercontent.com:sub":"repo:${GITHUB_REPO}:ref:refs/heads/${GITHUB_BRANCH}"}}}]}
JSON
cat > "$TMP/policy.json" <<JSON
{"Version":"2012-10-17","Statement":[
  {"Sid":"EcrLogin","Effect":"Allow","Action":"ecr:GetAuthorizationToken","Resource":"*"},
  {"Sid":"EcrPushThisRepoOnly","Effect":"Allow","Action":[
     "ecr:BatchCheckLayerAvailability","ecr:BatchGetImage","ecr:GetDownloadUrlForLayer","ecr:InitiateLayerUpload",
     "ecr:UploadLayerPart","ecr:CompleteLayerUpload","ecr:PutImage","ecr:DescribeImages"],"Resource":"${REPO_ARN}"},
  {"Sid":"RunDeployCommandOnThisInstanceOnly","Effect":"Allow","Action":"ssm:SendCommand",
   "Resource":["${INSTANCE_ARN}","${DOC_ARN}"]},
  {"Sid":"ReadCommandResult","Effect":"Allow","Action":["ssm:GetCommandInvocation","ssm:ListCommandInvocations"],"Resource":"*"}]}
JSON
if aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam update-assume-role-policy --role-name "$ROLE_NAME" --policy-document "file://$TMP/trust.json"
else
  aws iam create-role --role-name "$ROLE_NAME" --assume-role-policy-document "file://$TMP/trust.json" \
    --description "GitHub Actions deploy for AxonIQ" >/dev/null
fi
aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name axoniq-deploy --policy-document "file://$TMP/policy.json"

cat <<EOF

✅ Done. Add these as repository VARIABLES in GitHub (Settings → Secrets and variables → Actions → Variables):

    AWS_REGION       ${AWS_REGION}
    AWS_ROLE_ARN     arn:aws:iam::${ACCOUNT_ID}:role/${ROLE_NAME}
    ECR_REPOSITORY   ${ECR_REPOSITORY}
    EC2_INSTANCE_ID  ${EC2_INSTANCE_ID}
    APP_URL          https://<your domain>        (optional, enables the post-deploy /health check)

Next: make sure the INSTANCE has an IAM instance profile with AmazonSSMManagedInstanceCore and
AmazonEC2ContainerRegistryReadOnly (README_DEPLOY_GITHUB_ACTIONS.md §3), then prepare the server (§4).
EOF
