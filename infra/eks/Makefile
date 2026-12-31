# The steps of a change to the engine on the EKS environment. README.md says what each makes and what it costs.
#
#   make up        once: the cluster, its nodes, the image repository, the bucket and Prometheus
#   make expected  once: the expected results of the tests on images
#   make           for each change: ship, then test
#   make compare   the times of the last `make test` beside those of the one before
#   make query     what Prometheus recorded: Q='a PromQL query'
#   make down      the nodes go; the cluster, the images and the bucket stay
#   make destroy   everything goes

TF       ?= tofu
NODES    ?= 6
# The name that `up` gives the cluster in the kubeconfig.
CONTEXT  ?= nautilus-eks
# More arguments of benchmarks/cluster/run.py, as `ARGS="--tests zone-revenue --runs 1"`.
ARGS     ?=
# What `make test` writes. A file for each call, named by the time it began, so that the times of an image stay
# to compare the next one with.
RESULTS  ?= results/$(shell date -u +%Y-%m-%dT%H%M%SZ).jsonl
# The two files of `make compare`. Without them, the two newest of results/.
BEFORE   ?=
AFTER    ?=
# The PromQL query of `make query`.
Q        ?=
ROOT     := $(abspath ../..)
# Prometheus's HTTP API, as a path of the API server of the cluster.
PROMETHEUS := /api/v1/namespaces/monitoring/services/kube-prometheus-stack-prometheus:9090/proxy/api/v1

# The outputs are read in the recipes and not by make, which would read them before `apply` has written them.
output = $$($(TF) output -raw $(1))

.PHONY: cycle up down destroy expected ship test compare query
cycle: ship test

up:
	$(TF) init -input=false
	$(TF) apply -input=false -auto-approve -var nodes=$(NODES)
	aws eks update-kubeconfig --name $(call output,cluster) --region $(call output,region) \
	  --profile $(call output,aws_profile) --alias $(CONTEXT)

down:
	$(TF) apply -input=false -auto-approve -var nodes=0

destroy:
	$(TF) destroy -input=false

# First the nautilus image, then on it the one that the pods of the tests run.
# The tag is the start of the image's own digest, so an image that did not change is pushed and named as before,
# and the pods keep running it.
ship:
	docker build --platform $(call output,platform) --tag nautilus:eks $(ROOT)
	docker build --platform $(call output,platform) --tag nautilus:eks-tests --build-arg NAUTILUS=nautilus:eks \
	  --file $(ROOT)/benchmarks/cluster/Dockerfile $(ROOT)/benchmarks
	@set -e; \
	repository=$(call output,repository); \
	image=$$repository:$$(docker image inspect --format '{{.Id}}' nautilus:eks-tests | cut -c8-19); \
	aws ecr get-login-password --region $(call output,region) --profile $(call output,aws_profile) \
	  | docker login --username AWS --password-stdin $${repository%%/*}; \
	docker tag nautilus:eks-tests $$image; \
	docker push $$image; \
	echo $$image > .image; \
	echo "shipped $$image"

# On this machine and not in a pod, because it needs rasterio, which only the development environment has.
expected:
	AWS_PROFILE=$(call output,aws_profile) AWS_REGION=$(call output,region) TESTS_STORE=s3://$(call output,bucket) \
	  sh -c 'for test in satellite moisture monthly; do \
	    $(ROOT)/.venv/bin/python $(ROOT)/benchmarks/cluster/$$test.py expected || exit 1; done'

# `run.py` has the pods take the image that `ship` named, and then runs the tests on them.
test:
	@mkdir -p $(dir $(RESULTS))
	python3 $(ROOT)/benchmarks/cluster/run.py --context $(CONTEXT) --image $$(cat .image) \
	  --store s3://$(call output,bucket) $(ARGS) > $(RESULTS)
	@echo "results: $(RESULTS)"

# The names of the files are times, so the last two in the order of their names are the two newest.
compare:
	@python3 $(ROOT)/benchmarks/cluster/compare.py \
	  $(or $(BEFORE),$$(ls results/*.jsonl | tail -2 | head -1)) $(or $(AFTER),$$(ls results/*.jsonl | tail -1))

# Prometheus listens only inside the cluster, so the query goes through the API server. The answer is the JSON of
# Prometheus's HTTP API. The query is passed in the environment, so that make and the shell leave its quotes alone.
query: export QUERY = $(Q)
query:
	@kubectl --context $(CONTEXT) get --raw "$(PROMETHEUS)/query?query=$$(python3 -c \
	  'import os, urllib.parse; print(urllib.parse.quote(os.environ["QUERY"]))')"
