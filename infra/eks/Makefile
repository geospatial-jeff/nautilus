# The steps of a change to the engine on the EKS environment. README.md says what each makes and what it costs.
#
#   make up        once: the cluster, its nodes, the image repository and the bucket
#   make expected  once: the expected results of the tests on images
#   make           for each change: ship, then test
#   make compare   the times of the last `make test` beside those of the one before
#   make down      the nodes go; the cluster, the images and the bucket stay
#   make destroy   everything goes

# The name that `up` gives the cluster in the kubeconfig.
CONTEXT  := nautilus-eks
# More arguments of benchmarks/run.py, as `ARGS="--tests zone-revenue --runs 1"`.
ARGS     ?=
# What `make test` writes. A file for each call, named by the time it began, so that the times of an image stay
# to compare the next one with.
RESULTS  ?= results/$(shell date -u +%Y-%m-%dT%H%M%SZ).jsonl
ROOT     := $(abspath ../..)

# The outputs are read in the recipes and not by make, which would read them before `apply` has written them.
output = $$(tofu output -raw $(1))

.PHONY: cycle up down destroy expected ship test compare ship-baselines test-dask test-single
cycle: ship test

up:
	tofu init -input=false
	tofu apply -input=false -auto-approve $(if $(NODES),-var nodes=$(NODES))
	aws eks update-kubeconfig --name $(call output,cluster) --region $(call output,region) \
	  --profile $(call output,aws_profile) --alias $(CONTEXT)

down:
	tofu apply -input=false -auto-approve -var nodes=0

destroy:
	tofu destroy -input=false

# First the nautilus image, then on it the one that the pods of the tests run.
# The tag is the start of the image's own digest, so an image that did not change is pushed and named as before,
# and the pods keep running it.
ship:
	docker build --platform linux/amd64 --tag nautilus:eks $(ROOT)
	docker build --platform linux/amd64 --tag nautilus:eks-tests --build-arg NAUTILUS=nautilus:eks \
	  --file $(ROOT)/benchmarks/Dockerfile $(ROOT)/benchmarks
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
	  PYTHONPATH=$(ROOT)/benchmarks $(ROOT)/.venv/bin/python -m jobs expected satellite-images crop-moisture monthly-means

# `run.py` has the pods take the image that `ship` named, and then runs the tests on them.
test:
	@mkdir -p $(dir $(RESULTS))
	python3 $(ROOT)/benchmarks/run.py --context $(CONTEXT) --image $$(cat .image) \
	  --store s3://$(call output,bucket) $(ARGS) > $(RESULTS)
	@echo "results: $(RESULTS)"

# The names of the files are times, so the last two in the order of their names are the two newest.
compare:
	@python3 $(ROOT)/benchmarks/compare.py $$(ls results/*.jsonl | tail -2)

# Build and push the open-source baseline comparison image (Dask, Xarray, DuckDB, Polars, Rasterio).
ship-baselines:
	docker build --platform linux/amd64 --tag nautilus:eks-baselines \
	  --file $(ROOT)/benchmarks/baselines/Dockerfile $(ROOT)/benchmarks
	@set -e; \
	repository=$(call output,baselines_repository); \
	image=$$repository:$$(docker image inspect --format '{{.Id}}' nautilus:eks-baselines | cut -c8-19); \
	aws ecr get-login-password --region $(call output,region) --profile $(call output,aws_profile) \
	  | docker login --username AWS --password-stdin $${repository%%/*}; \
	docker tag nautilus:eks-baselines $$image; \
	docker push $$image; \
	echo $$image > .image-baselines; \
	echo "shipped $$image"

# Run the distributed Dask + Xarray + Rasterio sweep across pods on EKS.
test-dask:
	@mkdir -p $(dir $(RESULTS))
	python3 $(ROOT)/benchmarks/baselines/run.py --mode dask --context $(CONTEXT) \
	  --image $$(cat .image-baselines) --store s3://$(call output,bucket) $(ARGS) > $(RESULTS)
	@echo "results: $(RESULTS)"

# Run single-node standard-tool baselines (DuckDB, Polars, Rasterio, Zarr+NumPy) in a 1-CPU / 2-GiB pod.
test-single:
	@mkdir -p $(dir $(RESULTS))
	python3 $(ROOT)/benchmarks/baselines/run.py --mode single --context $(CONTEXT) \
	  --image $$(cat .image-baselines) --store s3://$(call output,bucket) $(ARGS) > $(RESULTS)
	@echo "results: $(RESULTS)"
