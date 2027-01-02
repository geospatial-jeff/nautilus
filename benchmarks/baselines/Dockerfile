# Open-source baseline comparison image for EKS benchmarks:
# - Distributed: Dask (distributed + dataframe + array), Xarray, Zarr v3, Rasterio, s3fs
# - Single-node: DuckDB, Polars, Rasterio + NumPy, Zarr v3 + NumPy
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    AWS_REGION=us-east-2 \
    GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR \
    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=.tif,.TIF \
    GDAL_HTTP_MERGE_CONSECUTIVE_RANGES=YES \
    GDAL_HTTP_MULTIPLEX=YES \
    VSI_CACHE=TRUE \
    VSI_CACHE_SIZE=67108864

RUN pip install --no-cache-dir \
    "dask[distributed,dataframe,array]>=2025.2.0" \
    "xarray>=2025.1.0" \
    "zarr>=3.0.0" \
    "s3fs>=2025.2.0" \
    "boto3>=1.36.0" \
    "pyarrow>=19.0.0" \
    "numpy>=2.1.0" \
    "pandas>=2.2.0" \
    "rasterio>=1.4.0" \
    "duckdb>=1.2.0" \
    "polars>=1.21.0" \
    "psutil>=6.0.0"

RUN pip install --no-cache-dir "icechunk>=2.3.0"

RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 && rm -rf /var/lib/apt/lists/*

WORKDIR /benchmarks
ENV PYTHONPATH=/benchmarks
COPY jobs/scenes.json jobs/archive.json ./jobs/
COPY baselines ./baselines
