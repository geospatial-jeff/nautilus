//! Zarr v3 chunk codec pipeline backed by [`zarrs::array::CodecChain`], with zero-overhead fast paths
//! for little-endian raw and zstd chunks.

use std::borrow::Cow;
use std::num::NonZeroU64;
use std::sync::Arc;

use nautilus_core::{Error, Result, ValueType};
use serde_json::Value;
use zarrs::array::codec::array_to_bytes::codec_chain::CodecChain;
use zarrs::array::{ArrayToBytesCodecTraits, CodecOptions, DataType as ZarrsDataType, FillValue, data_type};
use zarrs::metadata::v3::MetadataV3;

/// Decodes one stored Zarr v3 chunk into row-major, little-endian native bytes.
#[derive(Clone, Debug)]
pub(crate) enum ChunkCodec {
    /// Raw little-endian bytes (`[{"name": "bytes", "configuration": {"endian": "little"}}]`).
    RawLe,
    /// Little-endian bytes compressed with zstd (fast path reusing a `zstd::bulk::Decompressor`).
    ZstdLe,
    /// General Zarr v3 codec chain decoded via `zarrs` (gzip, zlib, blosc, shuffle, transpose,
    /// big-endian bytes, crc32c, fletcher32, bitround, etc.).
    Chain { chain: Arc<CodecChain>, chunk_shape: Vec<NonZeroU64>, data_type: ZarrsDataType, fill_value: FillValue },
}

impl ChunkCodec {
    /// Builds a [`ChunkCodec`] from Zarr v3 `codecs` JSON metadata.
    pub(crate) fn from_metadata(codecs: &[Value], chunk: &[u64], value_type: ValueType, fill: &[u8]) -> Result<Self> {
        if codecs.is_empty() {
            return Err(Error::unsupported("missing codecs in Zarr v3 array metadata"));
        }
        let names: Vec<String> = codecs.iter().map(codec_name).collect();
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let is_le_bytes = |v: &Value| v["configuration"]["endian"].as_str().is_none_or(|e| e == "little");
        if name_refs == ["bytes"] && is_le_bytes(&codecs[0]) {
            return Ok(ChunkCodec::RawLe);
        }
        if name_refs == ["bytes", "zstd"] && is_le_bytes(&codecs[0]) {
            return Ok(ChunkCodec::ZstdLe);
        }

        let metadatas: Vec<MetadataV3> = codecs
            .iter()
            .map(|c| {
                serde_json::from_value::<MetadataV3>(c.clone())
                    .map_err(|e| Error::unsupported(format!("codec {}: {e}", codec_name(c))))
            })
            .collect::<Result<_>>()?;
        let chain = CodecChain::from_metadata(&metadatas)
            .map_err(|e| Error::unsupported(format!("the codecs {}: {e}", names.join(", "))))?;
        let chunk_shape: Vec<NonZeroU64> = chunk
            .iter()
            .map(|&n| NonZeroU64::new(n).ok_or_else(|| Error::data("chunk dimension must be non-zero")))
            .collect::<Result<_>>()?;
        let zarrs_dt = value_type_to_zarrs(value_type);
        let fill_value = FillValue::new(fill.to_vec());
        Ok(ChunkCodec::Chain { chain: Arc::new(chain), chunk_shape, data_type: zarrs_dt, fill_value })
    }

    /// Upper-bound byte size estimate used when issuing whole-chunk range reads.
    pub(crate) fn estimated_encoded_bytes(&self, raw_bytes: usize) -> usize {
        match self {
            ChunkCodec::RawLe => raw_bytes,
            ChunkCodec::ZstdLe => zstd::zstd_safe::compress_bound(raw_bytes),
            ChunkCodec::Chain { .. } => raw_bytes.saturating_add(raw_bytes / 8).saturating_add(4096),
        }
    }

    /// Decodes `from` into `to` (which has length equal to the uncompressed chunk byte size).
    pub(crate) fn decode(
        &self,
        zstd: &mut zstd::bulk::Decompressor<'static>,
        from: &[u8],
        to: &mut [u8],
    ) -> Result<()> {
        match self {
            ChunkCodec::RawLe => {
                if from.len() != to.len() {
                    return Err(Error::data(format!("a chunk has {} bytes in place of {}", from.len(), to.len())));
                }
                to.copy_from_slice(from);
                Ok(())
            }
            ChunkCodec::ZstdLe => {
                let size = zstd
                    .decompress_to_buffer(from, to)
                    .map_err(|e| Error::data(format!("a chunk cannot be decompressed: {e}")))?;
                if size != to.len() {
                    return Err(Error::data(format!("a chunk has {size} bytes in place of {}", to.len())));
                }
                Ok(())
            }
            ChunkCodec::Chain { chain, chunk_shape, data_type, fill_value } => {
                // Nautilus already parallelizes across splits and worker threads; keep per-chunk decoding single-threaded.
                let mut opts = CodecOptions::default();
                opts.set_concurrent_target(1);
                let decoded = chain
                    .decode(Cow::Borrowed(from), chunk_shape, data_type, fill_value, &opts)
                    .map_err(|e| Error::data(format!("a chunk cannot be decoded: {e}")))?;
                let fixed =
                    decoded.into_fixed().map_err(|e| Error::data(format!("decoded chunk is not fixed-width: {e}")))?;
                if fixed.len() != to.len() {
                    return Err(Error::data(format!("a chunk has {} bytes in place of {}", fixed.len(), to.len())));
                }
                to.copy_from_slice(&fixed);
                Ok(())
            }
        }
    }
}

fn codec_name(v: &Value) -> String {
    v.as_str().or_else(|| v["name"].as_str()).map_or_else(|| v.to_string(), String::from)
}

fn value_type_to_zarrs(vt: ValueType) -> ZarrsDataType {
    match vt {
        ValueType::Bool => data_type::bool(),
        ValueType::Int8 => data_type::int8(),
        ValueType::Int16 => data_type::int16(),
        ValueType::Int32 => data_type::int32(),
        ValueType::Int64 => data_type::int64(),
        ValueType::UInt8 => data_type::uint8(),
        ValueType::UInt16 => data_type::uint16(),
        ValueType::UInt32 => data_type::uint32(),
        ValueType::UInt64 => data_type::uint64(),
        ValueType::Float32 => data_type::float32(),
        ValueType::Float64 => data_type::float64(),
    }
}

/// Computes the Castagnoli CRC32C checksum (RFC 3720 / Zarr v3 `crc32c`).
pub(crate) fn crc32c(data: &[u8]) -> u32 {
    const POLY: u32 = 0x82F6_3B78;
    let mut crc = !0u32;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (POLY & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use zarrs::array::ArrayBytes;

    #[test]
    fn crc32c_known_vector() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        assert_eq!(crc32c(b""), 0x0000_0000);
    }

    #[test]
    fn decodes_gzip_zlib_blosc_shuffle_transpose_and_big_endian() {
        let mut zstd_dec = zstd::bulk::Decompressor::new().unwrap();
        let vals: [f32; 6] = [1.0, -2.5, 3.25, 4.0, 5.5, 6.75];
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let fill = 0f32.to_le_bytes();

        let pipelines = vec![
            json!([{"name": "bytes", "configuration": {"endian": "big"}}]),
            json!([{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "gzip", "configuration": {"level": 1}}]),
            json!([{"name": "bytes", "configuration": {"endian": "little"}}, {"name": "numcodecs.zlib", "configuration": {"level": 1}}]),
            json!([
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "numcodecs.shuffle", "configuration": {"elementsize": 4}},
                {"name": "numcodecs.zlib", "configuration": {"level": 1}}
            ]),
            json!([
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "blosc", "configuration": {"cname": "lz4", "clevel": 1, "shuffle": "shuffle", "typesize": 4, "blocksize": 0}}
            ]),
            json!([
                {"name": "transpose", "configuration": {"order": [1, 0]}},
                {"name": "bytes", "configuration": {"endian": "little"}},
                {"name": "crc32c"}
            ]),
        ];

        for spec in pipelines {
            let codecs = spec.as_array().unwrap();
            let codec = ChunkCodec::from_metadata(codecs, &[2, 3], ValueType::Float32, &fill).unwrap();
            let ChunkCodec::Chain { chain, chunk_shape, data_type, fill_value } = &codec else {
                panic!("expected zarrs CodecChain for {spec}");
            };
            let encoded = chain
                .encode(ArrayBytes::from(raw.clone()), chunk_shape, data_type, fill_value, &CodecOptions::default())
                .unwrap();
            let mut out = vec![0u8; raw.len()];
            codec.decode(&mut zstd_dec, &encoded, &mut out).unwrap();
            assert_eq!(out, raw, "mismatch for codec pipeline {spec}");
        }
    }
}
