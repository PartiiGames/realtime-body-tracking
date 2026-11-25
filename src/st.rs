//! Minimal safetensors reader (F32 only): 8-byte little-endian header length, a JSON header, then raw data.
use std::collections::HashMap;

pub struct St {
    pub tensors: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl St {
    pub fn parse(bytes: &[u8]) -> Result<St, String> {
        if bytes.len() < 8 {
            return Err("safetensors: short file".into());
        }
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let body = bytes.get(8 + n..).ok_or("safetensors: header past end")?;
        let hdr: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).map_err(|e| format!("safetensors header: {e}"))?;
        let mut tensors = HashMap::new();
        for (k, v) in hdr.as_object().ok_or("safetensors: header not an object")? {
            if k == "__metadata__" {
                continue;
            }
            if v["dtype"] != "F32" {
                return Err(format!("safetensors: {k} is {} (only F32)", v["dtype"]));
            }
            let shape: Vec<usize> = v["shape"].as_array().ok_or("shape")?.iter().map(|d| d.as_u64().unwrap_or(0) as usize).collect();
            let o = v["data_offsets"].as_array().ok_or("data_offsets")?;
            let (a, b) = (o[0].as_u64().unwrap_or(0) as usize, o[1].as_u64().unwrap_or(0) as usize);
            let raw = body.get(a..b).ok_or_else(|| format!("safetensors: {k} out of range"))?;
            let data = raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
            if data.len() != shape.iter().product::<usize>() {
                return Err(format!("safetensors: {k} size mismatch"));
            }
            tensors.insert(k.clone(), (shape, data));
        }
        Ok(St { tensors })
    }
}
